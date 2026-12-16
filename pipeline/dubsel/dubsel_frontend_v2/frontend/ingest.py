"""S0: probe + normalise input (mono wavs, 25 fps CFR video without audio)."""
import json
import re
import shutil
import subprocess
from pathlib import Path

from .units import to_ms


class IngestError(RuntimeError):
    pass


def _bin(name: str) -> str:
    p = shutil.which(name)
    if p is None:
        raise IngestError(f"{name} not found on PATH")
    return p


def _fraction(s: str) -> float:
    n, _, d = (s or "0/1").partition("/")
    return float(n) / float(d or 1) if float(d or 1) else 0.0


def probe_media(path) -> dict:
    out = subprocess.run(
        [_bin("ffprobe"), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    fmt_dur = float(data.get("format", {}).get("duration") or 0)
    v = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    if v is None:
        raise IngestError(f"no video stream: {path}")
    v_dur = float(v.get("duration") or fmt_dur)
    res = {
        "fps": _fraction(v.get("r_frame_rate")),
        "width": int(v["width"]), "height": int(v["height"]),
        "duration_ms": to_ms(v_dur),
        "has_audio": a is not None,
        "audio_ms": None, "audio_channels": None, "audio_sample_rate": None,
    }
    if a is not None:
        # ffprobe 가 준 오디오 스트림 duration 문자열 그대로(예 "22.700000"). 추출 때 -t 에 그대로 넘깁니다
        res["audio_duration_str"] = a.get("duration") or data.get("format", {}).get("duration")
        res["audio_ms"] = to_ms(float(a.get("duration") or fmt_dur))
        res["audio_channels"] = int(a["channels"])
        res["audio_sample_rate"] = int(a["sample_rate"])
    return res


def compute_flags(video_ms: int, audio_ms: int, threshold_ms: int) -> list[str]:
    return ["av_length_mismatch"] if abs(video_ms - audio_ms) > threshold_ms else []


def _ffmpeg(args: list[str], loglevel: str = "error") -> str:
    r = subprocess.run([_bin("ffmpeg"), "-y", "-v", loglevel, *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise IngestError(f"ffmpeg failed: {r.stderr.strip()[-500:]}")
    return r.stderr


# 원본 AAC 의 타임스탬프 틈(패킷 길이 이상 등)을 무음으로 채워 오디오 길이가 스트림 길이를 따르게 합니다.
# 채운 표본은 ffmpeg 가 verbose 로그에 "adding N audio samples of silence" 로 남깁니다.
AUDIO_FILTER = "aresample=async=1:min_hard_comp=0.001:first_pts=0"
_SILENCE_RE = re.compile(r"adding (\d+) audio samples of silence")


def gap_filled_samples(ffmpeg_stderr: str) -> int:
    return sum(int(n) for n in _SILENCE_RE.findall(ffmpeg_stderr or ""))


def run_ingest(video_path, out_dir, cfg: dict) -> dict:
    video_path, out_dir = Path(video_path), Path(out_dir)
    src = probe_media(video_path)
    if not src["has_audio"]:
        raise IngestError("input has no audio stream")
    audio_dir, video_dir = out_dir / "audio", out_dir / "video"
    audio_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    fps = cfg["ingest"]["fps"]
    t_args = ["-t", str(src["audio_duration_str"])] if src.get("audio_duration_str") else []
    filled_48k = 0
    for sr in (48000, 16000):
        err = _ffmpeg(["-i", str(video_path), "-vn", "-ac", "1", "-ar", str(sr), "-af", AUDIO_FILTER, *t_args,
                       "-c:a", "pcm_s16le", str(audio_dir / f"mixture_{sr // 1000}k.wav")], loglevel="verbose")
        if sr == 48000:
            filled_48k = gap_filled_samples(err)
    _ffmpeg(["-i", str(video_path), "-an", "-r", str(fps), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-preset", "veryfast", str(video_dir / f"video_{fps}fps.mp4")])
    return {
        "source": {"fps": src["fps"], "width": src["width"], "height": src["height"],
                   "audio_channels": src["audio_channels"],
                   "audio_sample_rate": src["audio_sample_rate"],
                   "video_ms": src["duration_ms"], "audio_ms": src["audio_ms"]},
        "duration_ms": src["duration_ms"],
        "flags": compute_flags(src["duration_ms"], src["audio_ms"], cfg["ingest"]["av_mismatch_ms"])
        + ([f"audio_ts_gap_filled:{to_ms(filled_48k / 48000)}"] if filled_48k > 0 else []),  # 검사 아님, 기록
        "paths": {"mixture_48k": "audio/mixture_48k.wav", "mixture_16k": "audio/mixture_16k.wav",
                  "video": f"video/video_{fps}fps.mp4"},
    }
