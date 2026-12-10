"""Stage 5: 피치 유지 타임 스트레칭 + -16 LUFS 정규화 + BGM 더킹 믹싱 & MP4 Muxing."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import BASE_DIR
from .utils import run_ffmpeg

if TYPE_CHECKING:
    import numpy as np


def _ffmpeg_supports_filter(filter_name: str) -> bool:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-filters"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        return False
    pattern = re.compile(rf"\b{re.escape(filter_name)}\b")
    return any(pattern.search(line) for line in proc.stdout.splitlines())


def _resolve_time_stretch_backend(rubberband_path: str | None) -> str:
    """Windows 환경에서 사용 가능한 최적의 피치 유지 타임 스트레칭 백엔드 탐색"""
    if rubberband_path:
        rb_file = Path(rubberband_path).expanduser().resolve()
        if rb_file.is_file():
            rb_dir = str(rb_file.parent)
            os.environ["PATH"] = rb_dir + os.pathsep + os.environ.get("PATH", "")

    local_bin = BASE_DIR / "bin"
    if local_bin.is_dir():
        os.environ["PATH"] = str(local_bin) + os.pathsep + os.environ.get("PATH", "")

    has_pyrb = importlib.util.find_spec("pyrubberband") is not None
    has_rb_cli = (
        shutil.which("rubberband") is not None
        or shutil.which("rubberband-r3") is not None
    )
    if has_pyrb and has_rb_cli:
        return "pyrubberband"

    if _ffmpeg_supports_filter("rubberband"):
        print(
            "[Stage 5] standalone rubberband CLI가 없어 FFmpeg 내장 'rubberband' 필터를 사용합니다."
        )
        return "ffmpeg_rubberband"

    if _ffmpeg_supports_filter("atempo"):
        print(
            "[Stage 5] rubberband를 찾을 수 없어 FFmpeg 'atempo' 피치 유지 필터로 폴백합니다."
        )
        return "ffmpeg_atempo"

    print("[Stage 5] FFmpeg 필터를 사용할 수 없어 librosa.effects.time_stretch로 폴백합니다.")
    return "librosa"


def _time_stretch_with_ffmpeg(y: np.ndarray, sr: int, rate: float, filter_expr: str) -> np.ndarray:
    import numpy as np
    import soundfile as sf

    # Windows 파일 잠금 방지를 위해 TemporaryDirectory 내부 파일 경로 사용
    with tempfile.TemporaryDirectory() as tmpdir:
        in_wav = os.path.join(tmpdir, "in.wav")
        out_wav = os.path.join(tmpdir, "out.wav")
        sf.write(in_wav, y.astype(np.float32), sr, subtype="FLOAT")
        run_ffmpeg(
            [
                "-i", in_wav,
                "-filter:a", filter_expr,
                "-acodec", "pcm_f32le",
                "-ar", str(sr),
                "-ac", "1",
                out_wav,
            ],
            error_context=f"Stage 5 타임 스트레칭 ({filter_expr})",
        )
        y_out, _ = sf.read(out_wav, dtype="float32")
    if y_out.ndim > 1:
        y_out = np.mean(y_out, axis=1)
    return y_out.astype(np.float32)


def time_stretch_audio(y: np.ndarray, sr: int, rate: float, backend: str) -> np.ndarray:
    """피치 유지 타임 스트레칭 (rate > 1.0 이면 빠르게/짧게)"""
    import librosa
    import numpy as np

    if backend == "pyrubberband":
        try:
            import pyrubberband as pyrb

            return pyrb.time_stretch(y, sr, rate=rate).astype(np.float32)
        except Exception as exc:
            print(f"  [경고] pyrubberband 실행 실패({exc}) -> FFmpeg 폴백 시도")
            backend = "ffmpeg_rubberband" if _ffmpeg_supports_filter("rubberband") else "ffmpeg_atempo"

    if backend == "ffmpeg_rubberband":
        try:
            return _time_stretch_with_ffmpeg(y, sr, rate, f"rubberband=tempo={rate:.6f}")
        except Exception as exc:
            print(f"  [경고] FFmpeg rubberband 실패({exc}) -> atempo 폴백 시도")
            backend = "ffmpeg_atempo"

    if backend == "ffmpeg_atempo":
        try:
            return _time_stretch_with_ffmpeg(y, sr, rate, f"atempo={rate:.6f}")
        except Exception as exc:
            print(f"  [경고] FFmpeg atempo 실패({exc}) -> librosa 폴백 시도")

    return librosa.effects.time_stretch(y.astype(np.float32), rate=rate).astype(np.float32)


def stage5_postprocess_and_mux(
    segments_manifest: list[dict[str, Any]],
    bgm_wav: Path,
    silent_video: Path,
    work_dir: Path,
    rubberband_path: str | None = None,
) -> tuple[Path, Path, Path]:
    import librosa
    import numpy as np
    import pyloudnorm as pyln
    import soundfile as sf

    stretch_backend = _resolve_time_stretch_backend(rubberband_path)
    print(f"[Stage 5] 타임 스트레칭 백엔드: {stretch_backend}")

    bgm_audio, bgm_sr = sf.read(str(bgm_wav), dtype="float32")
    if bgm_audio.ndim == 1:
        bgm_audio = np.column_stack([bgm_audio, bgm_audio])
    total_samples = len(bgm_audio)

    dub_vocal_canvas = np.zeros((total_samples, 2), dtype=np.float32)
    ducking_envelope = np.ones(total_samples, dtype=np.float32)
    duck_gain = 10.0 ** (-6.0 / 20.0)  # 대사 구간 BGM -6dB 감쇄

    s5_dir = work_dir / "s5_post_mix"
    out_dir = work_dir / "output"
    s5_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    for seg in segments_manifest:
        y, sr = sf.read(seg["raw_tts_path"], dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)

        # 원본 발화 길이에 맞도록 배속 비율 결정 (0.88x ~ 1.0x). 1.0 을 넘는 빠르게 하기는 하지 않는다:
        # 말이 빨라지면 립싱크가 깨지므로, 칸보다 길면 그대로 두고 칸을 살짝 넘긴다.
        target_dur = seg["orig_duration_sec"]
        raw_dur = seg["raw_tts_duration_sec"]
        stretch_rate = max(0.88, min(1.0, raw_dur / max(0.2, target_dur)))

        if abs(stretch_rate - 1.0) > 0.03:
            y_stretched = time_stretch_audio(y, sr, stretch_rate, stretch_backend)
        else:
            y_stretched = y

        if sr != bgm_sr:
            y_stretched = librosa.resample(y_stretched, orig_sr=sr, target_sr=bgm_sr)

        # 양 끝 15ms 페이드 인/아웃 (클릭 노이즈 방지)
        fade_len = min(int(0.015 * bgm_sr), len(y_stretched) // 4)
        if fade_len > 0:
            y_stretched[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
            y_stretched[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

        synced_wav = s5_dir / f"seg_{seg['segment_id']:04d}_synced.wav"
        sf.write(str(synced_wav), y_stretched, bgm_sr)
        seg["time_stretch_rate"] = round(float(stretch_rate), 3)
        seg["synced_tts_duration_sec"] = round(len(y_stretched) / float(bgm_sr), 2)

        s_idx = max(0, int(seg["start_sec"] * bgm_sr))
        e_idx = min(total_samples, s_idx + len(y_stretched))
        act_len = e_idx - s_idx
        if act_len > 0:
            dub_vocal_canvas[s_idx:e_idx, 0] += y_stretched[:act_len]
            dub_vocal_canvas[s_idx:e_idx, 1] += y_stretched[:act_len]
            ducking_envelope[s_idx:e_idx] = duck_gain

    # 1) 더빙 보컬 -16.0 LUFS 정규화
    if total_samples > int(0.4 * bgm_sr):
        meter = pyln.Meter(bgm_sr)
        curr_lufs = meter.integrated_loudness(dub_vocal_canvas)
        if not np.isinf(curr_lufs) and not np.isnan(curr_lufs):
            dub_vocal_canvas = pyln.normalize.loudness(dub_vocal_canvas, curr_lufs, -16.0)

    # 2) Sidechain Ducking 엔벨로프 스무딩(200ms) 및 원본 BGM과 합성
    kernel_len = max(1, int(0.20 * bgm_sr))
    kernel = np.ones(kernel_len, dtype=np.float32) / float(kernel_len)
    ducking_envelope = np.convolve(ducking_envelope, kernel, mode="same")
    final_mixed_audio = np.clip(
        dub_vocal_canvas + (bgm_audio * ducking_envelope[:, np.newaxis]),
        -0.98,
        0.98,
    )

    final_mix_wav = s5_dir / "final_mixed_master.wav"
    final_dubbed_mp4 = out_dir / "output_dubbed_ko.mp4"
    manifest_json = work_dir / "dubbing_manifest.json"

    sf.write(str(final_mix_wav), final_mixed_audio, bgm_sr)

    # 3) FFmpeg 무손실 비디오 + 최종 마스터 오디오 Muxing
    run_ffmpeg(
        [
            "-i", str(silent_video),
            "-i", str(final_mix_wav),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
            "-map", "0:v:0", "-map", "1:a:0", "-shortest",
            str(final_dubbed_mp4),
        ],
        error_context="Stage 5 최종 MP4 Muxing",
    )

    manifest_json.write_text(
        json.dumps(
            {"job_id": "windows_e2e_pipeline", "segments": segments_manifest},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 95)
    print("🎉 [Stage 5 & 최종 완료] 한국어 더빙 마스터 오디오 및 최종 MP4 영상 패키징 성공!")
    print("-" * 95)
    for seg in segments_manifest:
        print(
            f"  Seg #{seg['segment_id']} | 원본 영어 구간: {seg['orig_duration_sec']:.2f}s "
            f"-> 최종 동기화된 한국어 길이: {seg['synced_tts_duration_sec']:.2f}s "
            f"(배속: {seg['time_stretch_rate']}x)"
        )
    print("-" * 95)
    print(f"📋 중앙 매니페스트 JSON 저장 위치 : {manifest_json}")
    print(f"🎧 최종 마스터 오디오 저장 위치   : {final_mix_wav}")
    print(f"🎬 최종 한국어 더빙 영상 저장 위치: {final_dubbed_mp4}")
    print("=" * 95)
    return final_mix_wav, final_dubbed_mp4, manifest_json
