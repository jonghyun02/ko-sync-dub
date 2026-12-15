"""음성 검증, 네이티브 길이 제어(tokens), 최적 발화 구간 탐색, 라우드니스 정규화 및 오디오 유틸리티.

표준 라이브러리(+ 선택적 FFmpeg)만 사용하므로 dub 환경과 moss 환경 모두에서 안전하게 임포트할 수 있다.
"""

from __future__ import annotations

import array
import hashlib
import io
import math
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

MOSS_AUDIO_FRAME_RATE = 12.5
MIN_TARGET_TOKENS = 4
MAX_TARGET_TOKENS = 1500
MIN_REF_SPEECH_RMS = 0.005
MAX_REF_AUDIO_DURATION_SEC = 10.0
MIN_REF_DURATION_SEC = 0.2
MAX_REF_HARD_DURATION_SEC = 30.0
SPEECH_NORM_TARGET_RMS_DB = -18.0
SPEECH_NORM_MAX_GAIN_DB = 9.0

_CJK_SYLLABLE_LANGS = frozenset({"ko", "ja", "zh", "yue"})


def compute_speaker_seed(speaker_id: str, attempt: int = 1, base_seed: int | None = None) -> int:
    """화자 ID 기반 결정적 양의 31비트 시드(동일 화자 음색 일관성 유지, 재시도마다 +1)."""
    spk = (speaker_id or "default").strip() or "default"
    prefix = f"moss-tts-spk:{spk}" if base_seed is None else f"moss-tts-spk:{int(base_seed)}:{spk}"
    digest = hashlib.sha256(prefix.encode("utf-8")).digest()
    base = int.from_bytes(digest[:4], "big")
    return ((base + max(0, int(attempt) - 1)) % ((1 << 31) - 1)) + 1


def compute_guided_duration(
    text: str,
    target_duration_sec: float | None,
    language: str = "ko",
) -> float | None:
    """자연 발화 속도 범위 안에서 MOSS-TTS 길이 제어 목표 초를 산출한다.

    - 요청 슬롯이 대사 글자 수 대비 지나치게 길면 None을 반환해 MOSS-TTS가 자연 1.0x 속도로 말하게 둔다.
    - 요청 슬롯이 명료한 발화에 필요한 최소 길이보다 짧으면 min_dur로 상향 보정한다.
    """
    if target_duration_sec is None or not math.isfinite(target_duration_sec) or target_duration_sec <= 0.0:
        return None
    cleaned = (text or "").strip()
    if not cleaned:
        return None

    minor_pauses = len(re.findall(r"[,;:·、，；]+", cleaned))
    major_pauses = len(re.findall(r"[.!?…。！？]+", cleaned))
    punct_sec = minor_pauses * 0.15 + major_pauses * 0.25

    lang_key = (language or "ko").split("-")[0].lower()
    if lang_key in _CJK_SYLLABLE_LANGS:
        spoken_units = sum(
            1
            for ch in cleaned
            if ch.isalnum() or "\uac00" <= ch <= "\ud7a3" or "\u4e00" <= ch <= "\u9fff"
        )
        if spoken_units <= 0:
            return None
        min_dur = max(0.6, spoken_units / 7.2 + punct_sec)
        max_dur = max(1.0, spoken_units / 3.6 + punct_sec)
    else:
        word_units = len(cleaned.split())
        if word_units <= 0:
            return None
        min_dur = max(0.6, word_units / 3.8 + punct_sec)
        max_dur = max(1.0, word_units / 1.9 + punct_sec)

    dur = float(target_duration_sec)
    if dur > max_dur:
        return None
    if dur < min_dur:
        return round(min_dur, 2)
    return round(dur, 2)


def resolve_target_tokens(
    text: str,
    *,
    target_tokens: int | None = None,
    target_duration_sec: float | None = None,
    language: str = "ko",
    auto_duration_guard: bool = True,
) -> int | None:
    """MOSS-TTS 프레임 토큰 수(12.5 Hz)를 자연 발화 가드와 함께 결정한다."""
    if target_tokens is not None:
        return max(MIN_TARGET_TOKENS, min(MAX_TARGET_TOKENS, int(target_tokens)))
    if target_duration_sec is None or not math.isfinite(target_duration_sec) or target_duration_sec <= 0.0:
        return None
    dur = (
        compute_guided_duration(text, target_duration_sec, language=language)
        if auto_duration_guard
        else float(target_duration_sec)
    )
    if dur is None or dur <= 0.0:
        return None
    est = int(round(float(dur) * MOSS_AUDIO_FRAME_RATE))
    return max(MIN_TARGET_TOKENS, min(MAX_TARGET_TOKENS, est))


def is_valid_wav_file(path: Path) -> bool:
    """16비트 PCM WAV 파일이 정상적으로 열리고 프레임이 있는지 확인."""
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getnframes() > 0 and wf.getframerate() > 0 and wf.getsampwidth() == 2
    except Exception:
        return False


def is_clean_pcm16_wav(raw: bytes) -> bool:
    """바이트 버퍼가 유효한 16비트 PCM RIFF/WAVE인지 확인."""
    if len(raw) <= 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return False
    try:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            return wf.getsampwidth() == 2 and wf.getframerate() >= 8000 and wf.getnframes() > 0
    except Exception:
        return False


def slice_pcm16_wav(raw: bytes, start_sec: float, end_sec: float) -> bytes:
    """16비트 PCM WAV 바이트에서 [start_sec, end_sec] 구간을 잘라 새 WAV 바이트로 반환."""
    with wave.open(io.BytesIO(raw), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        total = wf.getnframes()
        s_idx = max(0, min(total, int(round(max(0.0, start_sec) * sr))))
        e_idx = max(s_idx, min(total, int(round(end_sec * sr))))
        wf.setpos(s_idx)
        frames = wf.readframes(e_idx - s_idx)
    out = io.BytesIO()
    with wave.open(out, "wb") as owf:
        owf.setnchannels(ch)
        owf.setsampwidth(sw)
        owf.setframerate(sr)
        owf.writeframes(frames)
    return out.getvalue()


def slice_wav_file_to_bytes(wav_path: Path, start_sec: float, end_sec: float) -> bytes:
    """16비트 PCM WAV 파일에서 [start_sec, end_sec] 구간을 잘라 WAV 바이트로 반환."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        total = wf.getnframes()
        s_idx = max(0, min(total, int(round(max(0.0, start_sec) * sr))))
        e_idx = max(s_idx, min(total, int(round(end_sec * sr))))
        wf.setpos(s_idx)
        frames = wf.readframes(e_idx - s_idx)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as owf:
        owf.setnchannels(ch)
        owf.setsampwidth(sw)
        owf.setframerate(sr)
        owf.writeframes(frames)
    return buf.getvalue()


def _read_pcm_frame_energies_and_peak(
    wav_source: str | Path | bytes,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    frame_sec: float = 0.05,
) -> tuple[float, list[float], int, float]:
    """16비트 PCM WAV 에서 프레임별 평균 제곱 진폭(에너지)과 실제 샘플 진피크(0~1)를 한 번에 읽는다."""
    source_obj: Any = io.BytesIO(wav_source) if isinstance(wav_source, (bytes, bytearray)) else str(wav_source)
    try:
        with wave.open(source_obj, "rb") as wf:
            if wf.getsampwidth() != 2:
                return frame_sec, [], wf.getframerate(), 0.0
            framerate = int(wf.getframerate() or 0)
            channels = int(wf.getnchannels() or 1)
            total_frames = int(wf.getnframes() or 0)
            if framerate <= 0 or channels <= 0 or total_frames <= 0:
                return frame_sec, [], framerate, 0.0
            start_frame = max(0, min(total_frames, int(round(max(0.0, start_sec) * framerate))))
            end_frame = (
                total_frames
                if end_sec is None
                else max(start_frame, min(total_frames, int(round(end_sec * framerate))))
            )
            n_frames = end_frame - start_frame
            if n_frames <= 0:
                return frame_sec, [], framerate, 0.0
            chunk_frames = max(1, int(round(frame_sec * framerate)))
            actual_frame_sec = chunk_frames / float(framerate)
            wf.setpos(start_frame)
            energies: list[float] = []
            sample_peak = 0.0
            remaining = n_frames
            read_batch = chunk_frames * 50
            while remaining > 0:
                to_read = min(remaining, read_batch)
                raw = wf.readframes(to_read)
                if not raw:
                    break
                samples = array.array("h")
                samples.frombytes(raw)
                if sys.byteorder == "big":
                    samples.byteswap()
                frames_read = len(samples) // channels
                if frames_read <= 0:
                    break
                remaining -= frames_read
                if samples:
                    raw_used = samples[: frames_read * channels]
                    b_peak = max(abs(min(raw_used)), abs(max(raw_used))) / 32768.0
                    if b_peak > sample_peak:
                        sample_peak = b_peak
                inv_sq = 1.0 / (32768.0 * 32768.0)
                for offset in range(0, frames_read, chunk_frames):
                    end_f = min(frames_read, offset + chunk_frames)
                    block_raw = samples[offset * channels : end_f * channels]
                    if block_raw:
                        energies.append(sum(s * s for s in block_raw) * inv_sq / len(block_raw))
            return actual_frame_sec, energies, framerate, sample_peak
    except (OSError, EOFError, wave.Error, ValueError):
        return frame_sec, [], 0, 0.0


def read_pcm_frame_energies(
    wav_source: str | Path | bytes,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    frame_sec: float = 0.05,
) -> tuple[float, list[float], int]:
    """16비트 PCM WAV 파일 또는 바이트 버퍼에서 프레임별 평균 제곱 진폭(에너지)을 읽는다."""
    actual_frame_sec, energies, framerate, _ = _read_pcm_frame_energies_and_peak(
        wav_source, start_sec=start_sec, end_sec=end_sec, frame_sec=frame_sec
    )
    return actual_frame_sec, energies, framerate


def analyze_wav_speech_metrics(
    wav_source: str | Path | bytes,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> tuple[float, float, float, float]:
    """16비트 PCM WAV의 (rms, active_ratio, peak, total_duration_sec)를 반환."""
    source_obj: Any = io.BytesIO(wav_source) if isinstance(wav_source, (bytes, bytearray)) else str(wav_source)
    try:
        with wave.open(source_obj, "rb") as wf:
            fr = wf.getframerate() or 1
            total_dur = wf.getnframes() / float(fr)
    except Exception:
        total_dur = 0.0

    _, energies, _ = read_pcm_frame_energies(wav_source, start_sec=start_sec, end_sec=end_sec)
    if not energies:
        return 0.0, 0.0, 0.0, total_dur
    threshold_sq = MIN_REF_SPEECH_RMS * MIN_REF_SPEECH_RMS
    mean_sq = sum(energies) / len(energies)
    rms = math.sqrt(max(0.0, mean_sq))
    active_ratio = sum(1 for e in energies if e >= threshold_sq) / len(energies)
    peak = math.sqrt(max(energies))
    return rms, active_ratio, peak, total_dur


def find_best_subwindow(
    wav_source: str | Path | bytes,
    start_sec: float,
    end_sec: float,
    max_window_sec: float,
) -> tuple[float, float]:
    """[start_sec, end_sec] 안에서 active_ratio * rms 점수가 가장 높은 최대 max_window_sec 구간을 찾는다."""
    s = max(0.0, float(start_sec))
    e = max(s, float(end_sec))
    span = e - s
    if span <= max_window_sec or max_window_sec <= 0.0:
        return s, e

    actual_frame_sec, energies, _ = read_pcm_frame_energies(wav_source, start_sec=s, end_sec=e)
    if not energies or actual_frame_sec <= 0.0:
        return s, s + max_window_sec

    win_bins = max(1, int(round(max_window_sec / actual_frame_sec)))
    if win_bins >= len(energies):
        return s, min(e, s + max_window_sec)

    step_bins = max(1, int(round(0.5 / actual_frame_sec)))
    threshold_sq = MIN_REF_SPEECH_RMS * MIN_REF_SPEECH_RMS

    prefix_e = [0.0] * (len(energies) + 1)
    prefix_a = [0] * (len(energies) + 1)
    for idx, val in enumerate(energies):
        prefix_e[idx + 1] = prefix_e[idx] + val
        prefix_a[idx + 1] = prefix_a[idx] + (1 if val >= threshold_sq else 0)

    best_score = -1.0
    best_idx = 0
    max_start_idx = len(energies) - win_bins
    candidate_starts = list(range(0, max_start_idx + 1, step_bins))
    if candidate_starts[-1] != max_start_idx:
        candidate_starts.append(max_start_idx)

    for idx in candidate_starts:
        end_idx = idx + win_bins
        mean_sq = (prefix_e[end_idx] - prefix_e[idx]) / win_bins
        rms = math.sqrt(max(0.0, mean_sq))
        active_ratio = (prefix_a[end_idx] - prefix_a[idx]) / win_bins
        score = active_ratio * rms
        if score > best_score:
            best_score = score
            best_idx = idx

    win_start = s + best_idx * actual_frame_sec
    win_end = min(e, win_start + max_window_sec)
    return win_start, win_end


def compute_speech_gain_db(
    wav_source: str | Path | bytes,
    target_rms_db: float = SPEECH_NORM_TARGET_RMS_DB,
    max_gain_db: float = SPEECH_NORM_MAX_GAIN_DB,
) -> float:
    """활성 발화 구간 RMS를 target_rms_db(-18 dBFS)로 맞추는 피크 안전 게인(dB)을 계산한다."""
    _, energies, _, sample_peak = _read_pcm_frame_energies_and_peak(wav_source)
    if not energies:
        return 0.0
    threshold_sq = MIN_REF_SPEECH_RMS * MIN_REF_SPEECH_RMS
    active = [e for e in energies if e >= threshold_sq]
    if not active:
        return 0.0
    active_rms = math.sqrt(sum(active) / len(active))
    cur_db = 20.0 * math.log10(max(active_rms, 1e-6))
    gain = max(-float(max_gain_db), min(float(max_gain_db), float(target_rms_db) - cur_db))
    peak = max(sample_peak, math.sqrt(max(energies)))
    if gain > 0.0 and peak > 1e-6:
        max_safe_gain = 20.0 * math.log10(0.89 / peak)
        gain = min(gain, max(0.0, max_safe_gain))
    if abs(gain) < 0.5:
        return 0.0
    return round(gain, 2)


def build_atempo_filter(speed_ratio: float) -> str:
    """임의 배속(0.25~4.0)을 FFmpeg atempo [0.5, 2.0] 단계 체인으로 구성한다."""
    val = float(speed_ratio)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"유효하지 않은 speed_ratio 입니다: {speed_ratio!r}")
    ratio = max(0.25, min(val, 4.0))
    stages: list[str] = []
    while ratio > 2.0:
        stages.append("atempo=2.0000")
        ratio /= 2.0
    while ratio < 0.5:
        stages.append("atempo=0.5000")
        ratio /= 0.5
    stages.append(f"atempo={ratio:.4f}")
    return ",".join(stages)


def convert_audio_to_ref_wav(
    raw_bytes: bytes,
    *,
    filename: str = "input.wav",
    start_sec: float | None = None,
    end_sec: float | None = None,
    max_duration_sec: float = MAX_REF_AUDIO_DURATION_SEC,
) -> tuple[bytes, float, float]:
    """임의 오디오 바이트를 48kHz 모노 PCM16 WAV(<= max_duration_sec, 최적 발화 구간)로 정규화한다."""
    if not raw_bytes or len(raw_bytes) <= 44:
        raise ValueError("참고 오디오가 비어 있거나 너무 짧습니다.")
    if start_sec is not None and (not math.isfinite(float(start_sec)) or float(start_sec) < 0.0):
        raise ValueError(f"유효하지 않은 start_sec 입니다: {start_sec!r}")
    if end_sec is not None and (not math.isfinite(float(end_sec)) or float(end_sec) <= 0.0):
        raise ValueError(f"유효하지 않은 end_sec 입니다: {end_sec!r}")
    if not math.isfinite(float(max_duration_sec)) or float(max_duration_sec) < MIN_REF_DURATION_SEC:
        raise ValueError(f"유효하지 않은 max_duration_sec 입니다: {max_duration_sec!r}")

    ext = Path(filename or "input.wav").suffix.lower() or ".wav"
    if len(ext) > 10 or not ext.startswith(".") or not ext[1:].isalnum():
        ext = ".wav"

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_path = tmp_dir / f"src{ext}"
            norm_path = tmp_dir / "norm.wav"
            src_path.write_bytes(raw_bytes)
            cmd = [ffmpeg_bin, "-nostdin", "-y"]
            if start_sec is not None and start_sec > 0.0:
                cmd.extend(["-ss", f"{float(start_sec):.3f}"])
            if end_sec is not None:
                base_s = max(0.0, float(start_sec or 0.0))
                if end_sec <= base_s + MIN_REF_DURATION_SEC:
                    raise ValueError("end_sec 은 start_sec 보다 최소 0.2초 커야 합니다.")
                cmd.extend(["-t", f"{float(end_sec - base_s):.3f}"])
            cmd.extend([
                "-i", str(src_path),
                "-vn", "-acodec", "pcm_s16le", "-ar", "48000", "-ac", "1",
                str(norm_path),
            ])
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
            if proc.returncode != 0 or not norm_path.is_file() or norm_path.stat().st_size <= 44:
                raise ValueError(f"참고 오디오 디코딩 실패: {proc.stderr[-200:].strip()}")
            norm_bytes = norm_path.read_bytes()
    else:
        if not is_clean_pcm16_wav(raw_bytes):
            raise ValueError("ffmpeg 가 없을 때는 PCM16 RIFF/WAVE 참고 오디오만 사용할 수 있습니다.")
        norm_bytes = raw_bytes
        if start_sec is not None or end_sec is not None:
            _, _, _, total_dur = analyze_wav_speech_metrics(norm_bytes)
            s_val = max(0.0, float(start_sec or 0.0))
            e_val = float(end_sec) if end_sec is not None else total_dur
            if e_val <= s_val + MIN_REF_DURATION_SEC:
                raise ValueError("end_sec 은 start_sec 보다 최소 0.2초 커야 합니다.")
            norm_bytes = slice_pcm16_wav(norm_bytes, s_val, e_val)

    rms, _, _, dur_sec = analyze_wav_speech_metrics(norm_bytes)
    if dur_sec < MIN_REF_DURATION_SEC:
        raise ValueError("참고 오디오 길이는 최소 0.2초 이상이어야 합니다.")
    if dur_sec > max_duration_sec:
        win_s, win_e = find_best_subwindow(norm_bytes, 0.0, dur_sec, max_duration_sec)
        norm_bytes = slice_pcm16_wav(norm_bytes, win_s, win_e)
        rms, _, _, dur_sec = analyze_wav_speech_metrics(norm_bytes)

    if rms < MIN_REF_SPEECH_RMS:
        raise ValueError("참고 오디오가 무음으로 감지되었습니다.")

    return norm_bytes, round(dur_sec, 3), round(rms, 5)
