"""Stage 0: 입력 영상에서 원본 오디오(44.1kHz WAV) 및 무손실 무음 비디오 분리."""

from __future__ import annotations

from pathlib import Path

from .utils import run_ffmpeg


def stage0_extract_media(input_video_path: Path, work_dir: Path) -> tuple[Path, Path]:
    import soundfile as sf

    raw_44k_wav = work_dir / "s0_media" / "raw_44k.wav"
    silent_video = work_dir / "s0_media" / "video_only.mp4"

    run_ffmpeg(
        [
            "-i", str(input_video_path),
            "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
            str(raw_44k_wav),
        ],
        error_context="Stage 0 오디오 추출",
    )
    run_ffmpeg(
        [
            "-i", str(input_video_path),
            "-an", "-vcodec", "copy",
            str(silent_video),
        ],
        error_context="Stage 0 무음 비디오 분리",
    )

    info_raw = sf.info(str(raw_44k_wav))
    print("=" * 80)
    print("원본 영어 강의 영상 :", input_video_path)
    print(
        f"1) 추출된 원본 오디오: {raw_44k_wav.name} "
        f"({info_raw.duration:.2f}초, {info_raw.samplerate}Hz, {info_raw.channels}ch)"
    )
    print(
        f"2) 무손실 무음 비디오: {silent_video.name} "
        f"({silent_video.stat().st_size / 1024:.1f} KB)"
    )
    print("=" * 80)
    return raw_44k_wav, silent_video
