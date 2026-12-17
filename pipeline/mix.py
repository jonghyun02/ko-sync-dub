"""Stage 5: 비대칭 헤드룸 1.0x 무왜곡 정렬 + 활성 발화 라우드니스 정규화 + 48kHz 타임라인 배치·사이드체인 더킹 믹싱 & MP4 리먹싱.


<소리를 맞추고 섞는 방식 정리>
moss-tts-service 의 타임라인 리믹싱 엔진(remixer.py)을 ko-sync-dub 파이프라인에 맞춰 통합했습니다:
  - 단조 비겹침 타임라인(compute_effective_timeline)으로 문장 겹침 방지 및 경계 30ms 페이드 아웃
  - 짧은 발화는 1.0x 원속도 유지 + 무음 패딩, 초과분은 뒤 공백 헤드룸을 우선 빌리고 부족할 때만 max_speed_clamp(1.10x) 이내 정렬(끝이 잘릴 때만 1.35x 까지)
  - 세그먼트별 활성 발화 구간 -18.0 dBFS 라우드니스 정규화 + 피크 리미터(alimiter=0.95)
  - 40문장 배치 FFmpeg filter_complex 48kHz 스테레오 믹싱 + sidechaincompress BGM 더킹
  - 립싱크용 순수 더빙 보컬 스템(work/s5_post_mix/dub_vocals.wav) 동시 출력
  - H.264 yuv420p MP4 무손실 stream-copy 우선 + 자동 libx264 폴백 & +faststart
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audio_utils import (
    analyze_wav_speech_metrics,
    build_atempo_filter,
    compute_speech_gain_db,
    is_valid_wav_file,
)
from .utils import clean_subprocess_env
from .config import (
    MIX_BGM_VOLUME,
    MIX_MAX_HEADROOM_BORROW_SEC,
    MIX_MAX_SPEED_CLAMP,
    MIX_OVERFLOW_SPEED_CLAMP,
    MIX_MIN_INTER_SEGMENT_PAUSE_SEC,
    MIX_OUTPUT_SAMPLE_RATE,
    MIX_TARGET_RMS_DB,
    MIX_VOCAL_VOLUME,
)

OUTPUT_SAMPLE_RATE = MIX_OUTPUT_SAMPLE_RATE


def _env_float(name: str, default: float, *, lo: float, hi: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        v = float(raw.strip())
        if not math.isfinite(v):
            return default
    except ValueError:
        return default
    return max(lo, min(hi, v))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _replace_file(tmp: Path, dest: Path) -> None:
    """Windows 파일 잠금에 대비해 짧게 재시도하며 원자적으로 교체합니다."""
    for _ in range(40):
        try:
            os.replace(tmp, dest)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, dest)


@dataclass(frozen=True)
class TimelineSegment:
    """타임라인 정렬 및 배치용 세그먼트 사양."""

    segment_id: int
    start_sec: float
    end_sec: float
    raw_tts_path: Path
    volume: float = 1.0
    align_to_slot: bool = True
    max_headroom_sec: float | None = None


@dataclass(frozen=True)
class RemixOptions:
    """정렬·라우드니스·BGM 더킹·영상 리먹싱 설정."""

    bgm_volume: float = MIX_BGM_VOLUME
    vocal_volume: float = MIX_VOCAL_VOLUME
    duck_bgm: bool = True
    normalize_loudness: bool = True
    target_rms_db: float = MIX_TARGET_RMS_DB
    max_speed_clamp: float = MIX_MAX_SPEED_CLAMP
    stretch_short_audio: bool = False
    min_inter_segment_pause_sec: float = MIX_MIN_INTER_SEGMENT_PAUSE_SEC
    max_headroom_borrow_sec: float = MIX_MAX_HEADROOM_BORROW_SEC
    total_duration_sec: float | None = None
    video_codec: str = "auto"  # auto | copy | h264

    @classmethod
    def from_env(cls) -> RemixOptions:
        vcodec = (os.environ.get("DUBAPP_MIX_VIDEO_CODEC") or "auto").strip().lower()
        if vcodec not in {"auto", "copy", "h264"}:
            vcodec = "auto"
        return cls(
            bgm_volume=_env_float("DUBAPP_MIX_BGM_VOLUME", MIX_BGM_VOLUME, lo=0.0, hi=4.0),
            vocal_volume=_env_float("DUBAPP_MIX_VOCAL_VOLUME", MIX_VOCAL_VOLUME, lo=0.0, hi=4.0),
            duck_bgm=_env_bool("DUBAPP_MIX_DUCK_BGM", True),
            normalize_loudness=_env_bool("DUBAPP_MIX_NORMALIZE_LOUDNESS", True),
            target_rms_db=_env_float("DUBAPP_MIX_TARGET_RMS_DB", MIX_TARGET_RMS_DB, lo=-35.0, hi=-6.0),
            max_speed_clamp=_env_float("DUBAPP_MIX_MAX_SPEED_CLAMP", MIX_MAX_SPEED_CLAMP, lo=1.0, hi=2.0),
            stretch_short_audio=_env_bool("DUBAPP_MIX_STRETCH_SHORT_AUDIO", False),
            min_inter_segment_pause_sec=_env_float(
                "DUBAPP_MIX_MIN_PAUSE_SEC", MIX_MIN_INTER_SEGMENT_PAUSE_SEC, lo=0.0, hi=5.0
            ),
            max_headroom_borrow_sec=_env_float(
                "DUBAPP_MIX_MAX_HEADROOM_SEC", MIX_MAX_HEADROOM_BORROW_SEC, lo=0.0, hi=10.0
            ),
            video_codec=vcodec,
        )


@dataclass(frozen=True)
class AlignedClip:
    """48kHz 스테레오로 정렬·정규화된 개별 세그먼트 클립."""

    segment_id: int
    start_sec: float
    end_sec: float
    aligned_wav_path: Path
    raw_duration_sec: float
    aligned_duration_sec: float
    applied_speed: float
    applied_gain_db: float
    volume: float


def _require_ffmpeg() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Stage 5 리믹싱을 위해 PATH 에 ffmpeg 가 필요합니다.")
    return ffmpeg_bin


def _run_ffmpeg_cmd(cmd: list[str], *, timeout_sec: float = 300.0) -> tuple[int, str, str]:
    _require_ffmpeg()
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        env=clean_subprocess_env(strip_hf=True),
    )
    return proc.returncode, proc.stdout, proc.stderr


def _run_ffmpeg_filter_complex(
    base_cmd: list[str],
    filter_text: str,
    script_path: Path,
    tail_args: list[str],
    *,
    timeout_sec: float = 300.0,
) -> tuple[int, str, str]:
    """필터 그래프가 짧으면 인라인 -filter_complex, 길면(>12KB) 스크립트 파일로 실행합니다."""
    if len(filter_text) <= 12000:
        return _run_ffmpeg_cmd([*base_cmd, "-filter_complex", filter_text, *tail_args], timeout_sec=timeout_sec)

    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(filter_text, encoding="utf-8")
    code, out, err = _run_ffmpeg_cmd(
        [*base_cmd, "-/filter_complex", str(script_path), *tail_args],
        timeout_sec=timeout_sec,
    )
    if code != 0 and "unrecognized option" in (err or "").lower():
        code, out, err = _run_ffmpeg_cmd(
            [*base_cmd, "-filter_complex_script", str(script_path), *tail_args],
            timeout_sec=timeout_sec,
        )
    return code, out, err


def probe_media_info(media_path: Path) -> dict[str, Any]:
    """ffprobe 로 길이와 오디오/비디오 스트림 메타데이터를 조회합니다."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        raise RuntimeError("미디어 스트림 검사를 위해 PATH 에 ffprobe 가 필요합니다.")
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,codec_name,pix_fmt,width,height",
        "-of",
        "json",
        str(media_path),
    ]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30.0,
        env=clean_subprocess_env(strip_hf=True),
    )
    if proc.returncode != 0:
        raise ValueError(f"미디어 파일 분석 실패({media_path.name}): {proc.stderr[-200:].strip()}")

    payload = json.loads(proc.stdout or "{}")
    fmt_dur_raw = (payload.get("format") or {}).get("duration")
    duration_sec = 0.0
    if fmt_dur_raw is not None:
        try:
            parsed = float(fmt_dur_raw)
            if math.isfinite(parsed) and parsed > 0.0:
                duration_sec = parsed
        except (TypeError, ValueError):
            pass

    has_video = False
    has_audio = False
    video_codec = ""
    pix_fmt = ""
    width = 0
    height = 0
    for stream in payload.get("streams") or []:
        stype = str(stream.get("codec_type") or "").lower()
        if stype == "video" and not has_video:
            has_video = True
            video_codec = str(stream.get("codec_name") or "").lower()
            pix_fmt = str(stream.get("pix_fmt") or "").lower()
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
        elif stype == "audio":
            has_audio = True

    return {
        "duration_sec": duration_sec,
        "has_video": has_video,
        "has_audio": has_audio,
        "video_codec": video_codec,
        "pix_fmt": pix_fmt,
        "width": width,
        "height": height,
    }


def compute_effective_timeline(segments: list[TimelineSegment]) -> dict[int, tuple[int, int, int]]:
    """세그먼트별 단조 비겹침 (delay_ms, eff_end_ms, clamped_ms) 타임라인을 계산합니다."""
    ordered = [seg for _, seg in sorted(enumerate(segments), key=lambda pair: (pair[1].start_sec, pair[0]))]
    result: dict[int, tuple[int, int, int]] = {}
    prev_end_ms: int | None = None
    for seg in ordered:
        raw_start_ms = max(0, int(round(seg.start_sec * 1000)))
        delay_ms = max(prev_end_ms, raw_start_ms) if prev_end_ms is not None else raw_start_ms
        clamped_ms = delay_ms - raw_start_ms
        dur_ms = max(int(round((seg.end_sec - seg.start_sec) * 1000)), 0)
        eff_end_ms = delay_ms + dur_ms
        result[seg.segment_id] = (delay_ms, eff_end_ms, clamped_ms)
        prev_end_ms = max(prev_end_ms, eff_end_ms) if prev_end_ms is not None else eff_end_ms
    return result


def compute_segment_alignment_plan(
    raw_duration_sec: float,
    *,
    slot_duration_sec: float,
    next_start_sec: float | None,
    seg_end_sec: float,
    options: RemixOptions,
    align_to_slot: bool = True,
    max_headroom_sec: float | None = None,
    video_end_sec: float | None = None,
) -> tuple[float, float]:
    """비대칭 헤드룸 기반 (applied_speed, target_aligned_duration_sec) 정렬 계획을 산출합니다.

    - 슬롯보다 짧으면 1.0x 원속도를 유지한 채 무음 패딩(stretch_short_audio=False 기본).
    - 슬롯보다 길지만 다음 세그먼트 전 여유 공백(headroom) 안에 들어가면 1.0x 원속도 유지.
    - 여유 공백까지 넘길 때만 max_speed_clamp(기본 1.10x) 이내에서 완만하게 가속합니다.
    - 그래도 다음 대사(또는 영상 끝)에 걸려 끝부분이 잘릴 때만 잘리지 않을 만큼 최대 1.35x 까지 더 올립니다.
    """
    target_dur = max(0.05, float(slot_duration_sec))
    raw_dur = max(0.01, float(raw_duration_sec))
    if not align_to_slot:
        return 1.0, raw_dur

    borrow_cap = options.max_headroom_borrow_sec if max_headroom_sec is None else max(0.0, float(max_headroom_sec))
    end_limit = video_end_sec if (video_end_sec is not None and video_end_sec > 0.0) else options.total_duration_sec
    hard_limit_dur: float | None = None  # 이 길이를 넘으면 믹싱에서 끝부분이 잘립니다
    if next_start_sec is not None:
        gap_sec = max(0.0, float(next_start_sec) - float(seg_end_sec))
        hard_limit_dur = target_dur + gap_sec
        headroom_sec = min(
            max(0.0, gap_sec - options.min_inter_segment_pause_sec),
            borrow_cap,
        )
    elif end_limit is not None and end_limit > 0.0:
        hard_limit_dur = target_dur + max(0.0, float(end_limit) - float(seg_end_sec))
        headroom_sec = min(max(0.0, float(end_limit) - float(seg_end_sec)), borrow_cap)
    else:
        headroom_sec = borrow_cap

    effective_target_dur = target_dur + headroom_sec
    ratio = raw_dur / target_dur

    if ratio <= 1.0:
        if options.stretch_short_audio:
            speed = min(max(ratio, 0.85), options.max_speed_clamp)
        else:
            speed = 1.0
        return round(speed, 4), round(target_dur, 3)

    if headroom_sec > 0.0 and raw_dur <= effective_target_dur:
        align_dur = min(effective_target_dur, max(target_dur, raw_dur + 0.05))
        return 1.0, round(align_dur, 3)

    fit_dur = effective_target_dur if headroom_sec > 0.0 else target_dur
    # dubsel 이 쉼 보존을 위해 헤드룸을 0 으로 막은 덩어리는 쉼 침범 대신 배속 상한을 소폭 완화(최대 1.35x)해 맞춥니다
    overflow_cap = max(options.max_speed_clamp, MIX_OVERFLOW_SPEED_CLAMP)
    speed_cap = overflow_cap if max_headroom_sec == 0.0 else options.max_speed_clamp
    speed = min(max(raw_dur / fit_dur, 1.0), speed_cap)
    if hard_limit_dur is not None and raw_dur / speed > hard_limit_dur:
        speed = min(raw_dur / hard_limit_dur, overflow_cap)
    return round(speed, 4), round(fit_dur, 3)


def align_segment_audio_file(
    src_audio_path: Path,
    *,
    out_wav: Path,
    segment: TimelineSegment,
    next_start_sec: float | None,
    options: RemixOptions,
    video_end_sec: float | None = None,
) -> AlignedClip:
    """개별 TTS WAV 에 라우드니스 정규화(-18 dBFS), 비대칭 속도 정렬, 페이드·패딩을 적용해 48kHz 스테레오 WAV 로 저장합니다."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    pcm_probe_wav = out_wav.with_name(f".probe_{out_wav.stem}.{os.getpid()}.wav")
    if is_valid_wav_file(src_audio_path):
        with wave.open(str(src_audio_path), "rb") as wf:
            is_pcm16_48k = (
                wf.getframerate() == OUTPUT_SAMPLE_RATE
                and wf.getsampwidth() == 2
                and wf.getnchannels() == 1
            )
        if is_pcm16_48k:
            source_for_analysis = src_audio_path
        else:
            cmd = [
                _require_ffmpeg(), "-nostdin", "-y", "-i", str(src_audio_path),
                "-vn", "-acodec", "pcm_s16le", "-ar", str(OUTPUT_SAMPLE_RATE), "-ac", "1",
                str(pcm_probe_wav),
            ]
            code, _, err = _run_ffmpeg_cmd(cmd, timeout_sec=120.0)
            if code != 0 or not is_valid_wav_file(pcm_probe_wav):
                pcm_probe_wav.unlink(missing_ok=True)
                raise RuntimeError(f"세그먼트 #{segment.segment_id} 오디오 변환 실패: {err[-200:].strip()}")
            source_for_analysis = pcm_probe_wav
    else:
        cmd = [
            _require_ffmpeg(), "-nostdin", "-y", "-i", str(src_audio_path),
            "-vn", "-acodec", "pcm_s16le", "-ar", str(OUTPUT_SAMPLE_RATE), "-ac", "1",
            str(pcm_probe_wav),
        ]
        code, _, err = _run_ffmpeg_cmd(cmd, timeout_sec=120.0)
        if code != 0 or not is_valid_wav_file(pcm_probe_wav):
            pcm_probe_wav.unlink(missing_ok=True)
            raise RuntimeError(f"세그먼트 #{segment.segment_id} 오디오 디코딩 실패: {err[-200:].strip()}")
        source_for_analysis = pcm_probe_wav

    try:
        _, _, _, raw_dur = analyze_wav_speech_metrics(source_for_analysis)
        if raw_dur <= 0.0:
            raise ValueError(f"세그먼트 #{segment.segment_id} 클립 길이가 0초입니다.")
        gain_db = (
            compute_speech_gain_db(source_for_analysis, target_rms_db=options.target_rms_db)
            if options.normalize_loudness
            else 0.0
        )
        applied_speed, align_dur = compute_segment_alignment_plan(
            raw_dur,
            slot_duration_sec=max(0.05, segment.end_sec - segment.start_sec),
            next_start_sec=next_start_sec,
            seg_end_sec=segment.end_sec,
            options=options,
            align_to_slot=segment.align_to_slot,
            max_headroom_sec=segment.max_headroom_sec,
            video_end_sec=video_end_sec,
        )

        filters: list[str] = []
        speed_deadband = 0.001 if segment.max_headroom_sec == 0.0 else 0.015
        if abs(applied_speed - 1.0) >= speed_deadband:
            filters.append(build_atempo_filter(applied_speed))
        need_limiter = False
        if abs(gain_db) >= 0.5:
            filters.append(f"volume={gain_db:.2f}dB")
            need_limiter = True
        if abs(segment.volume - 1.0) >= 0.01:
            filters.append(f"volume={segment.volume:.3f}")
            if segment.volume > 1.0:
                need_limiter = True
        if need_limiter:
            filters.append("alimiter=limit=0.95:level=disabled")
        # 클릭 노이즈 방지용 짧은 페이드 인·아웃(15ms, 패딩 전 발화 끝에 적용)
        est_dur = raw_dur / max(0.5, applied_speed)
        fade_edge = min(0.015, max(0.003, est_dur * 0.25))
        filters.append(f"afade=t=in:st=0:d={fade_edge:.4f}")
        filters.append(f"areverse,afade=t=in:st=0:d={fade_edge:.4f},areverse")
        filters.append(f"apad=whole_dur={align_dur:.3f}")
        filters.append(f"aresample={OUTPUT_SAMPLE_RATE}")

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        tmp_wav = out_wav.with_name(f".{out_wav.name}.tmp.{uuid.uuid4().hex[:6]}.wav")
        try:
            cmd = [
                _require_ffmpeg(), "-nostdin", "-y", "-i", str(source_for_analysis),
                "-af", ",".join(filters),
                "-acodec", "pcm_s16le", "-ar", str(OUTPUT_SAMPLE_RATE), "-ac", "2",
                str(tmp_wav),
            ]
            code, _, err = _run_ffmpeg_cmd(cmd, timeout_sec=120.0)
            if code != 0 or not is_valid_wav_file(tmp_wav):
                raise RuntimeError(f"세그먼트 #{segment.segment_id} FFmpeg 정렬 실패: {err[-300:].strip()}")
            _replace_file(tmp_wav, out_wav)
        except BaseException:
            tmp_wav.unlink(missing_ok=True)
            raise
        _, _, _, aligned_dur = analyze_wav_speech_metrics(out_wav)
        return AlignedClip(
            segment_id=segment.segment_id,
            start_sec=segment.start_sec,
            end_sec=segment.end_sec,
            aligned_wav_path=out_wav,
            raw_duration_sec=round(raw_dur, 3),
            aligned_duration_sec=round(aligned_dur, 3),
            applied_speed=round(applied_speed if abs(applied_speed - 1.0) >= speed_deadband else 1.0, 3),
            applied_gain_db=round(gain_db if abs(gain_db) >= 0.5 else 0.0, 2),
            volume=segment.volume,
        )
    finally:
        pcm_probe_wav.unlink(missing_ok=True)


def prepare_bgm_bed(
    work_dir: Path,
    *,
    max_eff_end_sec: float,
    options: RemixOptions,
    video_info: dict[str, Any] | None = None,
    bgm_path: Path | None = None,
) -> tuple[Path, float, str]:
    """배경음 트랙을 목표 타임라인 길이의 48kHz 스테레오 PCM16 WAV 로 준비합니다."""
    bgm_info = probe_media_info(bgm_path) if bgm_path is not None and bgm_path.is_file() else None
    if bgm_info is not None and not bgm_info["has_audio"]:
        bgm_info = None

    if options.total_duration_sec is not None:
        bed_duration_sec = float(options.total_duration_sec)
    elif video_info is not None and video_info["duration_sec"] > 0.0:
        bed_duration_sec = float(video_info["duration_sec"])
    elif bgm_info is not None and bgm_info["duration_sec"] > 0.0:
        bed_duration_sec = max(float(bgm_info["duration_sec"]), max_eff_end_sec)
    else:
        bed_duration_sec = max(0.2, max_eff_end_sec)
    bed_duration_sec = max(0.2, bed_duration_sec)

    work_dir.mkdir(parents=True, exist_ok=True)
    bed_wav = work_dir / "bgm_bed.wav"
    tmp_bed = work_dir / f".bgm_bed.{os.getpid()}.tmp.wav"
    if bgm_info is not None and bgm_path is not None:
        bgm_source = "separated"
        cmd = [
            _require_ffmpeg(), "-nostdin", "-y", "-i", str(bgm_path),
            "-vn",
            "-af", f"aresample={OUTPUT_SAMPLE_RATE},apad=whole_dur={bed_duration_sec:.3f},atrim=0:{bed_duration_sec:.3f}",
            "-acodec", "pcm_s16le", "-ar", str(OUTPUT_SAMPLE_RATE), "-ac", "2",
            str(tmp_bed),
        ]
    else:
        bgm_source = "silence"
        cmd = [
            _require_ffmpeg(), "-nostdin", "-y",
            "-f", "lavfi", "-t", f"{bed_duration_sec:.3f}",
            "-i", f"anullsrc=r={OUTPUT_SAMPLE_RATE}:cl=stereo",
            "-acodec", "pcm_s16le", "-ar", str(OUTPUT_SAMPLE_RATE), "-ac", "2",
            str(tmp_bed),
        ]

    try:
        code, _, err = _run_ffmpeg_cmd(cmd, timeout_sec=180.0)
        if code != 0 or not is_valid_wav_file(tmp_bed):
            raise RuntimeError(f"배경음 베드 생성 실패: {err[-300:].strip()}")
        _replace_file(tmp_bed, bed_wav)
    except BaseException:
        tmp_bed.unlink(missing_ok=True)
        raise
    return bed_wav, round(bed_duration_sec, 3), bgm_source


def mix_timeline_audio(
    work_dir: Path,
    *,
    ordered_segments: list[TimelineSegment],
    aligned_clips: dict[int, AlignedClip],
    timeline: dict[int, tuple[int, int, int]],
    bed_wav: Path,
    bed_duration_sec: float,
    bgm_source: str,
    options: RemixOptions,
    final_mix_wav: Path,
    dub_vocals_wav: Path,
    out_actual_durations: dict[int, tuple[float, bool]] | None = None,
) -> tuple[Path, Path]:
    """정렬된 세그먼트들을 40개 배치로 타임라인에 배치하고 BGM(+ 사이드체인 더킹)과 믹싱합니다.

    반환: (final_mix_wav, dub_vocals_wav). dub_vocals_wav 는 립싱크용 순수 더빙 보컬 스템입니다.
    """
    valid_segs = [s for s in ordered_segments if s.segment_id in aligned_clips]
    if not valid_segs:
        raise ValueError("믹싱할 유효한 정렬 클립이 없습니다.")
    work_dir.mkdir(parents=True, exist_ok=True)

    next_eff_start_by_id: dict[int, float | None] = {}
    for idx, seg in enumerate(ordered_segments):
        if idx + 1 < len(ordered_segments):
            next_ms, _, _ = timeline[ordered_segments[idx + 1].segment_id]
            next_eff_start_by_id[seg.segment_id] = next_ms / 1000.0
        else:
            next_eff_start_by_id[seg.segment_id] = None

    speech_bed = work_dir / f".speech_silence_bed.{os.getpid()}.wav"
    speech_stem_final = work_dir / f".speech_stem.{os.getpid()}.wav"
    tmp_vocals = dub_vocals_wav.with_name(f".{dub_vocals_wav.name}.{os.getpid()}.tmp.wav")
    tmp_mix = final_mix_wav.with_name(f".{final_mix_wav.name}.{os.getpid()}.tmp.wav")
    temp_files: list[Path] = [speech_bed, speech_stem_final, tmp_vocals, tmp_mix]
    batch_size = 40

    try:
        code, _, err = _run_ffmpeg_cmd(
            [
                _require_ffmpeg(), "-nostdin", "-y",
                "-f", "lavfi", "-t", f"{bed_duration_sec:.3f}",
                "-i", f"anullsrc=r={OUTPUT_SAMPLE_RATE}:cl=stereo",
                "-acodec", "pcm_f32le", "-ar", str(OUTPUT_SAMPLE_RATE), "-ac", "2",
                "-rf64", "auto",
                str(speech_bed),
            ],
            timeout_sec=120.0,
        )
        if code != 0 or not speech_bed.is_file():
            raise RuntimeError(f"보컬 타임라인 베드 생성 실패: {err[-300:].strip()}")

        current_stem = speech_bed

        for b_idx in range(0, len(valid_segs), batch_size):
            batch = valid_segs[b_idx : b_idx + batch_size]
            is_last = b_idx + batch_size >= len(valid_segs)
            out_stem = speech_stem_final if is_last else work_dir / f".speech_batch_{b_idx}.{os.getpid()}.wav"
            if not is_last:
                temp_files.append(out_stem)

            cmd = [_require_ffmpeg(), "-nostdin", "-y", "-i", str(current_stem)]
            filter_parts = ["[0:a]anull[stem]"]
            mix_inputs = ["[stem]"]
            input_idx = 0

            for seg in batch:
                clip = aligned_clips[seg.segment_id]
                delay_ms, eff_end_ms, _ = timeline[seg.segment_id]
                eff_start_sec = delay_ms / 1000.0
                seg_slot = max(0.05, (eff_end_ms - delay_ms) / 1000.0)
                next_start = next_eff_start_by_id.get(seg.segment_id)

                bed_left = max(0.0, bed_duration_sec - eff_start_sec)
                avail_slot = (
                    min(bed_left, max(0.0, next_start - eff_start_sec))
                    if next_start is not None
                    else bed_left
                )
                # dubsel(max_headroom_sec==0.0)은 align 단계에서 최대 1.35x 로 슬롯에 맞추되,
                # 그래도 살짝 남는 꼬리는 다음 대사와 겹치지 않는 범위(avail_slot) 내에서 음절 중간 절단을 피합니다.

                if avail_slot <= 0.02:
                    print(f"[Stage 5 경고] Seg #{seg.segment_id} 유효 슬롯이 너무 짧아 건너뜁니다({avail_slot:.3f}s)", flush=True)
                    if out_actual_durations is not None:
                        out_actual_durations[seg.segment_id] = (0.0, True)
                    continue

                trimmed = clip.aligned_duration_sec > avail_slot + 0.005
                eff_dur = min(clip.aligned_duration_sec, avail_slot)
                if out_actual_durations is not None:
                    out_actual_durations[seg.segment_id] = (round(eff_dur, 3), trimmed)

                seg_filters: list[str] = []
                if trimmed:
                    seg_filters.append(f"atrim=0:{avail_slot:.3f}")
                fade_d = min(0.03, eff_dur / 2.0)
                if fade_d >= 0.003:
                    fade_start = max(0.0, eff_dur - fade_d)
                    seg_filters.append(f"afade=t=out:st={fade_start:.3f}:d={fade_d:.3f}")
                if delay_ms > 0:
                    seg_filters.append(f"adelay={delay_ms}:all=1")
                if not seg_filters:
                    seg_filters.append("anull")

                input_idx += 1
                cmd.extend(["-i", str(clip.aligned_wav_path)])
                filter_parts.append(f"[{input_idx}:a]{','.join(seg_filters)}[seg{input_idx}]")
                mix_inputs.append(f"[seg{input_idx}]")

            if len(mix_inputs) == 1:
                filter_parts.append("[stem]anull[aout]")
            else:
                filter_parts.append(
                    f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=0:normalize=0[aout]"
                )

            script_path = work_dir / f".speech_mix_{b_idx}.{os.getpid()}.filter"
            temp_files.append(script_path)
            code, _, err = _run_ffmpeg_filter_complex(
                cmd,
                ";\n".join(filter_parts),
                script_path,
                [
                    "-map", "[aout]",
                    "-acodec", "pcm_f32le", "-ar", str(OUTPUT_SAMPLE_RATE), "-ac", "2",
                    "-rf64", "auto",
                    str(out_stem),
                ],
                timeout_sec=300.0,
            )
            if code != 0 or not out_stem.is_file():
                raise RuntimeError(f"FFmpeg 보컬 타임라인 배치 믹싱 실패: {err[-300:].strip()}")
            # 이전 배치 중간 스템은 즉시 삭제해 긴 영상에서도 디스크 사용량을 일정하게 유지합니다
            prev_stem = current_stem
            current_stem = out_stem
            if prev_stem != speech_bed and prev_stem != out_stem:
                prev_stem.unlink(missing_ok=True)

        # 립싱크용 순수 더빙 보컬 스템 저장(48kHz 스테레오 PCM16, 타임라인 100% 일치)
        code, _, err = _run_ffmpeg_cmd(
            [
                _require_ffmpeg(), "-nostdin", "-y", "-i", str(current_stem),
                "-af", f"volume={options.vocal_volume:.3f},alimiter=limit=0.95:level=disabled",
                "-acodec", "pcm_s16le", "-ar", str(OUTPUT_SAMPLE_RATE), "-ac", "2",
                str(tmp_vocals),
            ],
            timeout_sec=180.0,
        )
        if code != 0 or not is_valid_wav_file(tmp_vocals):
            raise RuntimeError(f"더빙 보컬 스템 저장 실패: {err[-300:].strip()}")
        _replace_file(tmp_vocals, dub_vocals_wav)

        # 최종 BGM + 더빙 보컬 믹싱 (선택적 사이드체인 컴프레서 더킹 + 리미터)
        use_ducking = options.duck_bgm and bgm_source != "silence" and options.bgm_volume > 0.0
        if use_ducking:
            mix_graph = (
                f"[0:a]volume={options.bgm_volume:.3f}[bed];"
                f"[1:a]volume={options.vocal_volume:.3f},asplit=2[vox_mix][vox_sc];"
                f"[bed][vox_sc]sidechaincompress=threshold=0.02:ratio=4:attack=25:release=250:makeup=1[ducked];"
                f"[ducked][vox_mix]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                f"alimiter=limit=0.95:level=disabled[aout]"
            )
        else:
            mix_graph = (
                f"[0:a]volume={options.bgm_volume:.3f}[bed];"
                f"[1:a]volume={options.vocal_volume:.3f}[vox];"
                f"[bed][vox]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                f"alimiter=limit=0.95:level=disabled[aout]"
            )

        final_script = work_dir / f".final_bgm_mix.{os.getpid()}.filter"
        temp_files.append(final_script)
        code, _, err = _run_ffmpeg_filter_complex(
            [_require_ffmpeg(), "-nostdin", "-y", "-i", str(bed_wav), "-i", str(current_stem)],
            mix_graph,
            final_script,
            [
                "-map", "[aout]",
                "-acodec", "pcm_s16le", "-ar", str(OUTPUT_SAMPLE_RATE), "-ac", "2",
                str(tmp_mix),
            ],
            timeout_sec=300.0,
        )
        if code != 0 or not is_valid_wav_file(tmp_mix):
            raise RuntimeError(f"FFmpeg 최종 BGM 믹싱 실패: {err[-300:].strip()}")
        _replace_file(tmp_mix, final_mix_wav)
        return final_mix_wav, dub_vocals_wav
    finally:
        for tmp in temp_files:
            tmp.unlink(missing_ok=True)


def mux_video_with_audio(
    *,
    video_path: Path,
    audio_wav: Path,
    out_mp4: Path,
    options: RemixOptions,
    video_info: dict[str, Any] | None = None,
) -> tuple[Path, bool]:
    """더빙 마스터 오디오와 무음 영상을 리먹싱합니다(H.264 yuv420p 는 무손실 copy 우선, 실패 시 libx264 자동 폴백)."""
    info = video_info or probe_media_info(video_path)
    if not info["has_video"]:
        raise ValueError(f"비디오 스트림이 없는 파일입니다: {video_path}")

    pref = (options.video_codec or "auto").strip().lower()
    if pref == "copy":
        can_copy = True
    elif pref == "h264":
        can_copy = False
    else:
        can_copy = (
            video_path.suffix.lower() == ".mp4"
            and info["video_codec"] == "h264"
            and info["pix_fmt"] == "yuv420p"
        )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_name(f".{out_mp4.name}.tmp.{uuid.uuid4().hex[:6]}.mp4")
    h264_args = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
    copy_args = ["-c:v", "copy"]

    def _build_cmd(v_args: list[str]) -> list[str]:
        return [
            _require_ffmpeg(), "-nostdin", "-y",
            "-i", str(video_path),
            "-i", str(audio_wav),
            "-map", "0:v:0",
            "-map", "1:a:0",
            *v_args,
            "-c:a", "aac", "-b:a", "192k", "-ar", str(OUTPUT_SAMPLE_RATE), "-ac", "2",
            "-movflags", "+faststart",
            "-shortest",
            str(tmp_mp4),
        ]

    used_copy = can_copy
    h264_timeout = max(600.0, float(info.get("duration_sec") or 0.0) * 2.0)
    try:
        code, _, err = _run_ffmpeg_cmd(
            _build_cmd(copy_args if can_copy else h264_args),
            timeout_sec=600.0 if can_copy else h264_timeout,
        )
        if code != 0 and can_copy:
            used_copy = False
            code, _, err = _run_ffmpeg_cmd(_build_cmd(h264_args), timeout_sec=h264_timeout)

        if code != 0 or not tmp_mp4.is_file() or tmp_mp4.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg 최종 MP4 리먹싱 실패: {err[-300:].strip()}")
        _replace_file(tmp_mp4, out_mp4)
    except BaseException:
        tmp_mp4.unlink(missing_ok=True)
        raise
    return out_mp4, used_copy


def stage5_postprocess_and_mux(
    segments_manifest: list[dict[str, Any]],
    bgm_wav: Path,
    silent_video: Path,
    work_dir: Path,
    rubberband_path: str | None = None,  # noqa: ARG001  (하위 호환 인자 유지)
    options: RemixOptions | None = None,
) -> tuple[Path, Path, Path]:
    """Stage 5 엔트리포인트: 세그먼트 정렬·정규화 → 48kHz 타임라인·BGM 사이드체인 믹싱 → MP4 리먹싱."""
    if not segments_manifest:
        raise ValueError("믹싱할 대사 세그먼트가 없습니다.")

    opts = options or RemixOptions.from_env()
    s5_dir = work_dir / "s5_post_mix"
    out_dir = work_dir / "output"
    s5_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs: list[TimelineSegment] = []
    by_id: dict[int, dict[str, Any]] = {}
    for seg in segments_manifest:
        sid = int(seg["segment_id"])
        if sid in by_id:
            raise ValueError(f"중복된 segment_id 가 있습니다: {sid}")
        start_sec = max(0.0, float(seg["start_sec"]))
        end_sec = float(seg.get("end_sec") or (start_sec + float(seg.get("orig_duration_sec") or 0.2)))
        if end_sec <= start_sec:
            end_sec = start_sec + 0.2
        raw_path = Path(seg["raw_tts_path"])
        if not raw_path.is_file():
            raise FileNotFoundError(f"세그먼트 #{sid} TTS 파일이 없습니다: {raw_path}")
        dubsel_meta = seg.get("dubsel")
        # dubsel 이 원본 쉼(pause_after_ms)을 보존하려고 나눈 덩어리는 헤드룸 차용을 막아 쉼을 침범하지 않게 합니다
        max_headroom = (
            0.0
            if isinstance(dubsel_meta, dict)
            and dubsel_meta.get("chunk") is not None
            and (dubsel_meta.get("pause_after_ms") or 0) > 0
            else None
        )
        raw_vol = seg.get("volume")
        seg_vol = 1.0 if raw_vol is None else float(raw_vol)
        specs.append(
            TimelineSegment(
                segment_id=sid,
                start_sec=start_sec,
                end_sec=end_sec,
                raw_tts_path=raw_path,
                volume=seg_vol,
                align_to_slot=bool(seg.get("align_to_slot", True)),
                max_headroom_sec=max_headroom,
            )
        )
        by_id[sid] = seg

    ordered = [seg for _, seg in sorted(enumerate(specs), key=lambda pair: (pair[1].start_sec, pair[0]))]
    timeline = compute_effective_timeline(ordered)

    print(
        f"[Stage 5] 48kHz 리믹싱 시작 | 문장 {len(ordered)}개 | "
        f"BGM={opts.bgm_volume}x(더킹={'켬' if opts.duck_bgm else '끔'}), "
        f"보컬={opts.vocal_volume}x, 최대배속={opts.max_speed_clamp}x",
        flush=True,
    )

    video_info = probe_media_info(silent_video)
    video_end_sec = (
        opts.total_duration_sec
        if (opts.total_duration_sec is not None and opts.total_duration_sec > 0.0)
        else (video_info["duration_sec"] if video_info["duration_sec"] > 0.0 else None)
    )
    aligned_clips: dict[int, AlignedClip] = {}
    for idx, seg in enumerate(ordered):
        eff_start_ms, eff_end_ms, _ = timeline[seg.segment_id]
        next_start = (timeline[ordered[idx + 1].segment_id][0] / 1000.0) if idx + 1 < len(ordered) else None
        eff_seg = TimelineSegment(
            segment_id=seg.segment_id,
            start_sec=eff_start_ms / 1000.0,
            end_sec=eff_end_ms / 1000.0,
            raw_tts_path=seg.raw_tts_path,
            volume=seg.volume,
            align_to_slot=seg.align_to_slot,
            max_headroom_sec=seg.max_headroom_sec,
        )
        synced_wav = s5_dir / f"seg_{seg.segment_id:04d}_synced.wav"
        clip = align_segment_audio_file(
            seg.raw_tts_path,
            out_wav=synced_wav,
            segment=eff_seg,
            next_start_sec=next_start,
            options=opts,
            video_end_sec=video_end_sec,
        )
        aligned_clips[seg.segment_id] = clip
        delay_ms, _, clamped_ms = timeline[seg.segment_id]
        row = by_id[seg.segment_id]
        row["effective_start_sec"] = round(delay_ms / 1000.0, 3)
        row["clamped_ms"] = clamped_ms
        row["time_stretch_rate"] = clip.applied_speed
        row["applied_speed"] = clip.applied_speed
        row["applied_gain_db"] = clip.applied_gain_db
        row["synced_tts_duration_sec"] = clip.aligned_duration_sec

    max_eff_end_sec = 0.0
    for seg in ordered:
        delay_ms, _, _ = timeline[seg.segment_id]
        clip = aligned_clips[seg.segment_id]
        end_pos = (delay_ms / 1000.0) + clip.aligned_duration_sec
        slot_end = (delay_ms / 1000.0) + (seg.end_sec - seg.start_sec)
        max_eff_end_sec = max(max_eff_end_sec, end_pos, slot_end)

    bed_wav, bed_duration_sec, bgm_source = prepare_bgm_bed(
        s5_dir,
        max_eff_end_sec=max_eff_end_sec,
        options=opts,
        video_info=video_info,
        bgm_path=bgm_wav,
    )

    final_mix_wav = s5_dir / "final_mixed_master.wav"
    dub_vocals_wav = s5_dir / "dub_vocals.wav"
    actual_durations: dict[int, tuple[float, bool]] = {}
    mix_timeline_audio(
        s5_dir,
        ordered_segments=ordered,
        aligned_clips=aligned_clips,
        timeline=timeline,
        bed_wav=bed_wav,
        bed_duration_sec=bed_duration_sec,
        bgm_source=bgm_source,
        options=opts,
        final_mix_wav=final_mix_wav,
        dub_vocals_wav=dub_vocals_wav,
        out_actual_durations=actual_durations,
    )
    for sid, (actual_dur, trimmed) in actual_durations.items():
        if sid in by_id:
            by_id[sid]["synced_tts_duration_sec"] = actual_dur
            by_id[sid]["trimmed_to_slot"] = trimmed

    final_dubbed_mp4 = out_dir / "output_dubbed_ko.mp4"
    _, stream_copied = mux_video_with_audio(
        video_path=silent_video,
        audio_wav=final_mix_wav,
        out_mp4=final_dubbed_mp4,
        options=opts,
        video_info=video_info,
    )

    clamped_count = sum(1 for _, (_, _, clamped) in timeline.items() if clamped > 0)
    manifest_json = work_dir / "dubbing_manifest.json"
    tmp_manifest = manifest_json.with_name(f".{manifest_json.name}.{os.getpid()}.tmp")
    try:
        tmp_manifest.write_text(
            json.dumps(
                {
                    "job_id": work_dir.parent.name,
                    "sample_rate": OUTPUT_SAMPLE_RATE,
                    "bgm_source": bgm_source,
                    "duck_bgm": opts.duck_bgm,
                    "clamped_segments": clamped_count,
                    "video_stream_copied": stream_copied,
                    "segments": segments_manifest,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        _replace_file(tmp_manifest, manifest_json)
    except BaseException:
        tmp_manifest.unlink(missing_ok=True)
        raise

    print("=" * 95)
    print(
        f"[Stage 5 완료] 48kHz 마스터 오디오({bed_duration_sec:.2f}s) & MP4 리먹싱 성공 "
        f"(stream_copy={'O' if stream_copied else 'X'}, 겹침 보정 {clamped_count}건)"
    )
    print("-" * 95)
    for seg in segments_manifest:
        print(
            f"  Seg #{seg['segment_id']} | 원구간 {seg.get('orig_duration_sec', 0):.2f}s "
            f"-> 정렬 {seg['synced_tts_duration_sec']:.2f}s "
            f"(배속 {seg['applied_speed']}x, 게인 {seg['applied_gain_db']:+.1f}dB, "
            f"배치 {seg['effective_start_sec']:.2f}s)"
        )
    print("-" * 95)
    print(f"  매니페스트 : {manifest_json}")
    print(f"  마스터 오디오: {final_mix_wav}")
    print(f"  더빙 보컬 스템: {dub_vocals_wav}")
    print(f"  최종 더빙 영상: {final_dubbed_mp4}")
    print("=" * 95)
    return final_mix_wav, final_dubbed_mp4, manifest_json
