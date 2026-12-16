"""입력 파일 어댑터: 01, 02, 03, 04, p0_calibration 읽기 -> 내부 자료형.

- schema 끝 숫자가 다르면 SchemaVersionError 로 실행을 거부합니다.
- 01 의 초 단위 실수 시각은 asr_seconds=True(CLI --asr-seconds)일 때만 ms 정수로 변환하고
  경고 ASR_SECONDS_CONVERTED 를 남깁니다. 아니면 스키마 검사에서 거부됩니다.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable, Optional

from ..common import errors
from ..common.config import Config, get_default_config
from ..common.errors import CalibrationMismatchError, SchemaError
from ..common.rounding import sec_to_ms
from ..common.types import (AsrClip, AsrSegment, AsrWord, Calibration, EnChunk, FrameToken, SegmentAnalysis,
                            TranslationInput, VideoFrame, VideoMetaSegment)
from .schemas import (AnalysisFile, AsrFile, CalibrationFile, TranslationFile, VideoMetaFile, find_bad_keys,
                      pick_model, validate_data)

Warn = Optional[Callable[[str], None]]


def read_json(path) -> Any:
    p = Path(path)
    if not p.exists():
        raise SchemaError(f"파일이 없습니다: {p}", code=errors.E_SCHEMA_INVALID)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SchemaError(f"{p.name} JSON 파싱 실패: {e}", code=errors.E_SCHEMA_INVALID)


def _validated(data: Any, cls: type, name: str):
    """모델 클래스를 고정해 검증. 버전 불일치는 SchemaVersionError, 그 외 위반은 SchemaError."""
    model = pick_model(data)           # 이름·버전 확인 (버전 불일치면 SchemaVersionError)
    if model is not cls:
        raise SchemaError(f"{name}: 기대한 파일 종류가 아님(schema={data.get('schema')})", code=errors.E_SCHEMA_INVALID)
    obj, problems = validate_data(data, cls)
    if problems:
        raise SchemaError(f"{name} 스키마 위반 {len(problems)}건:\n  " + "\n  ".join(problems),
                          code=errors.E_SCHEMA_INVALID, problems=problems)
    return obj


def _convert_asr_seconds(data: dict, warn: Warn) -> dict:
    """01 의 단어·세그먼트 시각(초, 실수)을 정수 ms 로 바꿉니다. 원본은 건드리지 않습니다."""
    d = copy.deepcopy(data)
    n = 0

    def conv(obj: dict, key: str) -> None:
        nonlocal n
        v = obj.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            obj[key] = sec_to_ms(v)
            n += 1

    for seg in d.get("segments", []):
        conv(seg, "start_ms")
        conv(seg, "end_ms")
        for w in seg.get("words", []) or []:
            conv(w, "start_ms")
            conv(w, "end_ms")
    if n and warn:
        warn(f"{errors.ASR_SECONDS_CONVERTED}: 초 단위 시각 {n}개를 ms 정수로 변환(0.5 올림)")
    return d


def load_asr(path, *, asr_seconds: bool = False, warn: Warn = None) -> AsrClip:
    """01_asr.json -> AsrClip. asr_seconds=True 면 모든 시각 값을 초(실수)로 보고 ms 로 변환합니다."""
    data = read_json(path)
    if asr_seconds:
        # 키 이름은 *_ms 지만 값이 초 단위인 파일을 받는 옵션. 변환 전에 스키마 이름·버전은 확인합니다.
        pick_model(data)
        data = _convert_asr_seconds(data, warn)
    f: AsrFile = _validated(data, AsrFile, Path(path).name)
    clip = AsrClip(clip_id=f.clip_id, sample_rate=f.sample_rate, vocals_path=f.vocals_path)
    for s in f.segments:
        clip.segments.append(AsrSegment(
            seg_id=s.seg_id, speaker_id=s.speaker_id, start_ms=s.start_ms, end_ms=s.end_ms, text=s.text,
            words=[AsrWord(w=w.w, start_ms=w.start_ms, end_ms=w.end_ms) for w in s.words]))
    seen = set()
    for s in clip.segments:
        if s.seg_id in seen:
            raise SchemaError(f"01: seg_id 중복 {s.seg_id}", code=errors.E_SCHEMA_INVALID)
        seen.add(s.seg_id)
    return clip


def load_video_meta(path) -> dict[str, VideoMetaSegment]:
    """02_video_meta.json -> {seg_id: VideoMetaSegment}. 파일이 없는 경우의 처리는 ContextBuilder(9단계)."""
    f: VideoMetaFile = _validated(read_json(path), VideoMetaFile, Path(path).name)
    out: dict[str, VideoMetaSegment] = {}
    for s in f.segments:
        out[s.seg_id] = VideoMetaSegment(
            seg_id=s.seg_id, speaker_id=s.speaker_id, w_lip=s.w_lip,
            frames=[VideoFrame(t_ms=fr.t_ms, face_found=fr.face_found, is_speaker=fr.is_speaker,
                               face_h_ratio=fr.face_h_ratio, yaw_deg=fr.yaw_deg, mar=fr.mar) for fr in s.frames])
    return out


def load_translation(path) -> dict[str, TranslationInput]:
    """04_translation.json -> {seg_id: TranslationInput}."""
    f: TranslationFile = _validated(read_json(path), TranslationFile, Path(path).name)
    out: dict[str, TranslationInput] = {}
    for it in f.items:
        if it.seg_id in out:
            raise SchemaError(f"04: seg_id 중복 {it.seg_id}", code=errors.E_SCHEMA_INVALID)
        out[it.seg_id] = TranslationInput(seg_id=it.seg_id, one_best=it.text_ko, style=it.style,
                                          listener=it.listener, ctx_prev=list(it.ctx_prev),
                                          ctx_next=list(it.ctx_next))
    return out


def load_analysis(path) -> tuple[str, dict, list[SegmentAnalysis]]:
    """03_analysis.json -> (clip_id, 헤더 정보 dict, [SegmentAnalysis])."""
    f: AnalysisFile = _validated(read_json(path), AnalysisFile, Path(path).name)
    segs: list[SegmentAnalysis] = []
    for s in f.segments:
        chunks = [EnChunk(
            idx=c.idx, start_ms=c.start_ms, end_ms=c.end_ms, target_ms=c.target_ms, speech_ms=c.speech_ms,
            pause_after_ms=c.pause_after_ms, en_syll=c.en_syll, en_phon=c.en_phon, words=list(c.words),
            frames=[(FrameToken(kind=k, o=o, r=r), n) for k, o, r, n in c.frames]) for c in s.chunks]
        segs.append(SegmentAnalysis(
            seg_id=s.seg_id, speaker_id=s.speaker_id, start_ms=s.start_ms, end_ms=s.end_ms, text_en=s.text_en,
            eff_start_ms=s.eff_start_ms, eff_end_ms=s.eff_end_ms, lead_ms=s.lead_ms, trail_ms=s.trail_ms,
            align_method=s.align_method, en_syll=s.en_syll, en_phon=s.en_phon, k_total_ms=s.k_total_ms,
            n_pauses=s.n_pauses, chunks=chunks, warnings=list(s.warnings)))
    return f.clip_id, {"config_hash": f.config_hash, "unit_counter_version": f.unit_counter_version}, segs


def load_calibration_file(path, cfg: Optional[Config] = None) -> Calibration:
    """p0_calibration.json -> Calibration. unit_counter_version·length_def 가 현재 설정과 다르면 중단.

    (설정과 비교하는 정식 진입점은 7단계 p0_calib.predict.load_calibration 이 이 함수를 감쌉니다.)
    """
    c = cfg or get_default_config()
    f: CalibrationFile = _validated(read_json(path), CalibrationFile, Path(path).name)
    if f.unit_counter_version != c.units.version:
        raise CalibrationMismatchError(
            f"calibration unit_counter_version 불일치: 파일 {f.unit_counter_version} != 설정 {c.units.version}",
            code=errors.E_CALIB_MISMATCH)
    if f.length_def != c.c1.k_prime_def:
        raise CalibrationMismatchError(
            f"calibration length_def 불일치: 파일 {f.length_def} != 설정 c1.k_prime_def {c.c1.k_prime_def}",
            code=errors.E_CALIB_MISMATCH)
    return Calibration(
        coef={lang: (m.a, m.b) for lang, m in f.coef.items()},
        unit_counter_version=f.unit_counter_version, length_def=f.length_def, source=f.source,
        fit_stats=dict(f.fit_stats))
