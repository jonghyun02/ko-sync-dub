"""JSON 파일 스키마.

검사 항목
- schema 문자열: 이름 + 끝 버전 숫자 정확히 일치(숫자가 다르면 SchemaVersionError).
- 시간 필드: 정수 ms. 실수(420.5, 420.0)와 음수는 거부(strict int, ge=0).
- 키: 전부 소문자 snake_case (원본 dict 를 재귀 검사).
구조만 검사합니다. 의미 규칙(합계·연속성·상태 조합)은 io/invariants.py.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..common import errors
from ..common.errors import SchemaError, SchemaVersionError

# ---- 공통 타입 ----
Ms = Annotated[int, Field(strict=True, ge=0)]               # 정수 ms (실수·음수 거부)
PosInt = Annotated[int, Field(strict=True, ge=1)]
Count = Annotated[int, Field(strict=True, ge=0)]
SegId = Annotated[str, Field(pattern=r"^s\d{4,}$")]
StrictInt = Annotated[int, Field(strict=True)]

KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
SCHEMA_RE = re.compile(r"^(pstts\.[a-z0-9_]+)\.v(\d+)$")


class _Base(BaseModel):
    # 선택 필드 추가는 버전을 올리지 않으므로 모르는 키는 허용합니다.
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class _Header(_Base):
    """schema 필드를 가진 파일 모델."""

    EXPECTED: ClassVar[str] = ""
    schema_: str = Field(alias="schema")

    @field_validator("schema_")
    @classmethod
    def _check_schema(cls, v: str) -> str:
        if v != cls.EXPECTED:
            raise ValueError(f"schema 문자열 불일치: 기대 {cls.EXPECTED}, 실제 {v}")
        return v


class _ClipHeader(_Header):
    clip_id: str = Field(min_length=1)


# ---------------- 01_asr.json ----------------
class AsrWordM(_Base):
    w: str
    start_ms: Optional[Ms] = None
    end_ms: Optional[Ms] = None

    @model_validator(mode="after")
    def _order(self):
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError("단어 end_ms 가 start_ms 보다 작음")
        return self


class AsrSegmentM(_Base):
    seg_id: SegId
    speaker_id: str
    start_ms: Ms
    end_ms: Ms
    text: str
    words: list[AsrWordM] = Field(default_factory=list)

    @model_validator(mode="after")
    def _order(self):
        if self.end_ms < self.start_ms:
            raise ValueError("end_ms 가 start_ms 보다 작음")
        return self


class AsrFile(_ClipHeader):
    EXPECTED: ClassVar[str] = "pstts.asr.v1"
    sample_rate: PosInt
    vocals_path: str
    segments: list[AsrSegmentM]


# ---------------- 02_video_meta.json ----------------
class VideoFrameM(_Base):
    t_ms: Ms
    face_found: bool
    is_speaker: bool
    face_h_ratio: float
    yaw_deg: float
    mar: float


class VideoSegmentM(_Base):
    seg_id: SegId
    speaker_id: str
    w_lip: Optional[float] = None
    frames: list[VideoFrameM] = Field(default_factory=list)


class VideoMetaFile(_ClipHeader):
    EXPECTED: ClassVar[str] = "pstts.video_meta.v1"
    fps: float = Field(gt=0)
    segments: list[VideoSegmentM]


# ---------------- 03_analysis.json ----------------
# 구간 길이 부호화 [kind, o, r, n_frames]. V 가 아니면 o, r 은 null.
FrameCode = tuple[Literal["V", "B", "N", "S"], Optional[StrictInt], Optional[float], PosInt]


class AnalysisChunkM(_Base):
    idx: Count
    start_ms: Ms
    end_ms: Ms
    target_ms: Ms
    speech_ms: Ms
    pause_after_ms: Ms
    en_syll: Count
    en_phon: Count
    words: list[str]
    frames: list[FrameCode]

    @model_validator(mode="after")
    def _frames(self):
        for i, (kind, o, r, _n) in enumerate(self.frames):
            if kind == "V" and (o is None or r is None):
                raise ValueError(f"frames[{i}]: kind V 는 o, r 이 필요함")
            if kind != "V" and (o is not None or r is not None):
                raise ValueError(f"frames[{i}]: kind {kind} 는 o, r 이 null 이어야 함")
        return self


class AnalysisSegmentM(_Base):
    seg_id: SegId
    speaker_id: str
    start_ms: Ms
    end_ms: Ms
    text_en: str
    eff_start_ms: Ms
    eff_end_ms: Ms
    lead_ms: Ms
    trail_ms: Ms
    align_method: Literal["mfa", "word_uniform"]
    en_syll: Count
    en_phon: Count
    k_total_ms: Ms
    n_pauses: Count
    chunks: list[AnalysisChunkM]
    warnings: list[str] = Field(default_factory=list)


class AnalysisFile(_ClipHeader):
    EXPECTED: ClassVar[str] = "pstts.analysis.v1"
    config_hash: str
    unit_counter_version: str
    segments: list[AnalysisSegmentM]


# ---------------- 04_translation.json ----------------
Style = Optional[Literal["HASIPSHO", "HAEYO", "HAE", "HAERA"]]


class TranslationItemM(_Base):
    seg_id: SegId
    text_ko: str
    style: Style = None
    listener: Optional[str] = None
    ctx_prev: list[str] = Field(default_factory=list)
    ctx_next: list[str] = Field(default_factory=list)


class TranslationFile(_ClipHeader):
    EXPECTED: ClassVar[str] = "pstts.translation.v1"
    items: list[TranslationItemM]


# ---------------- p0_pairs.jsonl / p0_calibration.json ----------------
class P0PairsHeader(_Header):
    EXPECTED: ClassVar[str] = "pstts.p0_pairs.v1"
    length_def: str
    source: str


class P0PairRow(_Base):
    utt_id: str
    lang: str
    text: str
    duration_ms: Ms


class CoefM(_Base):
    a: float = Field(ge=0)
    b: float = Field(ge=0)


class CalibrationFile(_Header):
    EXPECTED: ClassVar[str] = "pstts.calibration.v1"
    clip_id: Optional[str] = None
    unit_counter_version: str
    length_def: str
    source: Literal["fleurs_human", "tts_omnivoice", "provisional", "test"]
    coef: dict[str, CoefM]
    fit_stats: dict[str, dict[str, Any]] = Field(default_factory=dict)


# ---------------- 05_script_final.json ----------------
class ScriptChunkM(_Base):
    idx: Count
    text: str
    start_ms: Ms
    target_ms: Ms
    pause_after_ms: Ms
    rho: float
    rho_tts: float


class AlternateM(_Base):
    cand_id: Count
    text_ko: str
    filled: bool
    lowest_level_passed: Optional[Annotated[int, Field(strict=True, ge=0, le=3)]] = None
    chunks: list[ScriptChunkM] = Field(default_factory=list)


class ScoresM(_Base):
    q: Optional[float] = None
    d: Optional[float] = None
    t: Optional[float] = None
    s: Optional[float] = None
    style_ok: Optional[bool] = None
    labse: Optional[float] = None


class LipM(_Base):
    w_lip: list[float]
    dtw_band_ratio: float


class VerifyM(_Base):
    rho_bounds: list[float] = Field(min_length=2, max_length=2)
    max_cer: float
    max_resynth: Count
    max_reparaphrase: Count


class TtsParamsM(_Base):
    postprocess_output: bool
    pad_duration: float
    fade_duration: float


class ScriptSegmentM(_Base):
    seg_id: SegId
    speaker_id: str
    status: Literal["ok", "relaxed", "forced"]
    fallback_level: Annotated[int, Field(strict=True, ge=0, le=3)]
    reparaphrased: bool
    needs_human_review: bool
    text_ko: str
    chunks: list[ScriptChunkM]
    applied_rho_bounds: list[float] = Field(min_length=2, max_length=2)
    applied_delta: float
    alternates: list[AlternateM] = Field(default_factory=list)  # 개수(<= 2)는 invariants 에서 검사
    scores: ScoresM
    lip: LipM
    verify: VerifyM
    tts_params: TtsParamsM
    warnings: list[str] = Field(default_factory=list)


class SkippedM(_Base):
    seg_id: SegId
    reason: str


class ScriptFinalFile(_ClipHeader):
    EXPECTED: ClassVar[str] = "pstts.script_final.v1"
    selector: str
    run_id: str
    config_hash: str
    calibration_source: str
    mock: bool
    created_at: str
    segments: list[ScriptSegmentM]
    skipped: list[SkippedM] = Field(default_factory=list)


# ---------------- 05_debug.json (구조는 C6 가 정함: 헤더만 검사) ----------------
class DebugFile(_ClipHeader):
    EXPECTED: ClassVar[str] = "pstts.debug.v1"


# ---------------- work/c2_candidates.json ----------------
class C2CandidateM(_Base):
    cand_id: Count
    text: str
    origin: Literal["one_best", "llm", "reparaphrase"]


class C2DroppedM(_Base):
    text: str
    reason: str


class C2ItemM(_Base):
    seg_id: SegId
    round: Count
    prompt_version: str
    model: Optional[str] = None
    target_range: list[StrictInt] = Field(min_length=2, max_length=2)
    candidates: list[C2CandidateM]
    dropped: list[C2DroppedM] = Field(default_factory=list)
    cache_key: str
    warnings: list[str] = Field(default_factory=list)


class C2CandidatesFile(_ClipHeader):
    EXPECTED: ClassVar[str] = "pstts.c2_candidates.v1"
    items: list[C2ItemM]


# ---------------- work/c4_qe.json ----------------
class C4ItemM(_Base):
    seg_id: SegId
    cand_id: Count
    src: str
    mt: str
    q: Optional[float] = None


class C4QeFile(_ClipHeader):
    EXPECTED: ClassVar[str] = "pstts.c4_qe.v1"
    model: str
    items: list[C4ItemM]


# ---------------- runs/<run_id>/summary.json ----------------
class RunLogSummary(_Header):
    EXPECTED: ClassVar[str] = "pstts.runlog.v1"
    status: Literal["ok", "partial", "failed"]
    started_at: str
    ended_at: str
    duration_s: float
    stages: list[dict[str, Any]]
    warning_counts: dict[str, int]
    errors: list[dict[str, Any]]
    outputs: list[str]


# schema 이름(버전 제외) -> (현재 버전, 모델)
SCHEMA_MODELS: dict[str, tuple[int, type]] = {
    "pstts.asr": (1, AsrFile),
    "pstts.video_meta": (1, VideoMetaFile),
    "pstts.analysis": (1, AnalysisFile),
    "pstts.translation": (1, TranslationFile),
    "pstts.script_final": (1, ScriptFinalFile),
    "pstts.debug": (1, DebugFile),
    "pstts.p0_pairs": (1, P0PairsHeader),
    "pstts.calibration": (1, CalibrationFile),
    "pstts.c2_candidates": (1, C2CandidatesFile),
    "pstts.c4_qe": (1, C4QeFile),
    "pstts.runlog": (1, RunLogSummary),
}


# ---------------- 검증 함수 ----------------
def split_schema(schema: Any) -> tuple[str, int]:
    """'pstts.asr.v1' -> ('pstts.asr', 1). 형식이 틀리면 SchemaError."""
    if not isinstance(schema, str):
        raise SchemaError(f"schema 필드가 문자열이 아님: {schema!r}", code=errors.E_SCHEMA_INVALID)
    m = SCHEMA_RE.match(schema)
    if not m:
        raise SchemaError(f"schema 문자열 형식 오류: {schema!r} (예: pstts.asr.v1)", code=errors.E_SCHEMA_INVALID)
    return m.group(1), int(m.group(2))


def pick_model(data: Any) -> type:
    """원본 dict 의 schema 문자열로 모델을 고릅니다. 이름이 모르는 값이면 SchemaError,
    이름은 같고 끝 숫자가 다르면 SchemaVersionError."""
    if not isinstance(data, dict):
        raise SchemaError("최상위가 JSON 객체가 아님", code=errors.E_SCHEMA_INVALID)
    name, ver = split_schema(data.get("schema"))
    if name not in SCHEMA_MODELS:
        raise SchemaError(f"알 수 없는 schema: {data.get('schema')}", code=errors.E_SCHEMA_UNKNOWN)
    cur, model = SCHEMA_MODELS[name]
    if ver != cur:
        raise SchemaVersionError(
            f"schema 버전 불일치: 기대 {name}.v{cur}, 실제 {data['schema']}", code=errors.E_SCHEMA_VERSION)
    return model


def find_bad_keys(data: Any, path: str = "") -> list[str]:
    """소문자 snake_case 가 아닌 키의 경로 목록(재귀)."""
    bad: list[str] = []
    if isinstance(data, dict):
        for k, v in data.items():
            here = f"{path}.{k}" if path else str(k)
            if not isinstance(k, str) or not KEY_RE.match(k):
                bad.append(here)
            bad.extend(find_bad_keys(v, here))
    elif isinstance(data, list):
        for i, v in enumerate(data):
            bad.extend(find_bad_keys(v, f"{path}[{i}]" if path else f"[{i}]"))
    return bad


def format_validation_error(exc: ValidationError) -> list[str]:
    """pydantic 오류를 '[분류] 위치: 메시지' 문자열 목록으로 바꿉니다."""
    out = []
    for e in exc.errors():
        loc = ".".join(str(x) for x in e["loc"])
        t = e["type"]
        if t in ("int_type", "int_parsing", "float_type", "float_parsing", "string_type", "bool_type",
                 "bool_parsing", "list_type", "dict_type", "tuple_type", "model_type"):
            tag = "TYPE"
        elif t in ("greater_than_equal", "greater_than", "less_than_equal", "less_than"):
            tag = "RANGE"
        elif t == "missing":
            tag = "MISSING"
        else:
            tag = "SCHEMA"
        out.append(f"[{tag}] {loc}: {e['msg']}")
    return out


def validate_data(data: Any, model: Optional[type] = None) -> tuple[Optional[BaseModel], list[str]]:
    """원본 데이터를 검증합니다. (모델 | None, 위반 목록). 위반이 없으면 목록이 비어 있습니다."""
    problems: list[str] = []
    try:
        m = model or pick_model(data)
    except SchemaVersionError as e:
        return None, [f"[SCHEMA_VERSION] {e}"]
    except SchemaError as e:
        return None, [f"[SCHEMA_INVALID] {e}"]
    for k in find_bad_keys(data):
        problems.append(f"[KEY_CASE] {k}: 키는 소문자 snake_case 여야 함")
    try:
        obj = m.model_validate(data)
    except ValidationError as e:
        return None, problems + format_validation_error(e)
    return (obj if not problems else None), problems


def load_json_file(path) -> Any:
    """JSON 또는 JSONL 파일을 읽습니다. JSONL 은 {'__jsonl__': [행...]} 로 돌려줍니다."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".jsonl":
        rows = []
        for i, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise SchemaError(f"{p.name}:{i}줄 JSON 파싱 실패: {e}", code=errors.E_SCHEMA_INVALID)
        return {"__jsonl__": rows}
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise SchemaError(f"{p.name} JSON 파싱 실패: {e}", code=errors.E_SCHEMA_INVALID)


def validate_jsonl(rows: list) -> tuple[Optional[BaseModel], list[str]]:
    """p0_pairs.jsonl: 첫 줄 헤더 + 이후 행."""
    if not rows:
        return None, ["[SCHEMA_INVALID] 빈 파일: 첫 줄에 헤더가 필요함"]
    header, problems = validate_data(rows[0])
    problems = [f"줄 1 {p}" for p in problems]
    if header is not None and not isinstance(header, P0PairsHeader):
        problems.append("[SCHEMA_INVALID] jsonl 첫 줄은 pstts.p0_pairs 헤더여야 함")
    for i, row in enumerate(rows[1:], 2):
        for k in find_bad_keys(row):
            problems.append(f"줄 {i} [KEY_CASE] {k}: 키는 소문자 snake_case 여야 함")
        try:
            P0PairRow.model_validate(row)
        except ValidationError as e:
            problems += [f"줄 {i} {m}" for m in format_validation_error(e)]
    return (header if not problems else None), problems
