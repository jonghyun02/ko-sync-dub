"""공통 자료형. dataclass 로 만듭니다."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

FrameKind = Literal["V", "B", "N", "S"]


@dataclass(frozen=True)
class FrameToken:
    kind: FrameKind
    o: Optional[int] = None
    r: Optional[float] = None


@dataclass
class EnChunk:
    idx: int
    start_ms: int
    end_ms: int
    target_ms: int
    speech_ms: int
    pause_after_ms: int
    en_syll: int
    en_phon: int
    words: list[str] = field(default_factory=list)
    # 구간 길이 부호화: (FrameToken, n_frames) 쌍의 목록
    frames: list[tuple[FrameToken, int]] = field(default_factory=list)


@dataclass
class SegmentAnalysis:
    seg_id: str
    speaker_id: str
    start_ms: int
    end_ms: int
    text_en: str
    eff_start_ms: int
    eff_end_ms: int
    lead_ms: int
    trail_ms: int
    align_method: str
    en_syll: int
    en_phon: int
    k_total_ms: int
    n_pauses: int
    chunks: list[EnChunk] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class TranslationInput:
    seg_id: str
    one_best: str
    style: Optional[str] = None
    listener: Optional[str] = None
    ctx_prev: list[str] = field(default_factory=list)
    ctx_next: list[str] = field(default_factory=list)


@dataclass
class Calibration:
    coef: dict[str, tuple[float, float]]
    unit_counter_version: str
    length_def: str
    source: str
    fit_stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class Candidate:
    cand_id: int
    text: str
    origin: Literal["one_best", "llm", "reparaphrase"]
    round: int = 0


@dataclass
class Projection:
    boundaries: tuple[int, ...]
    chunk_texts: list[str]
    d_hat_ko_ms: list[float]
    rho: list[float]
    rho_tts: list[float]
    cost: float
    awk_sum: int
    merged_pauses: list[int]
    chunk_target_ms: list[int]
    en_frames_merged: Optional[list] = None  # 병합된 영어 frames


@dataclass
class GateResult:
    name: str
    passed: bool
    value: Any = None
    threshold: Any = None
    reason: str = ""


@dataclass
class CandidateEval:
    candidate: Candidate
    style_detected: Optional[str] = None
    style_ending: Optional[str] = None
    gates: dict[str, GateResult] = field(default_factory=dict)
    projection: Optional[Projection] = None
    q: Optional[float] = None
    labse: Optional[float] = None
    d: Optional[float] = None
    d_chunks: list[Optional[float]] = field(default_factory=list)
    t: Optional[float] = None
    s: Optional[float] = None
    survived: bool = False
    first_fail: Optional[str] = None
    filled: bool = False
    lowest_level_passed: Optional[int] = None


@dataclass
class SegmentContext:
    analysis: SegmentAnalysis
    translation: TranslationInput
    w_lip: list[float]
    tau: float
    calib: Calibration
    target_range: tuple[int, int]
    target_style: Optional[str]
    p_bar: float


@dataclass
class SelectionResult:
    seg_id: str
    selector: str = "P"
    chosen: Optional[CandidateEval] = None
    alternates: list[CandidateEval] = field(default_factory=list)
    status: str = "ok"
    fallback_level: int = 0
    reparaphrased: bool = False
    needs_human_review: bool = False
    applied_rho_bounds: Optional[tuple[float, float]] = None
    applied_delta: Optional[float] = None
    evals: list[CandidateEval] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ---- 입력 파일(01) 내부 자료형: adapters 가 만듭니다 ----
@dataclass
class AsrWord:
    w: str
    start_ms: Optional[int]
    end_ms: Optional[int]


@dataclass
class AsrSegment:
    seg_id: str
    speaker_id: str
    start_ms: int
    end_ms: int
    text: str
    words: list[AsrWord] = field(default_factory=list)


@dataclass
class AsrClip:
    clip_id: str
    sample_rate: int
    vocals_path: str
    segments: list[AsrSegment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class VideoFrame:
    t_ms: int
    face_found: bool
    is_speaker: bool
    face_h_ratio: float
    yaw_deg: float
    mar: float


@dataclass
class VideoMetaSegment:
    seg_id: str
    speaker_id: str
    w_lip: Optional[float]
    frames: list[VideoFrame] = field(default_factory=list)
