"""불변식 검사: 03, 05. 위반 목록을 돌려주고, 비어 있으면 통과.

입력은 pydantic 모델(AnalysisFile / ScriptFinalFile) 또는 원본 dict.
위반 문자열 형식: "[INVARIANT:<코드>] <seg_id> ...".
"""
from __future__ import annotations

import math
from typing import Any, Optional, Union

from ..common.config import Config, get_default_config
from ..units.count import count_en
from .schemas import AnalysisFile, ScriptFinalFile


def _as_model(obj: Any, cls):
    if isinstance(obj, cls):
        return obj
    return cls.model_validate(obj)


def check_analysis(obj: Union[AnalysisFile, dict], *, verify_en_counts: bool = True,
                   cfg: Optional[Config] = None) -> list[str]:
    """03 불변식.

    - Σ target_ms + Σ pause_after_ms = eff_end_ms - eff_start_ms
    - 각 덩어리 frames 의 n_frames 합 = target_ms / 10 (frame_ms 는 설정값)
    - k_total_ms = Σ target_ms
    - 세그먼트 en_syll·en_phon = count_en(text_en)   (verify_en_counts=True 일 때)
    - 덧붙임: n_pauses = 덩어리 수 - 1, 마지막 덩어리 pause_after_ms = 0
    """
    c = cfg or get_default_config()
    frame_ms = int(c.frame_ms)
    a = _as_model(obj, AnalysisFile)
    v: list[str] = []
    for seg in a.segments:
        sid = seg.seg_id
        sum_target = sum(ch.target_ms for ch in seg.chunks)
        sum_pause = sum(ch.pause_after_ms for ch in seg.chunks)
        eff = seg.eff_end_ms - seg.eff_start_ms
        if sum_target + sum_pause != eff:
            v.append(f"[INVARIANT:TIME_SUM] {sid} Σtarget({sum_target}) + Σpause({sum_pause}) = "
                     f"{sum_target + sum_pause} != eff 길이({eff})")
        if seg.k_total_ms != sum_target:
            v.append(f"[INVARIANT:K_TOTAL] {sid} k_total_ms({seg.k_total_ms}) != Σtarget({sum_target})")
        if seg.n_pauses != max(len(seg.chunks) - 1, 0):
            v.append(f"[INVARIANT:N_PAUSES] {sid} n_pauses({seg.n_pauses}) != 덩어리 수 - 1({len(seg.chunks) - 1})")
        if seg.chunks and seg.chunks[-1].pause_after_ms != 0:
            v.append(f"[INVARIANT:LAST_PAUSE] {sid} 마지막 덩어리 pause_after_ms 는 0 이어야 함")
        for ch in seg.chunks:
            if ch.target_ms % frame_ms != 0:
                v.append(f"[INVARIANT:FRAMES] {sid} chunk{ch.idx} target_ms({ch.target_ms}) 가 {frame_ms} 의 배수가 아님")
                continue
            n = sum(fr[3] for fr in ch.frames)
            if n != ch.target_ms // frame_ms:
                v.append(f"[INVARIANT:FRAMES] {sid} chunk{ch.idx} frames 합({n}) != target_ms/{frame_ms}"
                         f"({ch.target_ms // frame_ms})")
        if verify_en_counts:
            syll, phon = count_en(seg.text_en)
            if (seg.en_syll, seg.en_phon) != (syll, phon):
                v.append(f"[INVARIANT:EN_COUNT] {sid} en_syll/en_phon ({seg.en_syll},{seg.en_phon}) != "
                         f"count_en(text_en) ({syll},{phon})")
    return v


def check_script_final(obj: Union[ScriptFinalFile, dict], *, cfg: Optional[Config] = None) -> list[str]:
    """05 불변식.

    - text_ko == " ".join(chunks[].text)
    - chunks 의 start_ms 단조 증가; chunks[k].start_ms + target_ms + pause_after_ms = chunks[k+1].start_ms
    - status != forced 이면 모든 rho 가 applied_rho_bounds 안(로그 영역, eps_log 허용)
    - alternates <= 2개
    - status ∈ {ok, relaxed, forced}, fallback_level ∈ 0..3 (스키마),
      fallback_level = 2 이면 status ∈ {ok, relaxed},
      status = forced ⇔ fallback_level = 3 ⇔ needs_human_review = true
    """
    c = cfg or get_default_config()
    eps = float(c.p3.eps_log)
    f = _as_model(obj, ScriptFinalFile)
    v: list[str] = []
    for seg in f.segments:
        sid = seg.seg_id
        joined = " ".join(ch.text for ch in seg.chunks)
        if seg.text_ko != joined:
            v.append(f"[INVARIANT:TEXT_JOIN] {sid} text_ko != chunks[].text 를 공백으로 이은 문자열 "
                     f"({seg.text_ko!r} vs {joined!r})")
        _check_chunks(sid, "chunks", seg.chunks, v)
        for alt in seg.alternates:
            if alt.chunks:
                _check_chunks(sid, f"alternates[cand {alt.cand_id}].chunks", alt.chunks, v)
        if len(seg.alternates) > 2:
            v.append(f"[INVARIANT:ALTERNATES] {sid} alternates {len(seg.alternates)}개 (최대 2개)")
        forced = seg.status == "forced"
        if forced != (seg.fallback_level == 3):
            v.append(f"[INVARIANT:STATUS_LEVEL] {sid} status={seg.status} 와 fallback_level={seg.fallback_level} 불일치 "
                     f"(forced ⇔ level 3)")
        if forced != seg.needs_human_review:
            v.append(f"[INVARIANT:STATUS_REVIEW] {sid} status={seg.status} 와 needs_human_review="
                     f"{seg.needs_human_review} 불일치 (forced ⇔ needs_human_review)")
        if seg.fallback_level == 2 and seg.status not in ("ok", "relaxed"):
            v.append(f"[INVARIANT:LEVEL2_STATUS] {sid} fallback_level 2 는 status ok/relaxed 만 가능(실제 {seg.status})")
        if not forced:
            lo, hi = seg.applied_rho_bounds
            if lo <= 0 or hi <= 0 or lo > hi:
                v.append(f"[INVARIANT:BOUNDS] {sid} applied_rho_bounds {seg.applied_rho_bounds} 가 올바르지 않음")
            else:
                llo, lhi = math.log(lo) - eps, math.log(hi) + eps
                for ch in seg.chunks:
                    if ch.rho <= 0 or not (llo <= math.log(ch.rho) <= lhi):
                        v.append(f"[INVARIANT:RHO_BOUNDS] {sid} chunk{ch.idx} rho={ch.rho} 가 "
                                 f"applied_rho_bounds {seg.applied_rho_bounds} 밖")
    return v


def _check_chunks(sid: str, label: str, chunks: list, v: list[str]) -> None:
    for k, ch in enumerate(chunks):
        if k + 1 < len(chunks):
            nxt = chunks[k + 1]
            if nxt.start_ms <= ch.start_ms:
                v.append(f"[INVARIANT:CHUNK_ORDER] {sid} {label}[{k + 1}].start_ms({nxt.start_ms}) 가 "
                         f"단조 증가가 아님")
            expect = ch.start_ms + ch.target_ms + ch.pause_after_ms
            if expect != nxt.start_ms:
                v.append(f"[INVARIANT:CHUNK_GAP] {sid} {label}[{k}] start+target+pause({expect}) != "
                         f"다음 start_ms({nxt.start_ms})")
