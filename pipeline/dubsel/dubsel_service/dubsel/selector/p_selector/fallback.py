"""폴백 사다리.

생존 = 말투 통과 ∧ 속도 통과 ∧ 의미 통과.
L0 생존 >= ok_min_survivors -> ok/level 0.  L0 생존 1~2 -> L1 재판정 -> relaxed/level 1.
L0·L1 생존 0 -> L2(재의역 1회) -> L0 -> L1 재판정 -> 생존 >= 1 이면 그 단계 status/level 2.  그래도 0 -> L3 forced.

모든 후보에 대해 말투·투영·속도·의미·입모양을 끝까지 계산합니다(탈락해도 디버그용).
계산 순서: 말투 -> 투영 -> 의미(QE 는 후보 전체를 한 번에 배치) -> 입모양.
"""
from __future__ import annotations

import logging
from contextlib import nullcontext
from decimal import Decimal
from math import floor
from typing import Optional

from ...common.runlog import current_run
from ...common.types import Candidate, CandidateEval, SegmentContext, SelectionResult
from .gates import first_fail, rate_gate, semantic_gate
from .gates import style_gate as default_style_gate
from .projection import merged_w_lip, project
from .scoring import max_abs_ln_rho, rank, score, t_value

log = logging.getLogger(__name__)

LEVELS = ("L0", "L1")


# ---------------------------------------------------------------- 보조
def _item(rc, seg_id, cand_id):
    return rc.item(seg_id=seg_id, cand_id=cand_id) if rc is not None else nullcontext()


def _warn(rc, result: SelectionResult, code: str, msg: str = "", **data) -> None:
    result.warnings.append(code)
    if rc is not None:
        rc.warn(code, msg, **data)
    else:
        log.warning("%s %s", code, msg)


def _floor_half_up(x: float) -> int:
    return int(floor(Decimal(repr(float(x))) + Decimal("0.5")))


def resolve_services(services, cfg):
    """기본 부품(C3 style_gate, C5 lip_distance)을 채우고 필수 부품을 확인합니다."""
    if services is None:
        raise ValueError("services 가 필요하다")
    style_fn = services.style_gate or default_style_gate
    lip_fn = services.lip_distance
    if lip_fn is None:
        from ...c5_lip.score import lip_distance as lip_fn  # 늦은 import: panphon 이 없어도 다른 부분은 쓰게
    for name in ("g2p", "morph", "qe"):
        if getattr(services, name) is None:
            raise ValueError(f"services.{name} 가 필요하다")
    return style_fn, lip_fn


def _validate(ctx, candidates) -> list[Candidate]:
    if not isinstance(ctx, SegmentContext):
        raise TypeError(f"ctx 는 SegmentContext 이어야 한다: {type(ctx).__name__}")
    if not isinstance(candidates, (list, tuple)) or not candidates:
        raise ValueError("후보 목록이 비었다(1-best 는 항상 있어야 한다)")
    seen = set()
    for c in candidates:
        if not isinstance(c, Candidate):
            raise TypeError(f"후보는 Candidate 이어야 한다: {type(c).__name__}")
        if not isinstance(c.text, str):
            raise TypeError(f"cand {c.cand_id}: text 는 str 이어야 한다")
        if c.cand_id in seen:
            raise ValueError(f"cand_id 중복: {c.cand_id}")
        seen.add(c.cand_id)
    return sorted(candidates, key=lambda c: c.cand_id)  # 입력 순서와 무관한 처리 순서


# ---------------------------------------------------------------- 후보별 계산
def _eval_style_projection(ce: CandidateEval, ctx, services, style_fn, cfg, rc, result) -> None:
    seg_id = ctx.analysis.seg_id
    text = ce.candidate.text
    with _item(rc, seg_id, ce.candidate.cand_id):
        g = style_fn(text, ctx.target_style, cfg, morph=services.morph)
        ce.gates["style"] = g
        ce.style_detected = g.value if isinstance(g.value, str) else None
        try:
            from ...c3_style.classifier import classify
            _lvl, per = classify(text, services.morph, cfg=cfg)
            ce.style_ending = per[-1]["suffix"] if per else None
        except Exception:  # 말투 끝 표시는 디버그용이므로 실패해도 선택을 막지 않습니다
            ce.style_ending = None
        if text.split():
            ce.projection = project(text, ctx, services.morph, services.g2p, cfg)
            ce.t = t_value(ce.projection, cfg)


def _eval_lip(ce: CandidateEval, ctx, services, lip_fn, cfg, rc, result) -> None:
    if ce.projection is None:
        return
    w = merged_w_lip(ctx, ce.projection)
    if all(x == 0 for x in w):  # w 가 전부 0 이면 d 를 계산하지 않습니다
        ce.d, ce.d_chunks = None, [None] * len(w)
        return
    with _item(rc, ctx.analysis.seg_id, ce.candidate.cand_id):
        warns: list = []
        d, dc = lip_fn(ce.projection.en_frames_merged, ce.projection.chunk_texts,
                       ce.projection.chunk_target_ms, w, services.g2p, cfg, warnings=warns)
        ce.d, ce.d_chunks = d, list(dc)
        for wcode in dict.fromkeys(warns):
            _warn(rc, result, wcode, f"cand {ce.candidate.cand_id}", seg_id=ctx.analysis.seg_id,
                  cand_id=ce.candidate.cand_id)


def _eval_semantic(evals, ctx, services, rc) -> None:
    """후보 전체의 QE 를 한 번에 배치합니다."""
    src = ctx.analysis.text_en
    qs = services.qe.score_batch([(src, ce.candidate.text) for ce in evals])
    if len(qs) != len(evals):
        raise ValueError(f"QE 결과 수 {len(qs)} != 후보 수 {len(evals)}")
    for ce, q in zip(evals, qs):
        ce.q = None if q is None else float(q)


def _finish(ce: CandidateEval, ctx, cfg) -> None:
    ce.s = score(ce, ctx, cfg)


def evaluate_all(ctx, cands, services, style_fn, lip_fn, cfg, rc, result) -> list[CandidateEval]:
    evals = [CandidateEval(candidate=c) for c in cands]
    for ce in evals:
        _eval_style_projection(ce, ctx, services, style_fn, cfg, rc, result)
    _eval_semantic(evals, ctx, services, rc)
    for ce in evals:
        _eval_lip(ce, ctx, services, lip_fn, cfg, rc, result)
        _finish(ce, ctx, cfg)
    return evals


# ---------------------------------------------------------------- 판정
def q_ref_of(evals) -> Optional[float]:
    for ce in evals:
        if ce.candidate.cand_id == 0:
            return ce.q
    return None


def judge(ce: CandidateEval, level: str, q_ref, cfg) -> dict:
    """level("L0"|"L1")의 속도·의미 판정을 계산해 {"rate", "semantic"} GateResult 를 돌려줍니다(저장하지 않음)."""
    bounds = cfg.p3.bounds[level]
    delta = float(cfg.c4.delta[level])
    return {
        "rate": rate_gate(ce.projection, bounds, cfg),
        "semantic": semantic_gate(ce.q, q_ref, delta, cfg, is_one_best=(ce.candidate.cand_id == 0)),
    }


def apply_level(evals, level: str, cfg) -> list[CandidateEval]:
    """모든 후보에 level 판정을 기록(gates, survived, first_fail)하고 생존 후보를 돌려줍니다."""
    q_ref = q_ref_of(evals)
    for ce in evals:
        ce.gates.update(judge(ce, level, q_ref, cfg))
        ce.survived = all(ce.gates[n].passed for n in ("style", "rate", "semantic"))
        ce.first_fail = first_fail(ce.gates)
    return [ce for ce in evals if ce.survived]


def _passes(ce, level: str, q_ref, cfg) -> bool:
    g = judge(ce, level, q_ref, cfg)
    return ce.gates["style"].passed and g["rate"].passed and g["semantic"].passed


def mark_lowest_levels(evals, cfg) -> None:
    """lowest_level_passed = 통과한 가장 엄격한 단계(0 = L0 통과, 1 = L1 에서만 통과, None = 어느 단계도 통과 못 함)."""
    q_ref = q_ref_of(evals)
    for ce in evals:
        ce.lowest_level_passed = next((i for i, lv in enumerate(LEVELS) if _passes(ce, lv, q_ref, cfg)), None)


# ---------------------------------------------------------------- 재의역 피드백
def feedback_target(evals) -> CandidateEval:
    """말투 통과 후보 중 max|ln ρ| 최소(동점 cand_id 작은 쪽). 없으면 1-best."""
    pool = [ce for ce in evals if ce.gates["style"].passed and ce.projection is not None]
    if pool:
        return min(pool, key=lambda ce: (max_abs_ln_rho(ce.projection), ce.candidate.cand_id))
    for ce in evals:
        if ce.candidate.cand_id == 0:
            return ce
    return evals[0]


def make_feedback(ctx, target: CandidateEval, cfg) -> tuple[list[str], list[int]]:
    """-> (덩어리 문장 목록, Δs 목록). Δs_k = (τ·D̂_ko,k − K′_k) / (τ·(a_ko + b_ko·p̄)), 반올림 정수."""
    proj = target.projection
    if proj is None:
        raise ValueError("피드백 대상에 투영이 없다")
    a_ko, b_ko = ctx.calib.coef["ko"]
    unit = ctx.tau * (a_ko + b_ko * ctx.p_bar)
    deltas = [_floor_half_up((ctx.tau * d - k) / unit) for d, k in zip(proj.d_hat_ko_ms, proj.chunk_target_ms)]
    return list(proj.chunk_texts), deltas


def _norm(text: str) -> str:
    return " ".join(text.split())


def _new_candidates(raw, existing: list[CandidateEval]) -> list[Candidate]:
    cands = getattr(raw, "candidates", raw) or []
    seen_text = {_norm(ce.candidate.text) for ce in existing}
    used_ids = {ce.candidate.cand_id for ce in existing}
    out: list[Candidate] = []
    for c in cands:
        if _norm(c.text) in seen_text:
            continue
        cid = c.cand_id
        if cid in used_ids:
            cid = max(used_ids) + 1
            c = Candidate(cid, c.text, c.origin, c.round)
        seen_text.add(_norm(c.text))
        used_ids.add(cid)
        out.append(c)
    return sorted(out, key=lambda c: c.cand_id)


# ---------------------------------------------------------------- 사다리
def _alternates(evals, chosen, survivors, cfg, forced: bool) -> list[CandidateEval]:
    n_alt = int(cfg.p7.n_alternates)
    alts = [ce for ce in rank(survivors, cfg) if ce is not chosen][:n_alt]
    for ce in alts:
        ce.filled = False
    if len(alts) < n_alt:
        used = {id(chosen), *(id(a) for a in alts)}
        rest = [ce for ce in evals if id(ce) not in used]
        if forced:
            rest = sorted(rest, key=lambda ce: (max_abs_ln_rho(ce.projection), ce.candidate.cand_id))
        else:
            rest = rank(rest, cfg)
        for ce in rest[: n_alt - len(alts)]:
            ce.filled = True
            alts.append(ce)
    return alts


def _finalize(result: SelectionResult, evals, chosen, survivors, cfg, level_name: Optional[str], forced: bool) -> None:
    result.evals = sorted(evals, key=lambda ce: ce.candidate.cand_id)
    result.chosen = chosen
    chosen.filled = False
    result.alternates = _alternates(evals, chosen, survivors, cfg, forced)
    lv = level_name or "L1"
    b = cfg.p3.bounds[lv]
    result.applied_rho_bounds = (float(b[0]), float(b[1]))
    result.applied_delta = float(cfg.c4.delta[lv])


def run_ladder(ctx, candidates, services, cfg) -> SelectionResult:
    """L0 -> L1 -> L2(재의역 1회) -> L3."""
    cands = _validate(ctx, candidates)
    style_fn, lip_fn = resolve_services(services, cfg)
    rc = current_run()
    seg_id = ctx.analysis.seg_id
    result = SelectionResult(seg_id=seg_id)
    min_surv = int(cfg.p7.ok_min_survivors)

    evals = evaluate_all(ctx, cands, services, style_fn, lip_fn, cfg, rc, result)

    def decide(evs) -> Optional[tuple[str, list]]:
        """L0 -> (생존 < 최소면) L1. 생존이 1 이상인 단계를 (level, 생존목록)으로 돌려줍니다."""
        s0 = apply_level(evs, "L0", cfg)
        if len(s0) >= min_surv:
            return "L0", s0
        s1 = apply_level(evs, "L1", cfg)
        if s1:
            return "L1", s1
        return None

    # ---- L0, L1
    decided = decide(evals)
    if decided is not None:
        lv, surv = decided
        mark_lowest_levels(evals, cfg)
        chosen = rank(surv, cfg)[0]
        _finalize(result, evals, chosen, surv, cfg, lv, forced=False)
        result.status = "ok" if lv == "L0" else "relaxed"
        result.fallback_level = 0 if lv == "L0" else 1
        _log_pick(rc, result, f"{lv} 생존 {len(surv)}")
        return result

    # ---- L2: 재의역 1회
    # decide() 가 마지막으로 L1 을 적용했으므로 L0 판정이 필요하면 아래에서 다시 적용합니다.
    reparaphrased = False
    fn = services.paraphrase_fn
    if fn is None:
        _warn(rc, result, "REPARAPHRASE_SKIPPED", "paraphrase_fn 없음: L2 를 건너뛴다", seg_id=seg_id)
    else:
        target = feedback_target(evals)
        chunk_texts, deltas = make_feedback(ctx, target, cfg)
        if rc is not None:
            rc.info("L2 재의역 요청: 대상 cand %s, 덩어리 %s, Δs %s", target.candidate.cand_id, chunk_texts, deltas)
        reparaphrased = True
        try:
            raw = fn(ctx, round=1, feedback=(chunk_texts, deltas))
        except Exception as e:  # 재의역 실패는 L3 으로 넘어갑니다(오류는 기록)
            raw = None
            _warn(rc, result, "REPARAPHRASE_FAILED", f"{type(e).__name__}: {str(e)[:200]}", seg_id=seg_id)
        new = _new_candidates(raw, evals) if raw is not None else []
        if new:
            new_evals = [CandidateEval(candidate=c) for c in new]
            for ce in new_evals:
                _eval_style_projection(ce, ctx, services, style_fn, cfg, rc, result)
            _eval_semantic(new_evals, ctx, services, rc)  # 재의역 후보의 QE 만 추가 배치
            for ce in new_evals:
                _eval_lip(ce, ctx, services, lip_fn, cfg, rc, result)
                _finish(ce, ctx, cfg)
            evals = evals + new_evals
        s0 = apply_level(evals, "L0", cfg)
        decided2: Optional[tuple[str, list]] = ("L0", s0) if s0 else None
        if decided2 is None:
            s1 = apply_level(evals, "L1", cfg)
            if s1:
                decided2 = ("L1", s1)
        if decided2 is not None:
            lv, surv = decided2
            mark_lowest_levels(evals, cfg)
            chosen = rank(surv, cfg)[0]
            _finalize(result, evals, chosen, surv, cfg, lv, forced=False)
            result.status = "ok" if lv == "L0" else "relaxed"
            result.fallback_level = 2
            result.reparaphrased = True
            _log_pick(rc, result, f"L2 {lv} 생존 {len(surv)}")
            return result

    # ---- L3: 강제
    apply_level(evals, "L1", cfg)  # 디버그 표의 게이트 열을 가장 느슨한 단계(L1) 기준으로 맞춥니다
    mark_lowest_levels(evals, cfg)
    pool = [ce for ce in evals if ce.gates["style"].passed and ce.projection is not None]
    if not pool:
        pool = [ce for ce in evals if ce.projection is not None]
    if not pool:
        pool = list(evals)
    chosen = min(pool, key=lambda ce: (max_abs_ln_rho(ce.projection), ce.candidate.cand_id))
    _finalize(result, evals, chosen, [], cfg, "L1", forced=True)
    result.status = "forced"
    result.fallback_level = 3
    result.reparaphrased = reparaphrased
    result.needs_human_review = True
    _warn(rc, result, "FORCED_SELECTION", f"seg {seg_id}: 생존 후보 없음 -> 강제 선택 cand {chosen.candidate.cand_id}",
          seg_id=seg_id, cand_id=chosen.candidate.cand_id)
    _log_pick(rc, result, "L3 강제")
    return result


def _log_pick(rc, result: SelectionResult, how: str) -> None:
    if rc is not None and result.chosen is not None:
        rc.info("seg %s 선택: cand %s (%s) status=%s level=%s", result.seg_id, result.chosen.candidate.cand_id, how,
                result.status, result.fallback_level)
