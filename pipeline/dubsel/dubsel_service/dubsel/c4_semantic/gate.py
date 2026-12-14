"""의미 게이트."""
from __future__ import annotations

from ..common.types import GateResult


def semantic_gate(q, q_ref, delta, cfg, is_one_best: bool = False) -> GateResult:
    """q >= q_ref - delta - c4.eps 이면 통과. 1-best(cand_id 0)는 항상 통과.

    q 가 None(빈 후보)이면 1-best 가 아닌 한 탈락. q_ref 가 None(1-best 점수 없음)이면 비교 불가이므로 통과(사유 기록).
    """
    eps = float(cfg.c4.eps)
    if is_one_best:
        return GateResult("semantic", True, q, None, "1-best 는 항상 통과")
    if q is None:
        return GateResult("semantic", False, None, None, "q 없음(빈 후보)")
    if q_ref is None:
        return GateResult("semantic", True, q, None, "q_ref 없음: 비교 생략")
    threshold = q_ref - delta - eps
    passed = q >= threshold
    reason = "" if passed else f"q {q:.6f} < q_ref {q_ref:.6f} - delta {delta} - eps"
    return GateResult("semantic", passed, q, threshold, reason)
