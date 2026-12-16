"""게이트 래퍼. 말투·의미는 C3·C4 함수를 감싸기만 합니다."""
from __future__ import annotations

import math
from typing import Optional

from ...c3_style.classifier import style_gate as _c3_style_gate
from ...c4_semantic.gate import semantic_gate as _c4_semantic_gate
from ...common.types import GateResult
from .projection import safe_ln

GATE_ORDER = ("style", "rate", "semantic")


def rate_gate(projection, bounds, cfg) -> GateResult:
    """모든 k 에서 ln ρ_lo - eps_log <= ln ρ_k <= ln ρ_hi + eps_log.

    예: 68.8/86 = 0.7999999999999999 는 하한 0.80 을 통과합니다(eps_log 때문).
    value = 덩어리별 ρ 목록, threshold = [lo, hi].
    """
    lo, hi = float(bounds[0]), float(bounds[1])
    if projection is None:
        return GateResult("rate", False, None, [lo, hi], "투영 없음(빈 후보)")
    eps = float(cfg.p3.eps_log)
    ln_lo, ln_hi = math.log(lo) - eps, math.log(hi) + eps
    bad = [k for k, r in enumerate(projection.rho) if not (ln_lo <= safe_ln(r) <= ln_hi)]
    passed = not bad
    reason = "" if passed else "속도 범위 밖: " + ", ".join(
        f"덩어리 {k} ρ={projection.rho[k]:.6f}" for k in bad) + f" (허용 [{lo}, {hi}])"
    return GateResult("rate", passed, list(projection.rho), [lo, hi], reason)


def style_gate(cand_text: str, target: Optional[str], cfg, morph=None, rules=None) -> GateResult:
    """C3 말투 게이트 래퍼."""
    return _c3_style_gate(cand_text, target, cfg, morph=morph, rules=rules)


def semantic_gate(q, q_ref, delta, cfg, is_one_best: bool = False) -> GateResult:
    """C4 의미 게이트 래퍼."""
    return _c4_semantic_gate(q, q_ref, delta, cfg, is_one_best=is_one_best)


def first_fail(gates: dict) -> Optional[str]:
    """GATE_ORDER 순서로 처음 탈락한 게이트 이름. 모두 통과면 None."""
    for name in GATE_ORDER:
        g = gates.get(name)
        if g is not None and not g.passed:
            return name
    return None


def fail_reasons(gates: dict) -> list[str]:
    """탈락한 모든 게이트의 '이름: 사유' 목록(9단계 디버그 표용)."""
    return [f"{n}: {gates[n].reason}" for n in GATE_ORDER if n in gates and not gates[n].passed]
