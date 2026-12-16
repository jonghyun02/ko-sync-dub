"""점수·정렬."""
from __future__ import annotations

import math
from typing import Optional

from .projection import merged_w_lip, safe_ln


def max_abs_ln_rho(projection) -> float:
    """max_k |ln ρ_k|. 투영이 없으면 +inf."""
    if projection is None or not projection.rho:
        return math.inf
    return max(abs(safe_ln(r)) for r in projection.rho)


def t_value(projection, cfg) -> Optional[float]:
    """t = max_k |ln ρ_k| / t_norm (상한 없음)."""
    if projection is None or not projection.rho:
        return None
    return max_abs_ln_rho(projection) / float(cfg.p6.t_norm)


def score(ce, ctx, cfg) -> Optional[float]:
    """S = w_lip_eff*w_lip*(1 - d) + w_sem*q - w_rate*t.

    입모양 항: 덩어리별 d_k 가 있으면 w_lip * Σ_k (K'_k/ΣK')*w_k*(1 - d_k)
    (d_k=None 인 덩어리는 제외하고 재정규화), 없으면 w_lip_eff*w_lip*(1 - d).
    w 가 전부 0 이거나 d 가 없으면 입모양 항은 0. q·t 가 없으면 None.
    """
    if ce.q is None or ce.t is None:
        return None
    p6 = cfg.p6
    lip = 0.0
    w = merged_w_lip(ctx, ce.projection)
    if ce.d is not None and any(x != 0 for x in w):
        targets = ce.projection.chunk_target_ms if ce.projection is not None else []
        dc = ce.d_chunks
        if len(dc) == len(w) == len(targets):
            den = sum(tg for tg, d in zip(targets, dc) if d is not None)
            if den > 0:
                lip = float(p6.w_lip) * sum(tg / den * wk * (1.0 - d)
                                            for tg, wk, d in zip(targets, w, dc) if d is not None)
        else:
            lip = (sum(w) / len(w)) * float(p6.w_lip) * (1.0 - ce.d)
    return lip + float(p6.w_sem) * ce.q - float(p6.w_rate) * ce.t


def _canon_key(ce):
    s = ce.s
    return (s is None, -(s if s is not None else 0.0), ce.candidate.cand_id)


def _beats(a, b, eps: float) -> bool:
    """a 가 b 보다 앞서는가: S 내림차순, 차이 < eps 면 t 작은 쪽 -> cand_id 0 -> cand_id 작은 쪽."""
    if a.s is None or b.s is None:
        if (a.s is None) != (b.s is None):
            return b.s is None
        return a.candidate.cand_id < b.candidate.cand_id
    if abs(a.s - b.s) >= eps:
        return a.s > b.s
    ta, tb = a.t, b.t
    if ta is not None and tb is not None and abs(ta - tb) >= eps:
        return ta < tb
    ia, ib = a.candidate.cand_id, b.candidate.cand_id
    if (ia == 0) != (ib == 0):
        return ia == 0
    return ia < ib


def rank(evals, cfg) -> list:
    """S 내림차순, |S1 - S2| < p6.eps 이면 t 작은 쪽 -> cand_id 0 우선 -> cand_id 작은 쪽.

    입력 순서와 무관하게 같은 결과가 나오도록 (-S, cand_id) 순으로 먼저 정렬한 뒤 선택 정렬합니다.
    """
    eps = float(cfg.p6.eps)
    pool = sorted(evals, key=_canon_key)
    out = []
    while pool:
        best = pool[0]
        for c in pool[1:]:
            if _beats(c, best, eps):
                best = c
        out.append(best)
        pool = [c for c in pool if c is not best]
    return out
