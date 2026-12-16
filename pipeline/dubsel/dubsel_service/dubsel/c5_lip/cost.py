"""프레임 간 비용."""
from __future__ import annotations

import numpy as np

from ..common.types import FrameToken

_KINDS = ("V", "B", "N", "S")
_CACHE: dict = {}


def _params(cfg) -> tuple:
    c = cfg.c5.cost
    s = c.S
    return (float(c.bn), float(c.bv), float(c.nv),
            float(s.S), float(s.B), float(s.N), float(s.V))


def _key(t: FrameToken) -> tuple:
    if t.kind not in _KINDS:
        raise ValueError(f"알 수 없는 프레임 클래스: {t.kind!r}")
    if t.kind == "V":
        if t.o is None or t.r is None:
            raise ValueError("V 프레임은 o, r 좌표가 필요하다")
        return ("V", float(t.o), float(t.r))
    return (t.kind, None, None)


def _pair_cost(kx: tuple, ky: tuple, p: tuple) -> float:
    bn, bv, nv, sS, sB, sN, sV = p
    a, b = kx[0], ky[0]
    if a == "V" and b == "V":
        return 0.5 * abs(kx[1] - ky[1]) / 2 + 0.5 * abs(kx[2] - ky[2])
    if "S" in (a, b):
        other = b if a == "S" else a
        return {"S": sS, "B": sB, "N": sN, "V": sV}[other]
    if a == b:  # B-B, N-N
        return 0.0
    pair = {a, b}
    if pair == {"B", "N"}:
        return bn
    if pair == {"B", "V"}:
        return bv
    return nv  # N-V


def cost(x: FrameToken, y: FrameToken, cfg) -> float:
    """c(V,V) = 0.5*|Δo|/2 + 0.5*|Δr|, B-B 0, N-N 0, B-N bn, B-V bv, N-V nv, S 행은 c5.cost.S."""
    return _pair_cost(_key(x), _key(y), _params(cfg))


def cost_matrix(xs, ys, cfg):
    """프레임열 xs, ys 의 비용 행렬(numpy, len(xs) x len(ys)). (클래스·좌표) 조합 단위로 캐시합니다."""
    p = _params(cfg)
    kx = [_key(t) for t in xs]
    ky = [_key(t) for t in ys]
    ux = sorted(set(kx), key=repr)
    uy = sorted(set(ky), key=repr)
    ix = {k: i for i, k in enumerate(ux)}
    iy = {k: i for i, k in enumerate(uy)}
    small = np.empty((len(ux), len(uy)), dtype=float)
    for a, ka in enumerate(ux):
        for b, kb in enumerate(uy):
            ck = (ka, kb, p)
            v = _CACHE.get(ck)
            if v is None:
                v = _pair_cost(ka, kb, p)
                _CACHE[ck] = v
            small[a, b] = v
    rows = np.fromiter((ix[k] for k in kx), dtype=np.intp, count=len(kx))
    cols = np.fromiter((iy[k] for k in ky), dtype=np.intp, count=len(ky))
    return small[np.ix_(rows, cols)]
