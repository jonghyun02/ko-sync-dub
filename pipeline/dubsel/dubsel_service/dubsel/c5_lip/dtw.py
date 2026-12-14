"""띠 제약 DTW. numpy 직접 구현."""
from __future__ import annotations

from decimal import ROUND_CEILING, Decimal

import numpy as np

from .cost import cost_matrix


def band_radius(L: int, cfg) -> int:
    """r = max(band_min, ceil(band_ratio * L)). band_ratio 는 Decimal(str()) 로 계산."""
    ceil_part = int((Decimal(str(cfg.c5.band_ratio)) * Decimal(L)).to_integral_value(rounding=ROUND_CEILING))
    return max(int(cfg.c5.band_min), ceil_part)


def banded_dtw(x, y, cfg) -> tuple:
    """-> (d, D_end, path_len, r). d = D(L,L)/경로 길이. 역추적 동점: 대각 -> (i-1,j) -> (i,j-1)."""
    L = len(x)
    if L != len(y):
        raise ValueError(f"DTW 입력 길이가 다르다: {len(x)} != {len(y)}")
    if L < 1:
        raise ValueError("DTW 입력이 비어 있다")
    r = band_radius(L, cfg)
    C = cost_matrix(x, y, cfg)
    D = np.full((L + 1, L + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, L + 1):
        for j in range(max(1, i - r), min(L, i + r) + 1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    d_end = float(D[L, L])
    i = j = L
    n = 1
    while (i, j) != (1, 1):
        best = None
        bv = np.inf
        for a, b in ((i - 1, j - 1), (i - 1, j), (i, j - 1)):
            v = D[a, b]
            if v < bv:
                bv, best = v, (a, b)
        i, j = best
        n += 1
    return d_end / n, d_end, n, r
