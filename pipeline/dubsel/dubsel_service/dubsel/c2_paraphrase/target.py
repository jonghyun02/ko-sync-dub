"""목표 음절 범위. 9단계 ContextBuilder 가 재사용합니다."""
from __future__ import annotations

import logging
from decimal import Decimal
from math import floor
from typing import Optional

from ..common import errors
from ..common.runlog import current_run
from ..common.types import Calibration
from ..units.count import count_ko

log = logging.getLogger(__name__)


def provisional_calibration(cfg) -> Calibration:
    """calibration 이 없을 때 쓰는 임시 계수(cfg.calibration.provisional)."""
    prov = cfg.calibration.provisional
    coef = {lang: (float(prov[lang].a), float(prov[lang].b)) for lang in ("ko", "en")}
    return Calibration(coef=coef, unit_counter_version=cfg.units.version, length_def=cfg.c1.k_prime_def,
                       source="provisional", fit_stats={})


def _floor_half_up(x: float) -> int:
    """floor(x + 0.5). 부동소수점 오차를 피하려고 Decimal 로 계산."""
    return int(floor(Decimal(repr(float(x))) + Decimal("0.5")))


def target_range(analysis_seg, one_best: str, calib: Optional[Calibration], g2p, cfg,
                 warnings: Optional[list] = None) -> tuple[int, int, float, float, float]:
    """-> (lo, hi, n_star, p_bar, tau).

    τ = k_total_ms / D̂_en, p̄ = phon_ko(G2P(1-best)) / syl_ko(1-best),
    N* = k_total_ms / (τ·(a_ko + b_ko·p̄)) × target_k,
    lo = floor((1-tol)·N* + 0.5), hi = floor((1+tol)·N* + 0.5).
    calibration 이 없으면 cfg.calibration.provisional 을 쓰고 경고 CALIB_PROVISIONAL.
    """
    if calib is None:
        calib = provisional_calibration(cfg)
        msg = f"seg {analysis_seg.seg_id}: calibration 없음 -> 임시 계수 사용"
        if warnings is not None:
            warnings.append(errors.CALIB_PROVISIONAL)
        rc = current_run()
        if rc is not None:
            rc.warn(errors.CALIB_PROVISIONAL, msg, seg_id=analysis_seg.seg_id)
        else:
            log.warning("%s %s", errors.CALIB_PROVISIONAL, msg)
    a_ko, b_ko = calib.coef["ko"]
    a_en, b_en = calib.coef["en"]
    d_en = a_en * analysis_seg.en_syll + b_en * analysis_seg.en_phon
    if d_en <= 0:
        raise ValueError(f"seg {analysis_seg.seg_id}: 영어 예측 길이 D̂_en <= 0 (en_syll={analysis_seg.en_syll})")
    k_total = analysis_seg.k_total_ms
    tau = k_total / d_en
    syl, phon, _ = count_ko(one_best, g2p, cfg)
    if syl <= 0:
        raise ValueError(f"seg {analysis_seg.seg_id}: 1-best 에 한글 음절이 없음: {one_best[:50]!r}")
    p_bar = phon / syl
    denom = tau * (a_ko + b_ko * p_bar)
    if denom <= 0:
        raise ValueError(f"seg {analysis_seg.seg_id}: 한국어 예측 계수가 0 이하")
    n_star = k_total / denom * float(cfg.c2.target_k)
    tol = float(cfg.c2.target_tol)
    lo = _floor_half_up((1.0 - tol) * n_star)
    hi = _floor_half_up((1.0 + tol) * n_star)
    return lo, hi, n_star, p_bar, tau
