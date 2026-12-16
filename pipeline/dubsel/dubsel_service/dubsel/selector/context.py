"""파일 -> SegmentContext (9단계).

τ·목표 음절 범위·p̄ 는 c2_paraphrase.target.target_range, 목표 말투는 c3_style.resolve_target 을 그대로 씁니다.
w_lip 은 연결 규칙 1~6 을 따릅니다.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Optional

from ..common import errors
from ..common.runlog import current_run
from ..common.types import Calibration, SegmentAnalysis, SegmentContext, VideoMetaSegment

W_LIP_NO_FRAMES = "W_LIP_NO_FRAMES"  # 02 에 seg 는 있지만 구간 안 프레임이 없음


def _visible(fr, lip) -> bool:
    """규칙 2: face_found AND is_speaker AND face_h_ratio >= min AND |yaw| <= max."""
    return bool(fr.face_found and fr.is_speaker
                and fr.face_h_ratio >= float(lip.min_face_h_ratio)
                and abs(fr.yaw_deg) <= float(lip.max_abs_yaw_deg))


def _ratio_to_w(n_visible: int, n_total: int, lip) -> float:
    """규칙 3: v >= full_ratio -> 1.0, v >= half_ratio -> 0.5, 아니면 0.0 (Decimal 정수 비교로 부동소수점 오차 방지)."""
    full = Decimal(str(lip.full_ratio))
    half = Decimal(str(lip.half_ratio))
    if n_visible >= full * n_total:
        return 1.0
    if n_visible >= half * n_total:
        return 0.5
    return 0.0


def compute_w_lip(seg: SegmentAnalysis, vm: Optional[VideoMetaSegment], cfg) -> tuple[list[float], list, list[str]]:
    """-> (덩어리별 w_lip, 덩어리별 mar_mean(None 가능), 경고 코드 목록)."""
    lip = cfg.lip
    n = len(seg.chunks)
    warns: list[str] = []
    if vm is None:  # 규칙 5
        return [float(lip.default_w)] * n, [None] * n, [errors.W_LIP_DEFAULT]

    # 규칙 6: 덩어리별 mar 평균(보이는 프레임만)은 기록용
    mar_mean: list = []
    for ch in seg.chunks:
        vals = [fr.mar for fr in vm.frames if ch.start_ms <= fr.t_ms < ch.end_ms and _visible(fr, lip)]
        mar_mean.append(sum(vals) / len(vals) if vals else None)

    if vm.w_lip is not None:  # 규칙 1
        return [float(vm.w_lip)] * n, mar_mean, warns

    def one(lo: int, hi: int) -> float:
        frs = [fr for fr in vm.frames if lo <= fr.t_ms < hi]
        if not frs:
            if W_LIP_NO_FRAMES not in warns:
                warns.append(W_LIP_NO_FRAMES)
            return 0.0
        return _ratio_to_w(sum(1 for fr in frs if _visible(fr, lip)), len(frs), lip)

    if lip.unit == "sentence":  # 규칙 4: 문장 유효 구간 하나 -> 모든 덩어리에 같은 값
        w = one(seg.eff_start_ms, seg.eff_end_ms)
        return [w] * n, mar_mean, warns
    return [one(ch.start_ms, ch.end_ms) for ch in seg.chunks], mar_mean, warns


class ContextBuilder:
    """τ, 목표 음절 범위, p̄, 목표 말투, w_lip 을 계산해 SegmentContext 를 만듭니다.

    build() 가 만든 부가 정보(경고 코드, mar_mean, 말투 출처, N*)는 `self.info[seg_id]` 에 남습니다.
    """

    def __init__(self, cfg, g2p=None, morph=None):
        self.cfg = cfg
        if g2p is None:
            from ..units.g2p import make_g2p
            g2p = make_g2p(cfg)
        self.g2p = g2p
        self.morph = morph
        self.info: dict[str, dict] = {}

    def build(self, seg_analysis, translation, video_meta, calib: Optional[Calibration], cfg=None) -> SegmentContext:
        from ..c2_paraphrase.target import provisional_calibration, target_range
        from ..c3_style.classifier import resolve_target

        cfg = cfg or self.cfg
        rc = current_run()
        seg_id = seg_analysis.seg_id
        warns: list[str] = []

        def warn(code: str, msg: str) -> None:
            if code not in warns:
                warns.append(code)
            if rc is not None:
                rc.warn(code, msg, seg_id=seg_id)

        lo, hi, n_star, p_bar, tau = target_range(seg_analysis, translation.one_best, calib, self.g2p, cfg,
                                                  warnings=warns)
        ccal = calib if calib is not None else provisional_calibration(cfg)

        target, style_src = resolve_target(translation.style, translation.one_best, self.morph, cfg=cfg)
        if target is None:
            warn(errors.STYLE_TARGET_UNKNOWN, f"seg {seg_id}: 목표 말투를 알 수 없어 말투 게이트 생략")

        w_lip, mar_mean, wwarns = compute_w_lip(seg_analysis, video_meta, cfg)
        for code in wwarns:
            if code == errors.W_LIP_DEFAULT:
                why = "02 파일 없음" if video_meta is None else "해당 seg 없음"
                warn(code, f"seg {seg_id}: {why} -> w_lip 기본값 {cfg.lip.default_w}")
            else:
                warn(code, f"seg {seg_id}: 02 에 구간 프레임이 없어 w_lip 0.0")

        self.info[seg_id] = {"warnings": warns, "mar_mean": mar_mean, "style_source": style_src,
                             "n_star": n_star, "w_lip_source": (
                                 "default" if video_meta is None else
                                 "given" if video_meta.w_lip is not None else "frames")}
        return SegmentContext(analysis=seg_analysis, translation=translation, w_lip=w_lip, tau=tau, calib=ccal,
                              target_range=(lo, hi), target_style=target, p_bar=p_bar)
