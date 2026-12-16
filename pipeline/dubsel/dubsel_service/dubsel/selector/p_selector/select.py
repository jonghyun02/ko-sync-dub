"""P-선택기: 부품 조립."""
from __future__ import annotations

from ...common.config import get_default_config
from ..base import SelectorBase
from .fallback import run_ladder


class PSelector(SelectorBase):
    """한 세그먼트의 후보 -> 1위 + 대체 2개. cfg 는 생성자 > services.cfg > 기본 설정 순으로 씁니다."""

    def __init__(self, cfg=None):
        self.cfg = cfg

    def select(self, ctx, candidates, services):
        cfg = self.cfg or getattr(services, "cfg", None) or get_default_config()
        return run_ladder(ctx, candidates, services, cfg)


def make_paraphrase_fn(cfg, llm=None, cache=None):
    """C2 paraphrase_segment 를 services.paraphrase_fn 형태로 감쌉니다(9단계가 사용)."""
    from ...c2_paraphrase.run import paraphrase_segment

    def fn(ctx, round=1, feedback=None):  # noqa: A002
        return paraphrase_segment(ctx, round=round, feedback=feedback, cfg=cfg, llm=llm, cache=cache).candidates

    return fn
