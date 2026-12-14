"""M-선택기 (이번 범위 밖: NotImplementedError 만)."""
from __future__ import annotations

from .base import SelectorBase


class MSelector(SelectorBase):
    def select(self, ctx, candidates, services):
        raise NotImplementedError("selector 미구현")
