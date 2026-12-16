"""G2P Port. Real = g2pK(설치 실패 시 경고 후 Identity), Identity = 입력 그대로(Mock)."""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Optional

from ..common import errors

log = logging.getLogger(__name__)


class G2PPort(ABC):
    """한국어 발음 변환 Port. 문장 전체에 한 번 적용하고 띄어쓰기를 유지합니다.

    결과의 어절 수가 원문과 다르면 어절마다 따로 적용합니다.
    """

    is_mock = False

    def __init__(self):
        self.warnings: list[str] = []

    @abstractmethod
    def _convert(self, text: str) -> str:
        """원문 한 덩어리를 발음 표기로 변환."""

    def pronounce(self, text: str) -> str:
        out = self._convert(text)
        if len(out.split()) != len(text.split()):
            out = " ".join(self._convert(w) for w in text.split())
        return out


class IdentityG2P(G2PPort):
    """입력 그대로 돌려줍니다. 테스트 전용(is_mock = True)."""

    is_mock = True

    def _convert(self, text: str) -> str:
        return text


class G2pkG2P(G2PPort):
    """g2pK 실제 구현. 설치·초기화에 실패하면 경고 G2P_FALLBACK 을 남기고 Identity 로 대체합니다."""

    def __init__(self):
        super().__init__()
        self._impl = None
        self.fallback = False
        try:
            from g2pk import G2p  # 설치되어 있어야 함(mecab 필요)
            self._impl = G2p()
        except Exception as e:
            self.fallback = True
            self.warnings.append(errors.G2P_FALLBACK)
            self.fallback_reason = f"{type(e).__name__}: {e}"
            log.warning("%s g2pK 를 쓸 수 없어 Identity 로 대체합니다: %s", errors.G2P_FALLBACK, self.fallback_reason)

    @property
    def is_mock(self) -> bool:  # type: ignore[override]
        # Identity 로 대체되면 Mock 과 같은 상태이므로 실행 헤더에 mock 표시가 필요합니다
        return self.fallback

    def _convert(self, text: str) -> str:
        if self._impl is None:
            return text
        return self._impl(text)


def make_g2p(cfg, mock: bool = False) -> G2PPort:
    """cfg.units.g2p 와 --mock-g2p 에 따라 구현을 고릅니다."""
    if mock or cfg.units.g2p == "identity":
        return IdentityG2P()
    return G2pkG2P()
