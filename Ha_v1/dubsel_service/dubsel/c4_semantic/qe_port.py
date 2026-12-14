"""QE Port."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class QEPort(ABC):
    """(영어 원문, 한국어 후보) 쌍의 참조 없는 품질 점수 Port."""

    is_mock = False
    model_name = ""

    @abstractmethod
    def score_batch(self, pairs: list[tuple[str, str]]) -> list[Optional[float]]:
        """-> 쌍마다 q (빈 mt 는 None)."""
