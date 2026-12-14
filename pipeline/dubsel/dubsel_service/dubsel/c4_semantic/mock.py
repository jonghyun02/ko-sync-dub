"""Mock QE (테스트 전용)."""
from __future__ import annotations

import hashlib
from typing import Callable, Optional

from .qe_port import QEPort


def hash_score(src: str, mt: str) -> float:
    """결정적 가짜 점수 [0.5, 1.0). CLI --mock-qe 용."""
    h = hashlib.sha256((src + "\x00" + mt).encode("utf-8")).digest()
    return round(0.5 + (int.from_bytes(h[:4], "big") / 2**32) * 0.5, 6)


class MockQE(QEPort):
    """(src, mt) -> 점수 사전 주입. 사전에 없는 쌍이면 KeyError(default_fn 이 있으면 그것으로 계산)."""

    is_mock = True
    model_name = "mock"

    def __init__(self, scores: Optional[dict] = None, default_fn: Optional[Callable[[str, str], float]] = None,
                 model_name: str = "mock"):
        self.scores = dict(scores or {})
        self.default_fn = default_fn
        self.model_name = model_name
        self.calls: list[list[tuple[str, str]]] = []

    @property
    def n_scored(self) -> int:
        return sum(len(c) for c in self.calls)

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[Optional[float]]:
        self.calls.append(list(pairs))
        out: list[Optional[float]] = []
        for src, mt in pairs:
            if not (mt or "").strip():
                out.append(None)
                continue
            key = (src, mt)
            if key in self.scores:
                out.append(float(self.scores[key]))
            elif self.default_fn is not None:
                out.append(float(self.default_fn(src, mt)))
            else:
                raise KeyError(f"MockQE 에 주입되지 않은 쌍: src={src!r}, mt={mt!r}")
        return out
