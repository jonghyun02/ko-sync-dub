"""선택기 공통 인터페이스."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ..common.types import Candidate, SegmentContext, SelectionResult


@dataclass
class Services:
    """선택기에 주입하는 외부 부품 묶음.

    g2p: G2PPort / morph: MorphPort / qe: QEPort(score_batch)
    style_gate: (text, target, cfg, morph=None) -> GateResult   (기본: C3 style_gate)
    lip_distance: C5 lip_distance 와 같은 시그니처                 (기본: C5 lip_distance)
    paraphrase_fn: (ctx, round=1, feedback=(chunk_texts, Δs)) -> list[Candidate] 또는 .candidates 를 가진 객체.
                   None 이면 재의역(L2)을 건너뜁니다.
    cfg: 설정(없으면 선택기가 가진 cfg).
    """

    g2p: Any = None
    morph: Any = None
    qe: Any = None
    style_gate: Optional[Callable] = None
    lip_distance: Optional[Callable] = None
    paraphrase_fn: Optional[Callable] = None
    cfg: Any = None


class SelectorBase(ABC):
    """후보 목록 -> 1위 + 대체 2개."""

    @abstractmethod
    def select(self, ctx: SegmentContext, candidates: list[Candidate], services) -> SelectionResult:
        """services = 주입 묶음(g2p, morph, style_gate, qe, lip_distance, paraphrase_fn)."""
