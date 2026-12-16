"""형태소 Port (Real = kiwipiepy)."""
from __future__ import annotations

import bisect
import re
from abc import ABC, abstractmethod
from typing import Optional

PUNCT_TAGS = frozenset({"SF", "SP", "SS", "SE", "SO", "SW"})
_WS_TOKEN = re.compile(r"\S+")


class MorphPort(ABC):
    """형태소 분석 Port."""

    is_mock = False

    @abstractmethod
    def sentences(self, text: str) -> list[str]:
        """문장 분리(split_into_sents)."""

    @abstractmethod
    def last_ef(self, sentence: str) -> Optional[str]:
        """문장의 마지막 EF 형태소 form."""

    @abstractmethod
    def eojeol_last_tags(self, text: str) -> list[str]:
        """공백으로 나눈 어절마다 문장부호 태그(SF SP SS SE SO SW)를 제외한 마지막 형태소 태그."""


class KiwiMorph(MorphPort):
    """kiwipiepy 실제 구현. Kiwi 인스턴스는 처음 쓸 때 만듭니다."""

    def __init__(self, kiwi=None):
        self._kiwi = kiwi

    @property
    def kiwi(self):
        if self._kiwi is None:
            from kiwipiepy import Kiwi
            self._kiwi = Kiwi()
        return self._kiwi

    @property
    def version(self) -> str:
        import kiwipiepy
        return getattr(kiwipiepy, "__version__", "unknown")

    def tokens(self, text: str) -> list:
        """-> [(form, tag, start, len)]"""
        if not isinstance(text, str) or not text.strip():
            return []
        return [(t.form, t.tag, t.start, t.len) for t in self.kiwi.tokenize(text)]

    def sentences(self, text: str) -> list[str]:
        if not isinstance(text, str) or not text.strip():
            return []
        return [s.text for s in self.kiwi.split_into_sents(text) if s.text.strip()]

    def last_ef(self, sentence: str) -> Optional[str]:
        ef = None
        for form, tag, _s, _l in self.tokens(sentence):
            if tag == "EF":
                ef = form
        return ef

    def eojeol_last_tags(self, text: str) -> list[str]:
        if not isinstance(text, str):
            return []
        spans = [(m.start(), m.end()) for m in _WS_TOKEN.finditer(text)]
        if not spans:
            return []
        starts = [s for s, _ in spans]
        tags = [""] * len(spans)
        for _form, tag, start, _len in self.tokens(text):
            if tag in PUNCT_TAGS:
                continue
            i = max(bisect.bisect_right(starts, start) - 1, 0)
            tags[i] = tag  # 토큰은 start 순서이므로 마지막 대입이 어절의 마지막 형태소
        return tags


class MockMorph(MorphPort):
    """사전 주입형. 테스트 전용.

    table = {"sentences": {text: [문장...]}, "last_ef": {문장: form|None},
             "eojeol_tags": {text: [태그...]}}  (없는 키는 기본 동작: 문장 1개, EF 없음, 태그 [])
    """

    is_mock = True

    def __init__(self, table=None):
        table = dict(table or {})
        self.sent_table = dict(table.get("sentences", {}))
        self.ef_table = dict(table.get("last_ef", {}))
        self.tag_table = dict(table.get("eojeol_tags", {}))

    def sentences(self, text: str) -> list[str]:
        if not isinstance(text, str) or not text.strip():
            return []
        return list(self.sent_table.get(text, [text]))

    def last_ef(self, sentence: str) -> Optional[str]:
        return self.ef_table.get(sentence)

    def eojeol_last_tags(self, text: str) -> list[str]:
        return list(self.tag_table.get(text, []))


_default_morph: Optional[KiwiMorph] = None


def get_default_morph() -> KiwiMorph:
    global _default_morph
    if _default_morph is None:
        _default_morph = KiwiMorph()
    return _default_morph
