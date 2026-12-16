"""TextGrid 읽기 (tiers "words", "phones"). 긴 형식(MFA 출력 형식)만 지원합니다.

초 -> ms: Decimal 계산 후 0.5 올림(common.rounding.sec_to_ms). 세그먼트 wav 기준 시각에
세그먼트 start_ms 를 더해 클립 절대 시각으로 바꿉니다(변환 후에 더하므로 올림 오차가 쌓이지 않습니다).
"""
from __future__ import annotations

import re

from ..common.rounding import sec_to_ms

_NUM = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
_ITEM_SPLIT = re.compile(r"^\s*item\s*\[\d+\]\s*:", re.M)
_NAME = re.compile(r'name\s*=\s*"((?:[^"]|"")*)"')
_INTERVAL = re.compile(r"xmin\s*=\s*" + _NUM + r"\s*xmax\s*=\s*" + _NUM + r'\s*text\s*=\s*"((?:[^"]|"")*)"')


class TextGridError(ValueError):
    """TextGrid 를 읽을 수 없음(word_uniform 으로 대체해야 함)."""


def read_tier(textgrid_text: str, tier: str, seg_start_ms: int) -> list[tuple[str, int, int]]:
    """tier 이름의 IntervalTier -> [(label, start_ms, end_ms)] 클립 절대 시각."""
    if "TextGrid" not in textgrid_text[:200]:
        raise TextGridError("TextGrid 헤더 없음")
    blocks = _ITEM_SPLIT.split(textgrid_text)[1:]
    if not blocks:
        raise TextGridError("tier(item) 를 찾지 못함(긴 형식 TextGrid 만 지원)")
    for blk in blocks:
        m = _NAME.search(blk)
        if m is None or m.group(1) != tier:
            continue
        out = []
        for a, b, text in _INTERVAL.findall(blk):
            out.append((text.replace('""', '"').strip(), seg_start_ms + sec_to_ms(a), seg_start_ms + sec_to_ms(b)))
        if not out:
            raise TextGridError(f"tier {tier!r} 에 구간이 없음")
        return out
    raise TextGridError(f"tier {tier!r} 없음")


def read_phones(textgrid_text: str, seg_start_ms: int) -> list[tuple[str, int, int]]:
    """-> [(label, start_ms, end_ms)] 클립 절대 시각. 빈 라벨 구간도 그대로 돌려줍니다(시간축에서 S)."""
    return read_tier(textgrid_text, "phones", seg_start_ms)


def read_words(textgrid_text: str, seg_start_ms: int) -> list[tuple[str, int, int]]:
    """-> [(word, start_ms, end_ms)]."""
    return read_tier(textgrid_text, "words", seg_start_ms)
