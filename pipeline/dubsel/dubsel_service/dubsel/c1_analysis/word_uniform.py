"""MFA 가 없을 때의 대체 정렬: 단어 구간을 count_en 발음 음소 수로 균등 분할."""
from __future__ import annotations

from typing import Optional

from ..common.rounding import rhu
from ..units.count import en_word_phones, tokenize_en


def word_phones(word: str, warnings: Optional[list] = None) -> list[str]:
    """01 의 단어 하나의 ARPAbet 음소(count_en 과 같은 토큰화·사전). 토큰이 없으면 빈 목록."""
    out: list[str] = []
    for tok in tokenize_en(word):
        out += en_word_phones(tok, warnings)
    return out


def fill_word_times(words, seg_start_ms: Optional[int] = None, seg_end_ms: Optional[int] = None
                    ) -> list[tuple[str, int, int]]:
    """시각이 null 인 단어를 앞뒤 단어 사이로 보간합니다. -> [(w, start_ms, end_ms)].

    연속된 null 단어 묶음은 음소 수에 비례해(정수 반올림 rhu) 앞 단어 끝 ~ 뒤 단어 시작 사이를 나눕니다.
    맨 앞/맨 뒤 null 은 seg_start_ms/seg_end_ms 를 경계로 씁니다(없으면 ValueError).
    """
    n = len(words)
    start = [w.start_ms for w in words]
    end = [w.end_ms for w in words]
    i = 0
    while i < n:
        if start[i] is not None and end[i] is not None:
            i += 1
            continue
        j = i
        while j < n and (start[j] is None or end[j] is None):
            j += 1
        left = end[i - 1] if i > 0 else seg_start_ms
        right = start[j] if j < n else seg_end_ms
        if left is None or right is None:
            raise ValueError("단어 시각 보간 경계가 없음(문장 구간을 함께 넘겨야 함)")
        if right < left:
            right = left
        weights = [max(len(word_phones(words[k].w)), 1) for k in range(i, j)]
        total, cum, span = sum(weights), 0, right - left
        prev = left
        for k, wgt in zip(range(i, j), weights):
            cum += wgt
            nxt = right if k == j - 1 else left + rhu(span * cum, total)
            start[k], end[k] = prev, nxt
            prev = nxt
        i = j
    return [(w.w, int(s), int(e)) for w, s, e in zip(words, start, end)]


def split_word(phones: list[str], start_ms: int, end_ms: int) -> list[tuple[str, int, int]]:
    """단어 구간을 음소 수로 균등 분할(정수 ms, 몫 = 길이 // 음소 수, 마지막 음소가 나머지를 가짐)."""
    n = len(phones)
    if n == 0:
        return []
    each = (end_ms - start_ms) // n
    out = []
    for k, p in enumerate(phones):
        s = start_ms + each * k
        e = end_ms if k == n - 1 else s + each
        out.append((p, s, e))
    return out


def phones_from_words(words, cfg=None, seg_start_ms: Optional[int] = None, seg_end_ms: Optional[int] = None,
                      warnings: Optional[list] = None) -> list[tuple[str, int, int]]:
    """01 의 단어(시각 null 은 보간)를 음소 수로 균등 분할. -> [(phone, start_ms, end_ms)]."""
    out: list[tuple[str, int, int]] = []
    for (w, s, e) in fill_word_times(words, seg_start_ms, seg_end_ms):
        out += split_word(word_phones(w, warnings), s, e)
    return out
