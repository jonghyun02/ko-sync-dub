"""한국어 예측 시간축."""
from __future__ import annotations

import unicodedata

from ..common.rounding import part, rhu
from ..common.types import FrameToken

CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = ("", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ",
        "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ")
B_ONSET = set("ㅂㅃㅍㅁ")
# 종성 B 목록: ㅂ ㅍ ㅁ ㅄ ㄻ ㄼ ㄿ (ㅍ 종성도 B 로 봅니다).
B_CODA = set(["ㅂ", "ㅍ", "ㅁ", "ㅄ", "ㄻ", "ㄼ", "ㄿ"])
DIPHTHONG_JUNG = set("ㅑㅒㅕㅖㅘㅙㅚㅛㅝㅞㅟㅠㅢ")


class TooShort(Exception):
    """L < 음절 수: 호출자가 d = None 처리."""


def decompose(ch: str) -> tuple:
    """한글 완성형 음절 -> (초성, 중성, 종성 또는 '')."""
    code = ord(ch) - 0xAC00
    if not 0 <= code < 11172:
        raise ValueError(f"한글 완성형 음절이 아님: {ch!r}")
    return CHO[code // 588], JUNG[(code % 588) // 28], JONG[code % 28]


def hangul_syllables(text: str) -> list:
    text = unicodedata.normalize("NFC", text)
    return [c for c in text if 0xAC00 <= ord(c) <= 0xD7A3]


def split_syllable_frames(onset: str, coda: str, m: int, cfg) -> tuple:
    """음절 프레임 m -> (초성, 중성, 종성) 프레임 수. 초성 ㅇ 은 초성 몫을 중성에 합칩니다."""
    ko = cfg.c5.ko
    if coda:
        on = part(ko.split_coda[0], m)
        co = part(ko.split_coda[2], m)
    else:
        on = part(ko.split_open[0], m)
        co = 0
    if onset == "ㅇ":
        on = 0
    nu = m - on - co
    if nu < 1:
        rem = m
        nu = 1
        rem -= 1
        on = 1 if (onset != "ㅇ" and rem >= 1) else 0
        rem -= on
        co = 1 if (coda and rem >= 1) else 0
        rem -= co
        nu += rem
    return on, nu, co


def build_ko_frames(pron_text: str, L: int, cfg, coords) -> list:
    """발음 변환된 덩어리 문장 + 프레임 수 L -> 프레임 토큰 L 개.

    coords = (en_table, ko_table) 또는 ko_table(dict).
    """
    if not isinstance(L, int) or isinstance(L, bool):
        raise TypeError(f"L 은 정수여야 한다: {L!r}")
    ko_table = coords[1] if isinstance(coords, tuple) else coords
    syl = hangul_syllables(pron_text)
    n = len(syl)
    if n == 0 or L < n:
        raise TooShort(f"L={L} < 음절 수 {n}")
    out: list = []
    for k, ch in enumerate(syl):
        onset, jung, coda = decompose(ch)
        m = rhu((k + 1) * L, n) - rhu(k * L, n)
        on, nu, co = split_syllable_frames(onset, coda, m, cfg)
        if on:
            out.extend([FrameToken("B" if onset in B_ONSET else "N")] * on)
        segs = ko_table[jung]
        if len(segs) >= 2 and nu >= 2:
            g = max(1, part(cfg.c5.ko.glide_ratio, nu))
            gl, nuc = segs[0], segs[-1]
            out.extend([FrameToken("V", gl[0], gl[1])] * g)
            out.extend([FrameToken("V", nuc[0], nuc[1])] * (nu - g))
        else:
            nuc = segs[-1]
            out.extend([FrameToken("V", nuc[0], nuc[1])] * nu)
        if co:
            out.extend([FrameToken("B" if coda in B_CODA else "N")] * co)
    if len(out) != L:
        raise ValueError(f"한국어 시간축 길이 불일치: {len(out)} != L={L}")
    return out
