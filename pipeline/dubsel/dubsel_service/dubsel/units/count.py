"""계수 함수. 보정과 예측이 반드시 같은 함수를 씁니다.

- syl_ko(text): 한글 완성형 음절(U+AC00~U+D7A3) 수. 공백·문장부호 무시. 아라비아 숫자는 units.digit_syl.
- phon_ko(pron): 발음 변환 결과 음절마다 [초성 != ㅇ] + 중성 단위(단모음 1, 이중모음 2) + [종성 있음].
- count_en(text): CMU 사전 첫 발음. syll = 강세 숫자가 붙은 음소 수, phon = 음소 수. OOV 는 g2p_en.

경고는 선택 인자 warnings(list)에 문자열로 추가합니다("DIGIT_COUNT", "EN_OOV:<word>" 등).
"""
from __future__ import annotations

import functools
import re
import string
from typing import Optional

from ..common import errors
from ..common.config import Config, get_default_config
from .g2p import G2PPort

HANGUL_BASE = 0xAC00
HANGUL_END = 0xD7A3
CHO_NONE = 11  # 초성 ㅇ
# 중성 인덱스(ㅏ0 ㅐ1 ㅑ2 ㅒ3 ㅓ4 ㅔ5 ㅕ6 ㅖ7 ㅗ8 ㅘ9 ㅙ10 ㅚ11 ㅛ12 ㅜ13 ㅝ14 ㅞ15 ㅟ16 ㅠ17 ㅡ18 ㅢ19 ㅣ20)
DIPHTHONG_JUNG = frozenset({2, 3, 6, 7, 9, 10, 11, 12, 14, 15, 16, 17, 19})
_DIGITS = "0123456789"


def is_hangul_syllable(ch: str) -> bool:
    return HANGUL_BASE <= ord(ch) <= HANGUL_END


def decompose(ch: str) -> tuple[int, int, int]:
    """한글 완성형 음절 -> (초성 인덱스, 중성 인덱스, 종성 인덱스(0 = 없음))."""
    code = ord(ch) - HANGUL_BASE
    return code // 588, (code % 588) // 28, code % 28


def _cfg(cfg: Optional[Config]) -> Config:
    return cfg if cfg is not None else get_default_config()


def syl_ko(text: str, cfg: Optional[Config] = None, warnings: Optional[list] = None) -> int:
    """한글 음절 수(+ 숫자 1글자 = units.digit_syl 음절, 경고 DIGIT_COUNT)."""
    c = _cfg(cfg)
    n = 0
    digit_seen = False
    for ch in text:
        if is_hangul_syllable(ch):
            n += 1
        elif ch in _DIGITS:
            n += int(c.units.digit_syl)
            digit_seen = True
    if digit_seen and warnings is not None:
        warnings.append(errors.DIGIT_COUNT)
    return n


def phon_ko(pron: str, cfg: Optional[Config] = None, warnings: Optional[list] = None) -> int:
    """발음 변환된 문자열의 음소 수(+ 숫자 1글자 = units.digit_phon 음소, 경고 DIGIT_COUNT)."""
    c = _cfg(cfg)
    n = 0
    digit_seen = False
    for ch in pron:
        if is_hangul_syllable(ch):
            cho, jung, jong = decompose(ch)
            n += (1 if cho != CHO_NONE else 0) + (2 if jung in DIPHTHONG_JUNG else 1) + (1 if jong else 0)
        elif ch in _DIGITS:
            n += int(c.units.digit_phon)
            digit_seen = True
    if digit_seen and warnings is not None and errors.DIGIT_COUNT not in warnings:
        warnings.append(errors.DIGIT_COUNT)
    return n


def count_ko(text: str, g2p: G2PPort, cfg: Optional[Config] = None, warnings: Optional[list] = None
             ) -> tuple[int, int, str]:
    """(syl, phon, pron). syl 은 원문, phon 은 G2P 발음 기준."""
    pron = g2p.pronounce(text)
    return syl_ko(text, cfg, warnings), phon_ko(pron, cfg, warnings), pron


# ---------------- 영어 ----------------
_PUNCT = string.punctuation.replace("'", "") + "“”‘’—–…"
_ARPA = re.compile(r"^[A-Z]+[0-2]?$")


@functools.lru_cache(maxsize=1)
def _cmu() -> dict:
    import cmudict
    return cmudict.dict()


_g2p_en_state: dict = {}


def _g2p_en(word: str) -> Optional[list[str]]:
    """g2p_en 으로 OOV 발음. 설치/데이터 문제면 None."""
    if "obj" not in _g2p_en_state:
        try:
            from g2p_en import G2p
            _g2p_en_state["obj"] = G2p()
        except Exception as e:  # 설치 안 됨, nltk 데이터 없음 등
            _g2p_en_state["obj"] = None
            _g2p_en_state["error"] = repr(e)
    obj = _g2p_en_state["obj"]
    if obj is None:
        return None
    try:
        phones = [p for p in obj(word) if _ARPA.match(p)]
        return phones or None
    except Exception:
        return None


def _fallback_phones(word: str) -> list[str]:
    """g2p_en 도 쓸 수 없을 때의 글자 기반 추정: 모음 글자 묶음 = 음절, 알파벳 수 = 음소 수."""
    letters = [ch for ch in word if ch.isalpha()]
    groups = re.findall(r"[aeiouy]+", "".join(letters))
    n_syl = max(1, len(groups))
    n_phon = max(n_syl, len(letters))
    phones = ["AH0"] * n_syl + ["T"] * (n_phon - n_syl)
    return phones


def tokenize_en(text: str) -> list[str]:
    """공백 분리 후 앞뒤 문장부호 제거, 소문자, 아포스트로피 유지. 빈 토큰은 버립니다."""
    out = []
    for tok in text.split():
        tok = tok.strip(_PUNCT).lower()
        if tok.strip("'"):
            out.append(tok)
    return out


def en_word_phones(word: str, warnings: Optional[list] = None) -> list[str]:
    """한 단어(소문자·부호 제거 후)의 ARPAbet 음소 목록. CMU 첫 발음, OOV 는 g2p_en, 경고 EN_OOV:<word>.

    사전에 없으면 앞뒤 홑따옴표(인용부호로 쓰인 경우)를 떼고 다시 찾습니다.
    """
    prons = _cmu().get(word)
    if not prons and word.strip("'") != word:
        word = word.strip("'")
        prons = _cmu().get(word)
    if prons:
        return list(prons[0])
    if warnings is not None:
        warnings.append(f"{errors.EN_OOV}:{word}")
    phones = _g2p_en(word)
    if phones is None:
        if warnings is not None and errors.EN_OOV_FALLBACK not in warnings:
            warnings.append(errors.EN_OOV_FALLBACK)
        phones = _fallback_phones(word)
    return phones


def count_phones(phones: list[str]) -> tuple[int, int]:
    """(syll, phon): 강세 숫자가 붙은 음소 수, 전체 음소 수."""
    return sum(1 for p in phones if p[-1:].isdigit()), len(phones)


def count_en(text: str, warnings: Optional[list] = None) -> tuple[int, int]:
    """영어 문장의 (syll, phon)."""
    syll = phon = 0
    for word in tokenize_en(text):
        s, p = count_phones(en_word_phones(word, warnings))
        syll += s
        phon += p
    return syll, phon
