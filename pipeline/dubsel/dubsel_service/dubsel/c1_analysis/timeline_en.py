"""영어 클래스 시간축.

좌표는 PanPhon 으로 생성합니다: o = hi+ -> 0, lo+ -> 2, 그 외 1 / r = round+ -> 1, 그 외 0.
ER 은 설정 c5.en.er_coord 로 직접 지정합니다(IPA 'ɚ' 는 PanPhon 이 빈 결과를 돌려줍니다).
6단계(C5)에서 c5_lip.coords 로 옮길 수 있도록 좌표 생성은 en_vowel_coords / en_glide_coords 로 분리했습니다.
"""
from __future__ import annotations

import functools
import re
from decimal import Decimal

from ..common.rounding import part
from ..common.types import FrameToken

# ARPAbet -> IPA(PanPhon 입력). 이중모음은 (핵모음, 끝 활음).
_MONO_IPA = {"AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "EH": "ɛ", "IH": "ɪ", "IY": "i", "UH": "ʊ",
             "UW": "u", "W": "w", "Y": "j"}
_DIPH_IPA = {"AW": ("a", "ʊ"), "AY": ("a", "ɪ"), "EY": ("e", "ɪ"), "OW": ("o", "ʊ"), "OY": ("ɔ", "ɪ")}
DIPHTHONGS = frozenset(_DIPH_IPA)
GLIDES = frozenset({"W", "Y"})
BILABIALS = frozenset({"P", "B", "M"})
CONSONANTS = frozenset({"P", "B", "M", "T", "D", "K", "G", "F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH",
                        "CH", "JH", "N", "NG", "L", "R"})
SILENCE_LABELS = frozenset({"", "SIL", "SP", "SPN"})

# 영어 좌표표(검증용). 핵모음 좌표, 이중모음의 끝 활음 좌표는 별도.
_EXPECTED_NUCLEUS = {"AA": (2, 0), "AE": (2, 0), "AH": (1, 0), "AO": (1, 1), "AW": (2, 0), "AY": (2, 0),
                     "EH": (1, 0), "ER": (1, 0.5), "EY": (1, 0), "IH": (0, 0), "IY": (0, 0), "OW": (1, 1),
                     "OY": (1, 1), "UH": (0, 1), "UW": (0, 1), "W": (0, 1), "Y": (0, 0)}
_EXPECTED_GLIDE = {"AW": (0, 1), "AY": (0, 0), "EY": (0, 0), "OW": (0, 1), "OY": (0, 0)}


@functools.lru_cache(maxsize=1)
def _table():
    import panphon
    return panphon.FeatureTable()


def _coord(ipa: str) -> tuple[int, float]:
    fts = _table().word_fts(ipa)
    if len(fts) != 1:
        raise ValueError(f"PanPhon 이 {ipa!r} 를 분절 1개로 읽지 못함(결과 {len(fts)}개)")
    f = fts[0]
    o = 0 if f["hi"] == 1 else (2 if f["lo"] == 1 else 1)
    r = 1.0 if f["round"] == 1 else 0.0
    return o, r


def _check(table: dict, expected: dict, what: str) -> None:
    bad = {k: (table.get(k), v) for k, v in expected.items() if table.get(k) != tuple(v)}
    if bad:
        raise ValueError(f"영어 {what} 좌표가 기대표와 다름(PanPhon 생성값, 표): {bad}")


def en_vowel_coords(cfg) -> dict[str, tuple[int, float]]:
    """ARPAbet 모음·활음 -> (o, r)(이중모음은 핵모음 좌표). PanPhon 으로 생성하고 기대표와 다르면 ValueError."""
    t: dict[str, tuple[int, float]] = {}
    for k, ipa in _MONO_IPA.items():
        t[k] = _coord(ipa)
    for k, (nuc, _g) in _DIPH_IPA.items():
        t[k] = _coord(nuc)
    er = cfg.c5.en.er_coord
    t["ER"] = (int(er[0]), float(er[1]))
    t = {k: (int(v[0]), float(v[1])) for k, v in t.items()}
    _check(t, _EXPECTED_NUCLEUS, "핵모음")
    return t


def en_glide_coords(cfg) -> dict[str, tuple[int, float]]:
    """이중모음의 끝 활음 좌표 (AW AY EY OW OY)."""
    t = {k: _coord(g) for k, (_n, g) in _DIPH_IPA.items()}
    t = {k: (int(v[0]), float(v[1])) for k, v in t.items()}
    _check(t, _EXPECTED_GLIDE, "끝 활음")
    return t


def normalize_label(label: str) -> str:
    """강세 숫자를 떼고 대문자로."""
    return re.sub(r"\d+$", "", label.strip()).upper()


def _phone_class(base: str, glide_as_vowel: bool) -> str:
    """'V' | 'B' | 'N' | 'S'."""
    if base in SILENCE_LABELS:
        return "S"
    if base in BILABIALS:
        return "B"
    if base in GLIDES:
        return "V" if glide_as_vowel else "N"
    if base in _EXPECTED_NUCLEUS:
        return "V"
    if base in CONSONANTS:
        return "N"
    return "S"  # 알 수 없는 라벨(예: 비음성 표지)은 조음 정보가 없으므로 S


def build_frames(phones, chunk_start_ms: int, target_ms: int, cfg) -> list[FrameToken]:
    """덩어리 프레임마다의 클래스 토큰 목록(길이 target_ms / frame_ms).

    프레임 f 의 중심 = chunk_start_ms + frame_ms * f + frame_ms // 2. 그 시각을 덮는([start, end)) 음소의 클래스.
    이중모음은 덩어리 안에서 그 음소가 덮는 프레임 수 m 에 대해 끝 e = part(1 - diphthong_ratio, m) 프레임이
    끝 활음 좌표(m = 1 이면 핵모음만).
    """
    frame_ms = int(cfg.frame_ms)
    if target_ms % frame_ms:
        raise ValueError(f"target_ms({target_ms}) 가 frame_ms({frame_ms}) 의 배수가 아님")
    nf = target_ms // frame_ms
    glide_as_vowel = bool(cfg.c5.en.glide_as_vowel)
    nuc, glide = en_vowel_coords(cfg), en_glide_coords(cfg)
    ratio = Decimal(str(cfg.c5.en.diphthong_ratio))
    ph = [(normalize_label(lab), int(s), int(e)) for lab, s, e in sorted(phones, key=lambda x: (x[1], x[2]))
          if int(e) > int(s)]

    cover: list = [None] * nf  # 프레임 -> 음소 인덱스
    pi = 0
    for f in range(nf):
        c = chunk_start_ms + frame_ms * f + frame_ms // 2
        while pi < len(ph) and ph[pi][2] <= c:
            pi += 1
        # 겹치는 음소가 있어도 시작 시각이 가장 늦은 것을 쓰지 않도록, 현재 후보부터 c 를 덮는 첫 음소
        k = pi
        while k < len(ph) and ph[k][1] <= c:
            if c < ph[k][2]:
                cover[f] = k
                break
            k += 1

    m_of: dict[int, int] = {}
    for k in cover:
        if k is not None:
            m_of[k] = m_of.get(k, 0) + 1
    rank: dict[int, int] = {}
    out: list[FrameToken] = []
    for f in range(nf):
        k = cover[f]
        if k is None:
            out.append(FrameToken("S"))
            continue
        base = ph[k][0]
        cls = _phone_class(base, glide_as_vowel)
        if cls != "V":
            out.append(FrameToken(cls))
            continue
        j = rank.get(k, 0)
        rank[k] = j + 1
        o, r = nuc[base]
        if base in DIPHTHONGS:
            m = m_of[k]
            e = part(Decimal(1) - ratio, m) if m > 1 else 0
            if j >= m - e:
                o, r = glide[base]
        out.append(FrameToken("V", int(o), float(r)))
    return out


def encode_frames(tokens: list[FrameToken]) -> list[tuple[FrameToken, int]]:
    """토큰 목록 -> 구간 길이 부호화 [(FrameToken, n_frames)]."""
    out: list[tuple[FrameToken, int]] = []
    for t in tokens:
        if out and out[-1][0] == t:
            out[-1] = (t, out[-1][1] + 1)
        else:
            out.append((t, 1))
    return out
