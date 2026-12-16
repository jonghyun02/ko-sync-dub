"""입모양 좌표표. PanPhon 으로 생성하고 기대표와 다르면 오류.

o = hi+ -> 0, lo+ -> 2, 그 외 1 / r = round+ -> 1, 그 외 0.
표의 값: 키 -> 분절 좌표 튜플. 영어 이중모음은 (핵모음, 끝 활음), 한국어 이중모음은 (활음, 핵모음) 순서.
"""
from __future__ import annotations

from ..common.errors import DubselError

# ARPAbet -> IPA. ER 은 PanPhon 이 'ɚ','ɝ' 에 빈 결과를 돌려주므로 IPA 로 쓰지 않습니다.
EN_IPA: dict = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ",
    "EY": "eɪ", "IH": "ɪ", "IY": "i", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "u",
    "W": "w", "Y": "j",
}
EN_DIPHTHONGS = ("AW", "AY", "EY", "OW", "OY")

# 한국어 중성 21개 -> IPA. 값이 (IPA, 기대 분절 수)
KO_IPA: dict = {
    "ㅏ": ("a", 1), "ㅐ": ("ɛ", 1), "ㅑ": ("ja", 2), "ㅒ": ("jɛ", 2), "ㅓ": ("ʌ", 1), "ㅔ": ("e", 1),
    "ㅕ": ("jʌ", 2), "ㅖ": ("je", 2), "ㅗ": ("o", 1), "ㅘ": ("wa", 2), "ㅙ": ("wɛ", 2), "ㅚ": ("we", 2),
    "ㅛ": ("jo", 2), "ㅜ": ("u", 1), "ㅝ": ("wʌ", 2), "ㅞ": ("we", 2), "ㅟ": ("wi", 2), "ㅠ": ("ju", 2),
    "ㅡ": ("ɯ", 1), "ㅢ": ("ɰi", 2), "ㅣ": ("i", 1),
}

# 기대표 (생성 결과 검증용)
EXPECTED_EN: dict = {
    "AA": ((2, 0),), "AE": ((2, 0),), "AH": ((1, 0),), "AO": ((1, 1),),
    "AW": ((2, 0), (0, 1)), "AY": ((2, 0), (0, 0)), "EH": ((1, 0),), "ER": ((1, 0.5),),
    "EY": ((1, 0), (0, 0)), "IH": ((0, 0),), "IY": ((0, 0),),
    "OW": ((1, 1), (0, 1)), "OY": ((1, 1), (0, 0)), "UH": ((0, 1),), "UW": ((0, 1),),
    "W": ((0, 1),), "Y": ((0, 0),),
}
EXPECTED_KO: dict = {
    "ㅏ": ((2, 0),), "ㅐ": ((1, 0),), "ㅓ": ((1, 0),), "ㅔ": ((1, 0),), "ㅗ": ((1, 1),),
    "ㅜ": ((0, 1),), "ㅡ": ((0, 0),), "ㅣ": ((0, 0),),
    "ㅑ": ((0, 0), (2, 0)), "ㅒ": ((0, 0), (1, 0)), "ㅕ": ((0, 0), (1, 0)), "ㅖ": ((0, 0), (1, 0)),
    "ㅛ": ((0, 0), (1, 1)), "ㅠ": ((0, 0), (0, 1)),
    "ㅘ": ((0, 1), (2, 0)), "ㅙ": ((0, 1), (1, 0)), "ㅚ": ((0, 1), (1, 0)), "ㅝ": ((0, 1), (1, 0)),
    "ㅞ": ((0, 1), (1, 0)), "ㅟ": ((0, 1), (0, 0)), "ㅢ": ((0, 0), (0, 0)),
}

_FT = None


def _feature_table():
    global _FT
    if _FT is None:
        import panphon
        _FT = panphon.FeatureTable()
    return _FT


def ipa_to_coords(ipa: str, expected_segments: int) -> tuple:
    """IPA 문자열 -> ((o, r), ...). 빈 결과·분절 수 불일치는 즉시 오류."""
    segs = _feature_table().word_fts(ipa)
    if not segs:
        raise DubselError(f"PanPhon 이 빈 결과를 돌려줌: ipa={ipa!r} (표기 선택 확인 필요)", code="PANPHON_EMPTY")
    if len(segs) != expected_segments:
        raise DubselError(f"PanPhon 분절 수 불일치: ipa={ipa!r} 기대 {expected_segments} 실제 {len(segs)}",
                          code="PANPHON_SEGMENTS")
    out = []
    for s in segs:
        o = 0 if s["hi"] == 1 else (2 if s["lo"] == 1 else 1)
        r = 1 if s["round"] == 1 else 0
        out.append((o, r))
    return tuple(out)


def _same(a: tuple, b: tuple) -> bool:
    return len(a) == len(b) and all(x[0] == y[0] and float(x[1]) == float(y[1]) for x, y in zip(a, b))


def build_coord_tables(cfg) -> tuple:
    """-> (en_table, ko_table). 값은 분절 좌표 튜플. 기대표와 다르면 오류.

    en_table: ARPAbet 모음·활음(W, Y 포함) -> ((o, r), ...). ER 은 c5.en.er_coord.
    ko_table: 중성 자모 -> ((o, r), ...)  (이중모음은 (활음, 핵모음))
    """
    er = tuple(cfg.c5.en.er_coord)
    if len(er) != 2:
        raise DubselError(f"c5.en.er_coord 는 [o, r] 이어야 함: {er!r}", code="CONFIG_VALUE")
    en: dict = {}
    for arpa, ipa in EN_IPA.items():
        en[arpa] = ipa_to_coords(ipa, 2 if arpa in EN_DIPHTHONGS else 1)
    en["ER"] = ((er[0], er[1]),)
    ko: dict = {}
    for jung, (ipa, n) in KO_IPA.items():
        ko[jung] = ipa_to_coords(ipa, n)
    for name, got, exp in (("영어", en, EXPECTED_EN), ("한국어", ko, EXPECTED_KO)):
        if set(got) != set(exp):
            raise DubselError(f"{name} 좌표표 키 불일치: {sorted(set(got) ^ set(exp))}", code="COORD_MISMATCH")
        for k, v in got.items():
            if not _same(v, exp[k]):
                raise DubselError(f"{name} 좌표표가 기대표와 다름: {k} 생성 {v} 기대 {exp[k]}",
                                  code="COORD_MISMATCH")
    return en, ko
