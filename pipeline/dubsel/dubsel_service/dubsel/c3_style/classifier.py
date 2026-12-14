"""C3 말투 판정과 게이트."""
from __future__ import annotations

import re
import unicodedata
from typing import Optional

from ..common.types import GateResult
from .morph import MorphPort, get_default_morph
from .rules import load_rules

UNKNOWN = "UNKNOWN"
HONORIFIC = ("HASIPSHO", "HAEYO")
_HANGUL = re.compile(r"[ᄀ-ᇿ㄰-㆏가-힣]")
_rules_cache: Optional[list] = None


def _morph(morph) -> MorphPort:
    return morph if morph is not None else get_default_morph()


def _rules(rules, cfg=None) -> list:
    global _rules_cache
    if rules is not None:
        return rules
    if cfg is not None:
        try:
            return load_rules(cfg.c3.rules_path)
        except (AttributeError, KeyError):
            pass
    if _rules_cache is None:
        _rules_cache = load_rules()
    return _rules_cache


def _strip_tail(s: str) -> str:
    """문장 끝의 문장부호·공백·기호 제거."""
    s = s.rstrip()
    while s and unicodedata.category(s[-1])[0] in ("P", "S", "Z", "C"):
        s = s[:-1].rstrip()
    return s


def _match(s: str, rules) -> tuple[Optional[str], Optional[str]]:
    for suf, level in rules:
        if s.endswith(suf):
            return level, suf
    return None, None


def classify_sentence(sent: str, morph=None, rules=None):
    """-> (level | "UNKNOWN", matched_suffix | None, source: "ef" | "string")."""
    if not isinstance(sent, str) or not sent.strip():
        return UNKNOWN, None, "string"
    rules = _rules(rules)
    ef = _morph(morph).last_ef(sent)
    if ef:
        level, suf = _match(ef, rules)
        return (level or UNKNOWN), suf, "ef"
    tail = _strip_tail(sent)
    if not _HANGUL.search(tail):
        return UNKNOWN, None, "string"
    level, suf = _match(tail, rules)
    return (level or UNKNOWN), suf, "string"


def _multi(cfg) -> str:
    try:
        return cfg.c3.multi
    except (AttributeError, KeyError):
        return "last"


def _unknown_mode(cfg) -> str:
    try:
        return cfg.c3.unknown
    except (AttributeError, KeyError):
        return "pass_warn"


def classify(text: str, morph=None, rules=None, cfg=None):
    """-> (대표 등급, per_sentence 목록). cfg.c3.multi 규칙 적용.

    per_sentence 항목: {"sentence", "level", "suffix", "source"}
    """
    if not isinstance(text, str) or not text.strip():
        return UNKNOWN, []
    m = _morph(morph)
    rules = _rules(rules, cfg)
    per = []
    for s in m.sentences(text):
        level, suf, src = classify_sentence(s, m, rules)
        per.append({"sentence": s, "level": level, "suffix": suf, "source": src})
    if not per:
        return UNKNOWN, []
    if _multi(cfg) == "all_determinable":
        det = [p["level"] for p in per if p["level"] != UNKNOWN]
        rep = det[-1] if det else UNKNOWN
    else:
        rep = per[-1]["level"]
    return rep, per


def resolve_target(style_from_04: Optional[str], one_best: str, morph=None, rules=None, cfg=None):
    """-> (target | None, source: "given" | "derived" | "unknown")."""
    if style_from_04:
        return style_from_04, "given"
    level, _per = classify(one_best, morph, rules, cfg)
    if level != UNKNOWN:
        return level, "derived"
    return None, "unknown"


def _is_honorific_ending(text: str) -> bool:
    t = _strip_tail(text)
    return t.endswith("요") or t.endswith(("니다", "니까"))


def style_gate(cand_text: str, target: Optional[str], cfg, morph=None, rules=None) -> GateResult:
    """target 이 None 이면 passed=True, reason "TARGET_UNKNOWN"."""
    if target is None:
        return GateResult("style", True, None, None, "TARGET_UNKNOWN")
    level, per = classify(cand_text, morph, rules, cfg)
    multi = _multi(cfg)
    unknown = _unknown_mode(cfg)
    det = [p["level"] for p in per if p["level"] != UNKNOWN]

    if multi == "all_determinable":
        if det:
            bad = [p for p in per if p["level"] != UNKNOWN and p["level"] != target]
            if bad:
                return GateResult("style", False, level, target,
                                  f"STYLE_MISMATCH(all_determinable): {bad[0]['sentence']!r}={bad[0]['level']}")
            return GateResult("style", True, level, target, "")
    elif level != UNKNOWN:
        if level == target:
            mism = [p for p in per[:-1] if p["level"] != UNKNOWN and p["level"] != target]
            return GateResult("style", True, level, target, "STYLE_MULTI_WARN" if mism else "")
        return GateResult("style", False, level, target, f"STYLE_MISMATCH: {level}")

    # 판정 불가(UNKNOWN)
    if unknown == "reject":
        return GateResult("style", False, UNKNOWN, target, "STYLE_UNKNOWN_REJECT")
    if unknown == "two_group":
        cand_honorific = _is_honorific_ending(cand_text)
        if cand_honorific == (target in HONORIFIC):
            return GateResult("style", True, UNKNOWN, target, "STYLE_UNKNOWN_TWO_GROUP_OK")
        return GateResult("style", False, UNKNOWN, target,
                          f"STYLE_TWO_GROUP_MISMATCH: 후보={'존대' if cand_honorific else '반말'}, "
                          f"목표={'존대' if target in HONORIFIC else '반말'}")
    return GateResult("style", True, UNKNOWN, target, "STYLE_UNKNOWN")
