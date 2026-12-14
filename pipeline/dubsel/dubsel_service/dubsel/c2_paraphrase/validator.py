"""C2 응답 검증."""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Optional

from ..common import errors
from ..common.types import Candidate

FORMAT_ERROR = "FORMAT_ERROR"
_TAG_RE = re.compile(r"<[^<>]*>")
_DIGIT_RE = re.compile(r"[0-9]")
_FENCE_RE = re.compile(r"^\s*```[a-zA-Z]*\s*|\s*```\s*$")


def _norm(s: str) -> str:
    """공백 정리 + NFC."""
    return " ".join(unicodedata.normalize("NFC", s).split())


def _squash(s: str) -> str:
    """공백만 다른 문장을 같게 보기 위한 키."""
    return "".join(s.split())


def parse_raw(raw: str) -> Optional[list]:
    """원문 응답 -> 후보 항목 목록(문자열 아닌 항목 포함). JSON 이 아니거나 candidates 가 없으면 None."""
    if not isinstance(raw, str):
        return None
    text = _FENCE_RE.sub("", raw.strip()) if raw.strip().startswith("```") else raw.strip()
    obj = None
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start:end + 1])
            except (ValueError, TypeError):
                obj = None
    if isinstance(obj, dict):
        obj = obj.get("candidates")
    if isinstance(obj, list):
        return obj
    return None


def validate(raw: str, one_best: str, cfg, *, start_id: int = 1, origin: str = "llm", round: int = 0,  # noqa: A002
             include_one_best: bool = True):
    """-> (candidates, dropped, warnings).

    순서: JSON 파싱 -> 공백 정리·NFC -> 태그·" / " 제거(TAG_REMOVED) -> 빈 문장 -> 숫자(NUMERAL) ->
    1-best 중복(DUP_ONEBEST) -> 후보 간 중복(DUP) -> 앞에서부터 최대 n_candidates 개(초과분 OVER_LIMIT).
    candidates: Candidate 목록. include_one_best 이면 cand_id 0 = 1-best 가 항상 맨 앞.
    파싱에 실패하면 후보 없이 1-best 만, 경고 FORMAT_ERROR.
    """
    n_max = int(cfg.c2.n_candidates)
    one_best_n = _norm(one_best)
    out: list[Candidate] = []
    if include_one_best:
        out.append(Candidate(cand_id=0, text=one_best_n, origin="one_best", round=0))
    dropped: list[dict] = []
    warns: list[str] = []

    items = parse_raw(raw)
    if items is None:
        warns.append(FORMAT_ERROR)
        return out, dropped, warns

    seen = {_squash(one_best_n)}
    next_id = start_id
    kept = 0
    tag_warned = False
    for item in items:
        if not isinstance(item, str):
            dropped.append({"text": str(item), "reason": "NOT_STRING"})
            continue
        text = _norm(item)
        cleaned = _TAG_RE.sub(" ", text)
        cleaned = cleaned.replace(" / ", " ")
        cleaned = _norm(cleaned)
        if cleaned != text and not tag_warned:
            warns.append(errors.TAG_REMOVED)
            tag_warned = True
        text = cleaned
        if not text:
            dropped.append({"text": item, "reason": "EMPTY"})
            continue
        if _DIGIT_RE.search(text):
            dropped.append({"text": text, "reason": errors.NUMERAL})
            continue
        key = _squash(text)
        if key == _squash(one_best_n):
            dropped.append({"text": text, "reason": "DUP_ONEBEST"})
            continue
        if key in seen:
            dropped.append({"text": text, "reason": "DUP"})
            continue
        if kept >= n_max:
            dropped.append({"text": text, "reason": "OVER_LIMIT"})
            continue
        seen.add(key)
        out.append(Candidate(cand_id=next_id, text=text, origin=origin, round=round))
        next_id += 1
        kept += 1
    return out, dropped, warns
