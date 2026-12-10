"""대본 길이 맞추기: 사용자는 뜻·말투만 고치고, 음절 수는 시스템이 맞춘다.

성우(TTS)는 그 줄 자리(allowed_duration_sec) 안에 말해야 하므로 줄마다 알맞은 음절 수(target_ko_syllables)가 있다.
사용자에게 글자 수를 세게 하지 않고, 대화로 고친 줄이 target 에서 벗어나면 LLM 이 고친 뜻·말투를 지키며
target 쪽으로 다시 쓴다(길면 줄이고 짧으면 늘림). 판정은 규칙(코드)이 하고, LLM 은 다시 쓰기에만 쓴다.
한 번 맞춘 뒤에도 벗어나면 더 가까운 쪽을 남기고 그 줄을 알려 준다(억지로 끼워 맞추다 뜻이 깨지지 않게).
"""

from __future__ import annotations

import json
import math
from typing import Callable

LOW, HIGH = 0.75, 1.0       # target 대비 이 안이면 맞음. 위쪽은 1.0: 넘기면 말이 빨라져 립싱크가 깨지므로 짧은 쪽만 허용
FIT_SYSTEM = """당신은 한국어 더빙 대사를 다듬는 작가입니다. 사용자가 뜻과 말투를 정해 고친 대사를, 성우가 그 줄 시간 안에
자연스럽게 말할 수 있는 길이로 맞춥니다.
줄마다 user_request(사용자가 이번에 한 말)와 before_edit(고치기 전 대사)가 함께 옵니다. before_edit 과 ko 를 견주면
사용자 요청으로 무엇이 바뀌었는지 알 수 있습니다.
규칙
1. 지금 대사(ko)에 담긴 뜻, 말투(존댓말·반말·감정), 용어와 고유명사는 그대로 지킵니다. user_request 가 바라는 것과
   before_edit 에서 ko 로 바뀐 부분이 가장 중요하므로 그 부분은 남깁니다.
2. 음절 수(공백·문장부호를 뺀 한글 글자 수)를 min_syllables 이상 max_syllables 이하로 씁니다.
3. 길면 바뀌지 않은 부분의 덜 중요한 꾸밈말, 반복, 군말부터 뺍니다. 짧으면 원문(en)에 있는 뜻을 더 살리거나 말끝을
   자연스럽게 늘립니다. 원문에 없는 내용을 지어내지 않습니다.
4. 앞뒤 줄(context)과 자연스럽게 이어지게 씁니다."""
FIT_SCHEMA = {
    "type": "object",
    "properties": {"lines": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "integer"}, "ko": {"type": "string"}},
        "required": ["id", "ko"], "additionalProperties": False}}},
    "required": ["lines"], "additionalProperties": False,
}

Fitter = Callable[[list[dict]], dict[int, str]]


def syllables(text: str) -> int:
    """대본 화면·번역 재순위와 같은 셈(영어 약어·숫자는 읽는 음절로)."""
    from pipeline.translate import count_ko_syllables

    return count_ko_syllables(text or "")


def window(target: int | None) -> tuple[int, int] | None:
    """알맞은 음절 수 범위(양 끝 포함). 대본 검사(chat_agent._verdict)와 길이 맞춤이 같이 쓰는 유일한 기준."""
    if not target:
        return None
    return max(1, math.floor(target * LOW + 0.5)), max(1, math.floor(target * HIGH + 0.5))


def off_target(seg: dict) -> bool:
    w = window(seg.get("target_ko_syllables"))
    return bool(w) and not (w[0] <= syllables(seg.get("translated_ko", "")) <= w[1])


def _distance(text: str, target: int) -> int:
    return abs(syllables(text) - target)


def make_llm_fitter(title: str = "") -> Fitter:
    """줄 목록({id, en, ko, before, request, min, max, context})을 받아 {id: 맞춘 대사} 를 돌려주는 함수."""
    import llm

    def fit(lines: list[dict]) -> dict[int, str]:
        rows = [{"id": x["id"], "en": x["en"], "ko": x["ko"], "syllables": syllables(x["ko"]),
                 "before_edit": x.get("before", ""), "user_request": x.get("request", ""),
                 "min_syllables": x["min"], "max_syllables": x["max"], "context": x["context"]} for x in lines]
        user = (f"영상 제목: {title}\n" if title else "") + json.dumps({"lines": rows}, ensure_ascii=False, indent=1)
        data, _meta = llm.structured(FIT_SYSTEM, user, FIT_SCHEMA, purpose="length_fit")
        return {int(x["id"]): str(x["ko"]).strip() for x in data.get("lines") or [] if "id" in x and x.get("ko")}

    return fit


def fit_lines(script: list[dict], ids: list[int], fitter: Fitter, before: dict[int, str] | None = None,
              request: str = "") -> dict:
    """script 에서 ids 줄 중 target 을 벗어난 줄만 맞춘다(script 를 그 자리에서 고침).
    before 는 {줄 id: 사용자가 고치기 전 대사}, request 는 사용자가 이번에 한 말. 다시 쓰는 LLM 이 무엇을 왜 고쳤는지
    알아야 고친 부분을 깎지 않으므로 같이 넘긴다.
    돌려주는 것: {"fitted": [{id, before, after}], "still_off": [id...]} (before 는 사용자가 고친 대사)."""
    idx = {s["segment_id"]: k for k, s in enumerate(script)}
    todo = [script[idx[i]] for i in ids if i in idx and off_target(script[idx[i]])]
    if not todo:
        return {"fitted": [], "still_off": []}
    lines = []
    for s in todo:
        k = idx[s["segment_id"]]
        lo, hi = window(s["target_ko_syllables"])
        ctx = [script[j].get("translated_ko", "") for j in (k - 1, k + 1) if 0 <= j < len(script)]
        lines.append({"id": s["segment_id"], "en": s.get("source_en", ""), "ko": s.get("translated_ko", ""),
                      "before": (before or {}).get(s["segment_id"], ""), "request": request,
                      "min": lo, "max": hi, "context": ctx})
    try:
        out = fitter(lines)
    except Exception as e:  # 맞추기는 덧붙이는 일이라 실패해도 사용자가 고친 대사는 그대로 둔다
        return {"fitted": [], "still_off": [s["segment_id"] for s in todo], "error": str(e)[:200]}
    fitted, still = [], []
    for s in todo:
        sid, before = s["segment_id"], s.get("translated_ko", "")
        after = out.get(sid, "")
        target = int(s["target_ko_syllables"])
        if after and after != before and _distance(after, target) < _distance(before, target):
            s["translated_ko"] = after
            s["actual_ko_syllables"] = syllables(after)
            fitted.append({"id": sid, "before": before, "after": after})
        if off_target(s):
            still.append(sid)
    return {"fitted": fitted, "still_off": still}
