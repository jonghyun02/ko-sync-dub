"""더빙을 시작하기 전 대화(크롬 사이드 패널).

사용자가 "지금부터 30초, 반말로, action 은 작용으로" 처럼 요구사항을 말하면 에이전트가
  answer : 답하거나 꼭 필요한 것만 되묻는다
  start  : 구간·입모양 여부·번역 요구사항을 정해 더빙을 시작한다
중 하나를 고른다. 시작한 작업은 받기·분리·받아쓰기·번역까지 하고 멈추며(대본 확인), 목소리·입모양은
사용자가 대본을 보고 '만들기'라고 할 때 만든다. 시작 전 대화는 jobs/_intake/<영상 id>/chat.json 에 두었다가,
작업이 시작되면 그 작업의 chat.json 으로 옮긴다.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import chat_agent
from claude_translate import call_claude
from config import CLAUDE_MODEL, JOBS_DIR
from jsonio import read_json, write_json_atomic

INTAKE_DIR = JOBS_DIR / "_intake"
MAX_STYLE_CHARS = 300
DEFAULT_SECONDS = 30
LONG_SECONDS = 10 * 60
PLATFORMS = ("youtube", "shorts", "instagram")

INTAKE_SYSTEM = """당신은 유튜브 영상, 유튜브 쇼츠, 인스타그램 릴스를 한국어로 더빙해 주는 도우미입니다. 더빙을 시작하기 전에 사용자의 요구사항을 받습니다.
입력의 video 는 영상 정보(platform 은 youtube·shorts·instagram 중 하나, title, duration_sec 영상 길이, current_sec 사용자가 보고 있는 위치, is_live)입니다.
previous_jobs 는 이 영상에서 이미 만든 더빙 구간, history 는 지난 대화, message 는 사용자의 새 말입니다.

action 을 하나 고르세요.
- answer: 질문에 답하거나, 꼭 필요한 것만 되물을 때.
- start: 더빙을 시작할 때. start_sec, end_sec, lipsync, style 을 채웁니다.

규칙
1. 구간: "지금부터 N초(분)"은 current_sec 부터 N초입니다. "처음부터"는 0, "끝까지"나 "전체"는 end_sec 를 0 으로 씁니다(0 은 영상 끝까지라는 뜻). "1:20~2:00" 같은 시각은 초로 바꿉니다.
2. 구간을 말하지 않았지만 더빙을 원하면 current_sec 부터 30초로 정하고 start 하되, reply 에 그렇게 정했다고 알려 주세요. 되묻지 마세요. 다만 쇼츠·릴스(platform 이 shorts 나 instagram)이거나 duration_sec 가 90초 이하인 짧은 영상은 처음부터 끝까지(start_sec 0, end_sec 0)로 정합니다.
3. 구간이 10분보다 길면 바로 시작하지 말고, 오래 걸리고 그동안 그래픽카드를 쓴다고 알려 확인을 받으세요(answer). 사용자가 history 에서 그 긴 구간을 해도 괜찮다고 이미 확인했으면 start 하고 long_ok 를 true 로 쓰세요.
4. lipsync: 사용자가 입모양은 빼라, 소리만, 빨리 등으로 말하면 false, 아니면 true.
5. style: 번역에 대한 요구(말투, 분위기, 대상 시청자, 용어를 어떻게 옮길지 등)를 사용자 말 그대로의 뜻을 살려 한 덩어리 지시문으로 300자 안에 씁니다. 요구가 없으면 빈 문자열입니다. 구간이나 입모양 이야기는 넣지 마세요. previous_jobs 에 있는 같은 구간을 다시 요청하면서 번역 요구가 그 작업의 style 과 같은 뜻이면, 새로 쓰지 말고 그 style 을 글자 그대로 쓰세요(다르게 쓰면 대본 전체를 다시 번역합니다).
6. 시작하면 대본이 나올 때까지(영상 받기, 목소리 분리, 받아쓰기, 번역) 진행하고 멈춥니다. 목소리와 입모양은 사용자가 대본을 확인한 뒤에 만든다는 것을 reply 에 짧게 알려 주세요.
7. 라이브 방송(is_live)은 더빙할 수 없다고 answer 로 알려 주세요.
8. reply 는 한국어 존댓말로 2~3문장, 정한 구간을 분:초로 알려 주세요."""

INTAKE_SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {"type": "string"},
        "action": {"type": "string", "enum": ["answer", "start"]},
        "start_sec": {"type": "number"},
        "end_sec": {"type": "number"},
        "lipsync": {"type": "boolean"},
        "style": {"type": "string"},
        "long_ok": {"type": "boolean"},
    },
    "required": ["reply", "action"],
}


def intake_dir(vid: str) -> Path:
    return INTAKE_DIR / vid


def view(vid: str) -> dict[str, Any]:
    d = intake_dir(vid)
    data = read_json(d / chat_agent.CHAT_FILE) or {}
    return {"messages": (data.get("messages") or [])[-chat_agent.VIEW_MESSAGES:], "started": data.get("started")}


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None  # NaN 거르기


def run(vid: str, message: str, ctx: dict, previous_jobs: list[dict]) -> dict:
    """사용자 말 한 번을 처리한다. 돌려주는 값: reply, action, (start 이면) start·end·lipsync·style."""
    duration = _num(ctx.get("duration"))
    current = _num(ctx.get("current_time")) or 0.0
    payload = {
        "video": {"platform": ctx.get("platform") if ctx.get("platform") in PLATFORMS else "youtube",
                  "title": str(ctx.get("title") or "")[:200], "duration_sec": round(duration) if duration else None,
                  "current_sec": round(current), "is_live": bool(ctx.get("is_live"))},
        "previous_jobs": previous_jobs,
        "history": chat_agent._history(chat_agent.read_chat(intake_dir(vid))["messages"][:-1]),
        "message": message,
    }
    data, meta = call_claude(INTAKE_SYSTEM, json.dumps(payload, ensure_ascii=False, indent=1), INTAKE_SCHEMA,
                             model=CLAUDE_MODEL)
    reply = str(data.get("reply") or "").strip() or "알겠어요."
    out: dict[str, Any] = {"reply": reply, "action": "answer", "duration_s": meta.get("duration_s")}
    if data.get("action") != "start" or ctx.get("is_live"):
        return out
    start = _num(data.get("start_sec"))
    start = max(0, int(start if start is not None else current))
    end = _num(data.get("end_sec"))
    end = int(end) if end and end > 0 else None
    if end is None and not duration:  # 길이를 모르면 '끝까지'를 정할 수 없다
        return dict(out, reply="영상 길이를 읽지 못해서 '끝까지'로는 시작할 수 없어요. 끝나는 시각을 말해 주세요(예: 2:30까지).")
    if duration and end is not None and end >= int(duration):
        end = None
    if duration and start >= int(duration):
        return dict(out, reply="말씀하신 시작 위치가 영상 길이를 넘어요. 다른 위치를 말해 주세요.")
    if end is not None and end <= start:
        end = start + DEFAULT_SECONDS
    length = (end if end is not None else int(duration or 0)) - start
    if length > LONG_SECONDS:
        # 서버가 직접 확인한다: 바로 앞 답이 같은 구간의 경고였고 사용자가 괜찮다고 했을 때(long_ok)만 시작
        warned = next((m.get("long_warn") for m in reversed(chat_agent.read_chat(intake_dir(vid))["messages"])
                       if m.get("role") == "agent"), None)
        if not (data.get("long_ok") and warned == {"start": start, "end": end}):
            rng = f"{_mmss(start)}~{_mmss(end) if end is not None else '끝'}"
            return dict(out, long_warn={"start": start, "end": end},
                        reply=f"{rng} 구간은 {length // 60}분이 넘어요. 오래 걸리고 그동안 그래픽카드를 계속 써요. "
                              "그래도 이 구간으로 할까요? 괜찮으면 '괜찮아, 시작해'라고 말해 주세요.")
    out.update(action="start", start=start, end=end, lipsync=bool(data.get("lipsync", True)),
               style=str(data.get("style") or "").strip()[:MAX_STYLE_CHARS])
    return out


def _mmss(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60}:{sec % 60:02d}"


def add_user_message(vid: str, text: str) -> None:
    """사용자 말을 시작 전 대화에 더한다. 시작 기록(started)은 그대로 둔다: 패널은 자기가 보낸 시각보다 뒤의
    started 만 따라가므로 옛 기록에 끌려가지 않고, 같은 영상을 연 다른 창의 기록도 지우지 않는다."""
    chat_agent.append_message(intake_dir(vid), {"role": "user", "text": text, "time": time.time()})


def move_to_job(vid: str, job_dir: Path, started: dict) -> None:
    """시작 전 대화를 작업 대화로 옮기고, 시작 전 대화는 비운다(패널은 started 를 보고 작업으로 넘어감)."""
    with chat_agent.CHAT_LOCK:
        for m in chat_agent.read_chat(intake_dir(vid))["messages"]:
            chat_agent.append_message(job_dir, m)
        write_json_atomic(intake_dir(vid) / chat_agent.CHAT_FILE,
                          {"messages": [], "started": dict(started, time=time.time())})
