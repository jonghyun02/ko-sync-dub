"""사이드 패널 대화 기록과 대본 보기(LLM 없음).

대화 기록은 작업 폴더(또는 시작 전 대화 폴더 jobs/_intake/<영상 id>)의 chat.json 에 둔다.
대본 단계는 사용자가 보고 확인만 한다: 번역이 낸 대본을 그대로 보여 주고, '이대로 만들기'로 목소리부터 만든다.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from jsonio import read_json, write_json_atomic

CHAT_FILE = "chat.json"
VIEW_MESSAGES = 60       # 패널에 보내는 최근 대화 수
MAX_STORED_MESSAGES = 500
MAX_MESSAGE_CHARS = 1000
CHAT_LOCK = threading.RLock()    # 대화 파일 읽고-더하고-쓰기를 스레드끼리 겹치지 않게(알림·옮기기·대화가 동시에 올 수 있음)


def read_chat(job_dir: Path) -> dict:
    d = read_json(job_dir / CHAT_FILE)
    return d if isinstance(d, dict) and isinstance(d.get("messages"), list) else {"messages": []}


def append_message(job_dir: Path, msg: dict) -> None:
    """대화에 한 줄 더한다."""
    append_messages(job_dir, [msg])


def append_messages(job_dir: Path, msgs: list[dict]) -> None:
    """대화에 여러 줄을 한 번에 더한다."""
    if not msgs:
        return
    with CHAT_LOCK:
        job_dir.mkdir(parents=True, exist_ok=True)  # 시작 전 대화 폴더(_intake/영상)는 처음 말할 때 만든다
        chat = read_chat(job_dir)
        chat["messages"].extend(msgs)
        if len(chat["messages"]) > MAX_STORED_MESSAGES:
            chat["messages"] = chat["messages"][-MAX_STORED_MESSAGES:]
        write_json_atomic(job_dir / CHAT_FILE, chat)


def load_script(job_dir: Path) -> list[dict] | None:
    d = read_json(job_dir / "work" / "manifest_translate.json")
    return d.get("segments") if d else None


def _rendered_lines(job_dir: Path) -> dict[int, str]:
    """마지막으로 소리를 만든 대사(목소리 합성 단계가 완료된 경우에만 유효)."""
    st = read_json(job_dir / "state.json") or {}
    if "tts" not in (st.get("done") or []):
        return {}
    d = read_json(job_dir / "work" / "manifest_tts.json") or {}
    return {s["segment_id"]: s.get("translated_ko", "") for s in d.get("segments") or []}


def script_ready(job_dir: Path) -> bool:
    """번역 단계가 끝난 대본인지."""
    st = read_json(job_dir / "state.json") or {}
    return "translate" in (st.get("done") or []) and (job_dir / "work" / "manifest_translate.json").is_file()


def script_changed_since_tts(job_dir: Path) -> bool:
    """대본이 마지막으로 목소리를 만든 뒤 바뀌었는지(다시 번역함, 줄 수 변경, 목소리를 만든 적이 없으면 True)."""
    rendered = _rendered_lines(job_dir)
    script = load_script(job_dir) or []
    return (
        not rendered
        or len(rendered) != len(script)
        or any(rendered.get(s["segment_id"]) != s.get("translated_ko", "") for s in script)
    )


def view(job_dir: Path, result_exists: bool) -> dict:
    """사이드 패널에 보여 줄 대본·대화."""
    job = read_json(job_dir / "job.json") or {}
    st = read_json(job_dir / "state.json") or {}
    ready = script_ready(job_dir)
    script = load_script(job_dir) if ready else None
    out: dict[str, Any] = {"messages": read_chat(job_dir)["messages"][-VIEW_MESSAGES:], "title": st.get("title", ""),
                           "start": job.get("start", 0), "end": job.get("end"),
                           "script": None, "ready": ready}
    if script is None:
        return out
    from pipeline.translate import count_ko_syllables

    rendered = _rendered_lines(job_dir)
    out["rendered"] = bool(rendered)  # 이 대본 계열로 목소리를 만든 적이 있는지
    start = float(job.get("start") or 0)
    lines = []
    for s in script:
        ko = s.get("translated_ko", "")
        lines.append({
            "n": s["segment_id"], "t": round(start + float(s.get("start_sec") or 0), 2),
            "end": round(start + float(s.get("end_sec") or 0), 2), "en": s.get("source_en", ""), "ko": ko,
            "syllables": count_ko_syllables(ko), "target": s.get("target_ko_syllables"),
            "pending": rendered.get(s["segment_id"]) != ko,  # 대본은 바뀌었는데 아직 소리를 안 만듦
        })
    out["script"] = lines
    out["script_dirty"] = (not result_exists) or any(line["pending"] for line in lines)
    return out
