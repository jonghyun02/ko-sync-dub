"""대본 대화 에이전트(크롬 사이드 패널).

사용자가 대본을 보면서 말하면("3번 줄 더 짧게", "action 은 작용으로", "전체를 반말로") 에이전트가
  answer  : 답만 한다(대본 그대로)
  edit    : 몇 줄을 직접 고친다(용어표도 고침)
  restyle : 새 지침을 정하고, 스타일 에이전트의 번역·점검으로 전체를 다시 쓴다
  undo    : 저장해 둔 바꾸기 전 상태로 한 단계 되돌린다
  make    : 대본이 됐다고 하면 목소리·입모양을 만든다(서버가 '만들기'를 차례에 넣음)
중 하나를 고른다. 대본(work/manifest_translate.json)만 바꾸고, 소리·입모양은 make(또는 패널 버튼) 때
목소리 합성 단계부터 만든다. 대화 기록은 작업 폴더의 chat.json.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from config import CLAUDE_MODEL, DUBPIPE_DIR

if str(DUBPIPE_DIR) not in sys.path:
    sys.path.insert(0, str(DUBPIPE_DIR))

import style_agent  # noqa: E402
from claude_translate import call_claude  # noqa: E402
from jsonio import read_json, write_json_atomic  # noqa: E402

CHAT_FILE = "chat.json"
SNAP_DIR = "chat_snap"   # 대본을 바꾸기 전 상태(되돌리기용), 작업 폴더/work 아래
MAX_SNAPS = 30
VIEW_MESSAGES = 60       # 패널에 보내는 최근 대화 수
MAX_STORED_CHANGES = 120
MAX_MESSAGE_CHARS = 1000
MAX_SCRIPT_LINES = 400
HISTORY_MESSAGES = 12
_RERANK_LOCK = threading.Lock()  # dubpipe 번역 함수를 바꿔 끼우는 것은 한 번에 하나만
CHAT_LOCK = threading.RLock()    # 대화 파일 읽고-더하고-쓰기를 스레드끼리 겹치지 않게(알림·옮기기·대화가 동시에 올 수 있음)

CHAT_SYSTEM = """당신은 영어 영상의 한국어 더빙 대본을 사용자와 대화하며 다듬는 더빙 감독입니다.
입력의 script 는 줄마다 n(줄 번호), en(원문), ko(지금 대사), seconds(그 줄 시간), target_syllables(알맞은 음절 수), syllables(지금 음절 수)입니다.
guide 는 지금 지침과 용어표(없을 수 있음), history 는 지난 대화, message 는 사용자의 새 말입니다.
dub_state 는 소리 상태입니다: script(대본만 나왔고 아직 목소리를 만들지 않음), done(만든 더빙이 있음), error·canceled(만들다 멈춤), new(이 설정으로는 아직 안 만듦). pending_lines 는 고쳤지만 아직 소리에 반영되지 않은 줄 수입니다.

action 을 하나 고르세요.
- answer: 질문에 답하거나, 요청이 애매해 되묻거나, 바꿀 것이 없을 때. 대본은 그대로 둡니다.
- edit: 몇 줄만 고칠 때. edits 에 고칠 줄의 n 을 id 로, 새 대사 전체를 ko 로 씁니다. 용어를 바꾸라는 요청이면 그 용어가 나오는 줄을 모두 고치고 glossary 에도 넣으세요.
- restyle: 영상 전체의 말투, 분위기, 번역 방식을 바꿀 때. guide 에 새 지침(summary 한 문장, speech_level, rules 3~6개)을 쓰고, glossary 에 지금 용어표에서 유지하거나 바꿀 용어를 모두 쓰세요. 대사는 시스템이 지침대로 다시 번역하고 점검하므로 edits 는 비우세요.
- undo: 사용자가 방금(또는 앞서) 바꾼 것을 되돌려 달라고 할 때. 시스템이 저장해 둔 바꾸기 전 대본과 지침으로 한 단계 되돌립니다. edits 는 비우세요.
- make: 사용자가 대본이 괜찮으니 더빙(목소리, 입모양)을 만들라고 할 때(예: 이대로 만들어, 좋아 진행해, 반영해 줘). 대본은 바꾸지 않습니다. reply 에는 지금 설정(lipsync 가 true 면 입모양까지, false 면 소리만)으로 만들기 시작한다고 알려 주고, 설정을 바꾸려면 패널 아래 '입모양까지' 체크 상자를 바꾼 뒤 다시 말해 달라고 짧게 덧붙이세요. 지금 대본으로 만든 더빙이 이미 있으면(dub_state 가 done 이고 pending_lines 가 0) answer 로 알려 주세요.

규칙
1. 성우가 그 줄 시간 안에 말해야 하므로 고친 대사는 target_syllables 에 가깝게 쓰세요. 사용자가 더 짧게 또는 길게를 원하면 따르되, target 의 절반보다 짧거나 1.5배보다 길어지면 reply 에 알려 주세요.
2. 요청받은 줄 말고는 바꾸지 마세요. 원문 한 문장이 여러 줄에 걸쳐 있으면 옆 줄과 자연스럽게 이어지게 하세요.
3. 원문 뜻을 지키세요. 사용자가 일부러 바꾸라고 한 것은 따르세요.
4. 사용자가 바꾸라고 하지 않는 한 지침의 말투와 용어표를 지키세요.
5. reply 는 사용자에게 하는 짧은 한국어 답입니다. 무엇을 바꿨는지 줄 번호와 함께 말하되, 고친 대사 전문은 되풀이하지 마세요(화면에 따로 보입니다).
6. 직전 변경 전체를 되돌려 달라고 하면 옛 대사를 옮겨 쓰지 말고 undo 를 고르세요(시스템이 대본·지침을 그대로 복원). 특정 줄만 예전처럼 해 달라고 하면 undo 가 아니라 edit 로 그 줄만 고치고, 그 줄의 previous_ko(직전 변경 전 대사)가 있으면 그것을 쓰세요. 되돌릴 것이 없으면(can_undo 가 false) answer 로 알려 주세요.
7. script 에 없는 줄 번호는 고칠 수 없습니다. 대본이 길어 일부만 보이면(script_truncated) 그렇게 알려 주세요.
8. 고치는 요청과 만들라는 요청이 한 말에 같이 오면 먼저 edit 로 고치고, reply 에서 고친 대본을 확인한 뒤 만들어 달라고 말해 달라고 안내하세요."""

CHAT_SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {"type": "string"},
        "action": {"type": "string", "enum": ["answer", "edit", "restyle", "undo", "make"]},
        "edits": {
            "type": "array",
            "items": {"type": "object", "properties": {"id": {"type": "integer"}, "ko": {"type": "string"}},
                      "required": ["id", "ko"]},
        },
        "glossary": {
            "type": "array",
            "items": {"type": "object", "properties": {"en": {"type": "string"}, "ko": {"type": "string"}},
                      "required": ["en", "ko"]},
        },
        "guide": {
            "type": "object",
            "properties": {"summary": {"type": "string"}, "speech_level": {"type": "string"},
                           "rules": {"type": "array", "items": {"type": "string"}}},
        },
    },
    "required": ["reply", "action"],
}


class ChatError(RuntimeError):
    pass


# ---------------------------------------------------------------- 파일

def read_chat(job_dir: Path) -> dict:
    d = read_json(job_dir / CHAT_FILE)
    return d if isinstance(d, dict) and isinstance(d.get("messages"), list) else {"messages": []}


def append_message(job_dir: Path, msg: dict, drop: tuple[str, ...] = ()) -> None:
    """대화에 한 줄 더한다. drop 에 적은 키(예: 시작 전 대화의 started)는 같이 지운다."""
    with CHAT_LOCK:
        job_dir.mkdir(parents=True, exist_ok=True)  # 시작 전 대화 폴더(_intake/영상)는 처음 말할 때 만든다
        chat = read_chat(job_dir)
        for k in drop:
            chat.pop(k, None)
        chat["messages"].append(msg)
        write_json_atomic(job_dir / CHAT_FILE, chat)


RESTYLE_PREFIX = "번역 요구를 이렇게 바꿔 주세요: "  # 시작 전 대화가 대본 대화로 넘기는 말투 요청의 머리말
_NO_STYLE_REQUESTS = {"", "(대화로 고친 대본)"}


def current_style(job_dir: Path, st: dict | None = None) -> str:
    """지금 대본이 따르는 번역 요구. 실행기 번역·대본 대화의 전체 다시 쓰기가 style_agent.request 에 남기고,
    되돌리기는 style_agent 를 통째로 복원하므로 이 값도 함께 맞는다. 시작 전 대화가 같은 요구인지 견줄 때 쓴다."""
    st = st if st is not None else (read_json(job_dir / "state.json") or {})
    sa = st.get("style_agent")
    req = str(sa.get("request") or "").strip() if isinstance(sa, dict) else ""
    if req.startswith(RESTYLE_PREFIX):
        req = req[len(RESTYLE_PREFIX):].strip()
    return "" if req in _NO_STYLE_REQUESTS else req


def load_script(job_dir: Path) -> list[dict] | None:
    d = read_json(job_dir / "work" / "manifest_translate.json")
    return d.get("segments") if d else None


def _rendered_lines(job_dir: Path) -> dict[int, str]:
    """마지막으로 소리를 만든 대사(목소리 합성 단계가 쓴 대본)."""
    d = read_json(job_dir / "work" / "manifest_tts.json") or {}
    return {s["segment_id"]: s.get("translated_ko", "") for s in d.get("segments") or []}


def script_ready(job_dir: Path) -> bool:
    """번역 단계가 끝난 대본인지. 번역이 도중에 멈췄으면 '더빙에 반영' 때 번역이 다시 돌아 고친 것을 덮으므로 막는다."""
    st = read_json(job_dir / "state.json") or {}
    return "translate" in (st.get("done") or []) and (job_dir / "work" / "manifest_translate.json").is_file()


def current_plan(work: Path, st: dict) -> dict | None:
    """지금 대본을 만든 지침. 마지막 번역이 기본 번역이었으면 None."""
    gen = int(st.get("translate_gen", 0))
    plan = read_json(work / "s3_agent" / f"plan_{gen}.json")
    return plan if plan else None


def view(job_dir: Path, lipsync: bool, result_exists: bool) -> dict:
    """사이드 패널에 보여 줄 대본·지침·대화."""
    job = read_json(job_dir / "job.json") or {}
    st = read_json(job_dir / "state.json") or {}
    script = load_script(job_dir)
    out: dict[str, Any] = {"messages": read_chat(job_dir)["messages"][-VIEW_MESSAGES:], "title": st.get("title", ""),
                           "start": job.get("start", 0), "end": job.get("end"), "script": None,
                           "ready": script_ready(job_dir), "can_undo": bool(_snaps(job_dir / "work"))}
    if script is None:
        return out
    from libs.stage3_translate import count_ko_syllables

    rendered = _rendered_lines(job_dir)
    out["rendered"] = bool(rendered)  # 이 대본 계열로 목소리를 만든 적이 있는지
    start = float(job.get("start") or 0)
    lines = []
    for s in script:
        ko = s.get("translated_ko", "")
        lines.append({
            "n": s["segment_id"], "t": round(start + float(s.get("start_sec", 0)), 2),
            "end": round(start + float(s.get("end_sec", 0)), 2), "en": s.get("source_en", ""), "ko": ko,
            "syllables": count_ko_syllables(ko), "target": s.get("target_ko_syllables"),
            "pending": rendered.get(s["segment_id"]) != ko,  # 대본은 바뀌었는데 아직 소리를 안 만듦
        })
    out["script"] = lines
    out["script_dirty"] = (not result_exists) or any(line["pending"] for line in lines)
    plan = current_plan(job_dir / "work", st)
    if plan:
        out["guide"] = {"summary": plan.get("summary", ""), "speech_level": plan.get("speech_level", ""),
                        "rules": plan.get("rules", []), "glossary": style_agent.glossary_map(plan)}
    return out


# ---------------------------------------------------------------- 번역·재순위(dubpipe)

def _rerank(segs: list, translator, terms: dict) -> None:
    import libs.stage3_translate as s3

    orig = s3.translate_all_segments_with_claude
    s3.translate_all_segments_with_claude = translator
    try:
        s3.stage3_translate_and_rerank(segs, anthropic_api_key="", claude_model_id=CLAUDE_MODEL,
                                       max_concurrency=3, glossary=terms, k_candidates=3)
    finally:
        s3.translate_all_segments_with_claude = orig


def _history(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages[-HISTORY_MESSAGES:]:
        item = {"role": m.get("role"), "text": m.get("text", "")}
        if m.get("note"):  # 실제로 한 일(예: 말투를 아직 바꾸지 않음)은 note 에 있다. 답글만 보고 착각하지 않게
            item["system_note"] = m["note"]
        if m.get("changes"):
            item["changes"] = [{"n": c["id"], "before": c["before"], "after": c["after"]} for c in m["changes"][:15]]
        out.append(item)
    return out


# ---------------------------------------------------------------- 되돌리기(바꾸기 전 상태 저장)

def _snaps(work: Path) -> list[Path]:
    d = work / SNAP_DIR
    return sorted(d.glob("*.json")) if d.is_dir() else []


def _save_snapshot(work: Path, script: list[dict], st: dict) -> None:
    gen = int(st.get("translate_gen", 0))
    plan_path = work / "s3_agent" / f"plan_{gen}.json"
    snaps = _snaps(work)
    n = int(snaps[-1].stem) + 1 if snaps else 1
    (work / SNAP_DIR).mkdir(parents=True, exist_ok=True)
    write_json_atomic(work / SNAP_DIR / f"{n:05d}.json", {
        "segments": script, "translate_gen": gen, "style_agent": st.get("style_agent"),
        "plan": read_json(plan_path) if plan_path.is_file() else None, "time": time.time()})
    for old in snaps[: max(0, len(snaps) + 1 - MAX_SNAPS)]:
        old.unlink(missing_ok=True)


def _undo(job_dir: Path, script: list[dict], st: dict) -> tuple[list[dict], str]:
    work = job_dir / "work"
    snaps = _snaps(work)
    if not snaps:
        return [], "되돌릴 변경이 없어요."
    snap = read_json(snaps[-1]) or {}
    old = snap.get("segments")
    if not isinstance(old, list) or not old or not all(isinstance(s, dict) and "segment_id" in s for s in old):
        return [], "되돌리기 기록을 읽지 못했어요. 대본은 그대로 두었어요."
    before = {s["segment_id"]: s.get("translated_ko", "") for s in script}
    write_json_atomic(work / "manifest_translate.json", {"segments": old})
    gen = int(snap.get("translate_gen", 0))
    plan_path = work / "s3_agent" / f"plan_{gen}.json"
    if snap.get("plan"):
        write_json_atomic(plan_path, snap["plan"])
    else:
        plan_path.unlink(missing_ok=True)
    st["translate_gen"] = gen
    if snap.get("style_agent") is not None:
        st["style_agent"] = snap["style_agent"]
    else:
        st.pop("style_agent", None)
    write_json_atomic(job_dir / "state.json", st)
    snaps[-1].unlink(missing_ok=True)
    changes = [{"id": s["segment_id"], "before": before.get(s["segment_id"], ""), "after": s.get("translated_ko", "")}
               for s in old if s.get("translated_ko", "") != before.get(s["segment_id"], "")]
    return changes, ""


def _save_plan_and_state(job_dir: Path, st: dict, plan: dict, summary: dict | None = None) -> None:
    style_agent.save_plan(job_dir / "work", plan)
    if summary is not None:
        sa = dict(summary, source="agent")
    else:  # 대화로 용어만 바꾼 경우: 점검은 하지 않았으므로 이전 점검 결과를 남기지 않는다
        sa = dict(st.get("style_agent") or {}, fixed=[], check_error="", source="chat")
    sa.update(request=plan.get("request", ""), summary=plan.get("summary", ""),
              speech_level=plan.get("speech_level", ""), rules=plan.get("rules", []),
              glossary=style_agent.glossary_map(plan), gen=plan["gen"])
    sa.setdefault("fixed", [])
    sa.setdefault("check_error", "")
    st["style_agent"] = sa
    write_json_atomic(job_dir / "state.json", st)


def script_changed_since_tts(job_dir: Path) -> bool:
    """대본이 마지막으로 목소리를 만든 뒤 바뀌었는지(목소리를 만든 적이 없으면 True)."""
    rendered = _rendered_lines(job_dir)
    script = load_script(job_dir) or []
    return not rendered or any(rendered.get(s["segment_id"]) != s.get("translated_ko", "") for s in script)


def undo_now(job_dir: Path) -> dict:
    """패널의 되돌리기 버튼: LLM 없이 저장해 둔 바꾸기 전 상태로 한 단계 되돌린다."""
    script = load_script(job_dir) or []
    st = read_json(job_dir / "state.json") or {}
    changes, note = _undo(job_dir, script, st)
    text = "한 단계 되돌렸어요." if not note else note
    return {"role": "agent", "text": text, "action": "undo", "changes": changes[:MAX_STORED_CHANGES],
            "changed_total": len(changes), "note": "", "time": time.time()}


# ---------------------------------------------------------------- 한 번의 대화

def run_turn(job_dir: Path, message: str, set_detail: Callable[[str], None], dub_state: str = "",
             lipsync: bool | None = None) -> dict:
    """사용자 말 한 번을 처리하고 에이전트 답(대화 기록에 넣을 모양)을 돌려준다."""
    import copy

    from libs.stage3_translate import count_ko_syllables

    work = job_dir / "work"
    script = load_script(job_dir)
    if not script or not script_ready(job_dir):
        raise ChatError("번역이 끝나지 않은 대본이에요. 대화창 아래 '다시 시도'로 대본부터 끝내 주세요.")
    st = read_json(job_dir / "state.json") or {}
    gen = int(st.get("translate_gen", 0))
    plan = current_plan(work, st)
    shown = script[:MAX_SCRIPT_LINES]
    payload: dict[str, Any] = {}
    if st.get("title"):
        payload["video_title"] = st["title"]
    if plan:
        payload["guide"] = {"speech_level": plan.get("speech_level"), "rules": plan.get("rules"),
                            "glossary": style_agent.glossary_map(plan)}
    payload["script"] = [
        {"n": s["segment_id"], "en": s.get("source_en", ""), "ko": s.get("translated_ko", ""),
         "seconds": s.get("allowed_duration_sec"), "target_syllables": s.get("target_ko_syllables"),
         "syllables": count_ko_syllables(s.get("translated_ko", ""))}
        for s in shown
    ]
    snaps = _snaps(work)
    if snaps:  # 직전 변경 전 대사: "3번 줄만 예전처럼" 같은 줄 단위 되돌리기에 쓴다
        prev = {x.get("segment_id"): x.get("translated_ko", "") for x in (read_json(snaps[-1]) or {}).get("segments") or []
                if isinstance(x, dict)}
        for row in payload["script"]:
            if row["n"] in prev and prev[row["n"]] != row["ko"]:
                row["previous_ko"] = prev[row["n"]]
    if len(script) > len(shown):
        payload["script_truncated"] = True
    payload["can_undo"] = bool(_snaps(work))
    rendered = _rendered_lines(job_dir)
    payload["dub_state"] = dub_state or "unknown"
    if lipsync is not None:
        payload["lipsync"] = lipsync
    payload["pending_lines"] = sum(1 for s in script if rendered.get(s["segment_id"]) != s.get("translated_ko", ""))
    payload["history"] = _history(read_chat(job_dir)["messages"][:-1])  # 방금 넣은 사용자 말은 message 로
    payload["message"] = message

    set_detail("생각하는 중")
    data, meta = call_claude(CHAT_SYSTEM, json.dumps(payload, ensure_ascii=False, indent=1), CHAT_SCHEMA,
                             model=CLAUDE_MODEL)
    action = data.get("action") if data.get("action") in ("answer", "edit", "restyle", "undo", "make") else "answer"
    reply = str(data.get("reply") or "").strip() or "알겠어요."
    new_terms = style_agent.normalize_plan({"glossary": data.get("glossary") or []})["glossary"]
    changes: list[dict] = []
    note = ""
    before_script = copy.deepcopy(script)

    if action == "edit":
        by_id = {s["segment_id"]: s for s in shown}  # 에이전트가 본 줄만 고친다
        for e in data.get("edits") or []:
            try:
                sid = int(e.get("id"))
            except (TypeError, ValueError):
                continue
            ko = str(e.get("ko") or "").strip()
            seg = by_id.get(sid)
            if seg is None or not ko or ko == seg.get("translated_ko"):
                continue
            changes.append({"id": sid, "before": seg.get("translated_ko", ""), "after": ko})
            seg["translated_ko"] = ko
            seg["actual_ko_syllables"] = count_ko_syllables(ko)
            seg["edited_in_chat"] = True
        old_terms = style_agent.glossary_map(plan) if plan else {}
        terms = dict(old_terms)
        terms.update({t["en"]: t["ko"] for t in new_terms})
        terms_changed = terms != old_terms
        if changes or terms_changed:
            _save_snapshot(work, before_script, st)
        if changes:
            write_json_atomic(work / "manifest_translate.json", {"segments": script})
        if terms_changed:  # 용어표에 더해 두면 다음 스타일 번역도 이어받는다
            base = plan or {"request": "(대화로 고친 대본)", "gen": gen, "summary": "대화로 고친 대본",
                            "speech_level": "", "rules": []}
            base = dict(base, glossary=[{"en": k, "ko": v} for k, v in terms.items()])
            _save_plan_and_state(job_dir, st, base)
        if not changes and not terms_changed:
            note = "실제로 바뀐 줄은 없어요."

    elif action == "restyle":
        g = data.get("guide") or {}
        terms = style_agent.glossary_map(plan) if plan else {}
        terms.update({t["en"]: t["ko"] for t in new_terms})
        new_gen = max(gen, int(st.get("gen_max", 0))) + 1  # 새 번역 세대(캐시를 새로). 성공한 뒤에만 기록한다
        norm = style_agent.normalize_plan({"summary": g.get("summary") or reply, "speech_level": g.get("speech_level"),
                                           "rules": g.get("rules"), "glossary": [{"en": k, "ko": v} for k, v in terms.items()]})
        new_plan = {"request": message, "gen": new_gen, **norm}
        hand_edited = sum(1 for s in script if s.get("edited_in_chat"))
        if _RERANK_LOCK.locked():
            set_detail("다른 구간의 대본을 고치는 중이라 기다리는 중")
        with _RERANK_LOCK:
            summary = style_agent.apply_plan(new_plan, message, script, st.get("title", ""), work, new_gen,
                                             _rerank, lambda _f, d: set_detail(d))
        for s_ in script:
            s_.pop("edited_in_chat", None)
        _save_snapshot(work, before_script, st)
        write_json_atomic(work / "manifest_translate.json", {"segments": script})
        st["translate_gen"] = st["gen_max"] = new_gen
        _save_plan_and_state(job_dir, st, new_plan, summary)
        before = {s_["segment_id"]: s_.get("translated_ko", "") for s_ in before_script}
        changes = [{"id": s_["segment_id"], "before": before[s_["segment_id"]], "after": s_.get("translated_ko", "")}
                   for s_ in script if s_.get("translated_ko", "") != before[s_["segment_id"]]]
        notes = []
        if summary.get("check_error"):
            notes.append(summary["check_error"])
        elif summary.get("fixed"):
            notes.append(f"점검에서 {len(summary['fixed'])}줄을 더 고쳤어요.")
        if hand_edited:
            notes.append(f"대화로 직접 고쳤던 {hand_edited}줄도 새 지침으로 다시 썼어요(되돌리기 가능).")
        note = " ".join(notes)

    elif action == "undo":
        changes, note = _undo(job_dir, script, st)
        if note:  # 되돌리지 못했으면 '되돌렸어요' 같은 답 대신 그 까닭을 답으로
            reply, note = note, ""

    total = len(changes)
    return {"role": "agent", "text": reply, "action": action, "changes": changes[:MAX_STORED_CHANGES],
            "changed_total": total, "note": note, "time": time.time(), "duration_s": meta.get("duration_s")}
