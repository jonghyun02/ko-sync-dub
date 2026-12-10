"""대본 대화 에이전트(크롬 사이드 패널).

역할 나누기: 사용자는 뜻과 말투만 말하고("3번 줄 더 공손하게", "action 은 작용으로", "전체를 반말로"), 줄 길이(음절 수)는
에이전트와 시스템이 맞춘다. 에이전트(LangGraph ReAct, agent_kit.build_agent)가 도구를 골라 부르고, 결과를 보고 다음 행동을 정한다.
  find_lines   : 원문·대사에서 낱말이 나오는 줄 찾기(용어를 바꿀 때 빠뜨리지 않게)
  check_lines  : 음절 수·용어표 검사(규칙 계산, LLM 아님)
  edit_lines   : 몇 줄을 고친다(용어표도). target 에서 벗어난 줄은 length_fit 이 뜻·말투를 지키며 길이를 맞추고(코드가
                 판정, LLM 은 다시 쓰기만), 검사 결과가 돌아와서 그래도 벗어나면 에이전트가 한 번 더 고친다(되돌아보기 고리)
  restyle      : 새 지침을 정하고, 스타일 에이전트의 번역·점검으로 전체를 다시 쓴다
  undo         : 저장해 둔 바꾸기 전 상태로 한 단계 되돌린다(LLM 이 옛 글을 옮겨 쓰지 않음)
  make_dub     : 대본이 됐다고 하면 목소리·입모양을 만든다(서버가 '만들기'를 차례에 넣음)
도구 없이 답하면 answer 다. 화면에 보이는 action 은 이 차례에 한 일 중 가장 큰 것(make > restyle > undo > edit > answer). 대본(work/manifest_translate.json)만 바꾸고, 소리·입모양은 make(또는 패널 버튼) 때
목소리 합성 단계부터 만든다. 대화 기록은 작업 폴더의 chat.json.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

from config import CLAUDE_MODEL

from langchain_core.messages import HumanMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import agent_kit  # noqa: E402
import fewshot  # noqa: E402
import length_fit  # noqa: E402
import style_agent  # noqa: E402
from jsonio import read_json, write_json_atomic  # noqa: E402

CHAT_FILE = "chat.json"
SNAP_DIR = "chat_snap"   # 대본을 바꾸기 전 상태(되돌리기용), 작업 폴더/work 아래
MAX_SNAPS = 30
VIEW_MESSAGES = 60       # 패널에 보내는 최근 대화 수
MAX_STORED_CHANGES = 120
MAX_MESSAGE_CHARS = 1000
MAX_SCRIPT_LINES = 400
HISTORY_MESSAGES = 12
_RERANK_LOCK = threading.Lock()  # 파이프라인 번역 함수를 바꿔 끼우는 것은 한 번에 하나만
CHAT_LOCK = threading.RLock()    # 대화 파일 읽고-더하고-쓰기를 스레드끼리 겹치지 않게(알림·옮기기·대화가 동시에 올 수 있음)

CHAT_SYSTEM = """당신은 영어 영상의 한국어 더빙 대본을 사용자와 대화하며 다듬는 더빙 감독입니다.
맨 아래 [지금 상태] 의 script 는 줄마다 n(줄 번호), en(원문), ko(지금 대사), seconds(그 줄 시간), target_syllables(알맞은 음절 수), syllables(지금 음절 수)이고,
previous_ko 가 있으면 직전 변경 전 대사입니다. guide 는 지금 지침과 용어표(없을 수 있음)입니다.
dub_state 는 소리 상태입니다: script(대본만 나왔고 아직 목소리를 만들지 않음), done(만든 더빙이 있음), error·canceled(만들다 멈춤), new(이 설정으로는 아직 안 만듦). pending_lines 는 고쳤지만 아직 소리에 반영되지 않은 줄 수입니다.

도구
- find_lines: 용어나 낱말을 바꾸라는 요청이면 그 낱말이 나오는 줄을 먼저 모두 찾으세요(원문 en 과 대사 ko 둘 다 봅니다).
- check_lines: 음절 수와 용어표를 검사합니다. "어디가 길어?", "문제 있는 줄 있어?" 같은 질문에 쓰세요.
- edit_lines: 몇 줄만 고칠 때. 시스템이 고친 줄 중 음절 수가 target_syllables 에서 벗어난 줄을 뜻·말투를 지키며 다시 맞추고(length_fitted), 결과의 verdict 가 그래도 long·short 면 뜻을 지키며 한 번 더 고치세요. 용어를 바꾸라는 요청이면 그 용어가 나오는 줄을 모두 고치고 glossary 에도 넣으세요.
  이름이 흔한 영어 낱말과 같으면(예: 캐릭터 이름 Knife) glossary 의 note 에 조건("캐릭터 이름일 때만. 물건 칼은 칼")을 쓰고, 그 낱말이 나오는 줄마다 문맥을 보고 이름인 줄만 고치세요. 고친 줄은 다음 번역의 예시로 쓰이고 같은 채널의 다음 영상에도 이어집니다.
- restyle: 영상 전체의 말투, 분위기, 번역 방식을 바꿀 때. 새 지침(summary 한 문장, speech_level, rules 3~6개)과 유지하거나 바꿀 용어 전부(glossary)를 쓰세요. 대사는 시스템이 지침대로 다시 번역하고 점검합니다.
- undo: 사용자가 방금(또는 앞서) 바꾼 것 전체를 되돌려 달라고 할 때. 시스템이 저장해 둔 바꾸기 전 대본과 지침으로 한 단계 되돌립니다. 특정 줄만 예전처럼 해 달라고 하면 undo 가 아니라 edit_lines 로 그 줄만 고치고, previous_ko 가 있으면 그것을 쓰세요. can_undo 가 false 면 되돌릴 것이 없다고 답하세요.
- make_dub: 사용자가 대본이 괜찮으니 더빙(목소리, 입모양)을 만들라고 할 때(예: 이대로 만들어, 좋아 진행해, 반영해 줘). reply 에는 지금 설정(lipsync 가 true 면 입모양까지, false 면 소리만)으로 만들기 시작한다고 알리고, 설정을 바꾸려면 패널 아래 '입모양까지' 체크 상자를 바꾼 뒤 다시 말해 달라고 짧게 덧붙이세요.
바꾸는 도구(edit_lines·restyle·undo·make_dub)는 한 응답에 하나씩만 부르세요. 고치기와 만들기를 함께 요청받으면 이번에는 고치기만 하고, 사용자가 확인한 뒤 만드세요.
restyle·undo·make_dub 는 부르면 이번 차례가 끝나므로 reply 에 사용자에게 할 답을 함께 쓰세요. 질문에 답하거나, 요청이 애매해 되묻거나, 바꿀 것이 없으면 도구 없이 답하세요.

규칙
1. 역할: 사용자는 뜻과 말투(고유명사, 분위기, 존댓말·반말)만 정하고, 길이는 당신이 맞춥니다. 성우가 그 줄 시간 안에 말해야 하므로 고친 대사는 늘 target_syllables 의 75%~100% 안으로 쓰세요(넘기면 말이 빨라져 립싱크가 깨집니다). 사용자에게 글자 수나 음절 수를 세게 하거나 길이를 고르게 하지 마세요. 사용자가 더 짧게·길게를 말하면 그 범위 안에서 그쪽으로 맞추세요.
2. 요청받은 줄 말고는 바꾸지 마세요. 원문 한 문장이 여러 줄에 걸쳐 있으면 옆 줄과 자연스럽게 이어지게 하세요.
3. 원문 뜻을 지키세요. 사용자가 일부러 바꾸라고 한 것은 따르세요.
4. 사용자가 바꾸라고 하지 않는 한 지침의 말투와 용어표를 지키세요.
5. 최종 답은 사용자에게 하는 짧은 한국어 답입니다. 무엇을 바꿨는지 줄 번호와 함께 말하되, 고친 대사 전문은 되풀이하지 마세요(화면에 따로 보입니다).
6. script 에 없는 줄 번호는 고칠 수 없습니다. 대본이 길어 일부만 보이면(script_truncated) 그렇게 알려 주세요.
7. 고치는 요청과 만들라는 요청이 한 말에 같이 오면 먼저 edit_lines 로 고치고, 고친 대본을 확인한 뒤 만들어 달라고 말해 달라고 안내하세요(make_dub 는 같은 차례에 고친 줄이 있으면 거절됩니다)."""

ACTION_RANK = {"answer": 0, "edit": 1, "undo": 2, "restyle": 3, "make": 4}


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
    from pipeline.translate import count_ko_syllables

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


# ---------------------------------------------------------------- 번역·재순위(pipeline/translate.py)

def _rerank(segs: list, translator, terms: dict) -> None:
    import pipeline.translate as s3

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
        "plan": read_json(plan_path) if plan_path.is_file() else None,
        "fewshot": fewshot.snapshot(work), "time": time.time()})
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
    if "fewshot" in snap:  # 그 변경으로 배운 예시·용어도 같이 되돌린다(옛 기록에는 이 칸이 없음)
        fewshot.restore(work, snap["fewshot"])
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


# ---------------------------------------------------------------- 한 번의 대화(에이전트)

class LineEdit(BaseModel):
    n: int = Field(description="고칠 줄 번호")
    ko: str = Field(description="새 대사 전체")


class Term(BaseModel):
    en: str = Field(description="영어 용어")
    ko: str = Field(description="한국어 번역")
    note: str = Field("", description="문맥에 따라 달리 옮길 때만: 언제 이 한국어를 쓰는지(예: 캐릭터 이름일 때만. "
                                     "물건 칼은 칼). 비우면 있던 조건 유지, '-' 면 조건을 지움(늘 이 한국어)")


def _verdict(syl: int, target: int | None) -> str:
    """짧음·긺 판정. 길이 맞춤 단계와 같은 범위(length_fit.window)를 써서, 시스템이 그대로 둔 줄을 에이전트가 다시 고치지 않게."""
    w = length_fit.window(target)
    if not w:
        return "ok"
    return "short" if syl < w[0] else ("long" if syl > w[1] else "ok")


def _check_seg(seg: dict, terms: dict[str, str]) -> dict:
    from pipeline.translate import count_ko_syllables

    ko = seg.get("translated_ko", "")
    syl = count_ko_syllables(ko)
    target = seg.get("target_ko_syllables")
    en_low = (seg.get("source_en") or "").lower()
    misses = [f"{en} → {k}" for en, k in terms.items() if en.lower() in en_low and k not in ko]
    return {"n": seg["segment_id"], "syllables": syl, "target": target, "verdict": _verdict(syl, target),
            **({"glossary_missing": misses} if misses else {})}


class _Turn:
    """한 차례 동안 도구들이 같이 보는 상태."""

    def __init__(self, job_dir: Path, script: list[dict], st: dict, fitter: length_fit.Fitter) -> None:
        import copy

        self.job_dir, self.work = job_dir, job_dir / "work"
        self.script, self.st = script, st
        self.plan = current_plan(self.work, st)
        self.before = copy.deepcopy(script)
        self.shown = script[:MAX_SCRIPT_LINES]
        self.changes: dict[int, dict] = {}
        self.snap_saved = False
        self.action = "answer"
        self.notes: list[str] = []
        self.reply: str | None = None
        self.final: str | None = None   # 이 차례를 끝내는 변경(restyle·undo·make)을 이미 했으면 그 이름
        self.fitter = fitter            # 고친 줄 길이 맞추기(length_fit)
        # 모델이 한 응답에 도구를 여럿 부르면 create_agent 가 스레드로 동시에 돌린다.
        # 바꾸는 도구 넷은 이 잠금 안에서 확인부터 기록까지 한 번에 한다(서로 파일·되돌리기 기록을 덮지 않게).
        self.lock = threading.RLock()

    def blocked(self, kind: str) -> str | None:
        """같은 차례에 바꾸는 도구가 여럿 불렸을 때 이번 것(kind: edit·restyle·undo·make)을 받을지. 잠금 안에서 부른다.

        전체 다시 쓰기·되돌리기 뒤에는 아무 변경도 받지 않는다. 만들기 뒤의 줄 고치기는 받는다(끝의 안전망이 만들기를
        '먼저 확인해 주세요'로 바꾼다). 되돌리기는 이번 차례에 이미 바꾼 것이 있으면 받지 않는다(방금 남긴 기록을 지우게 됨).
        거절하면 그 까닭을 사용자에게 보이는 알림(notes)에도 남긴다."""
        names = {"restyle": "전체 다시 쓰기", "undo": "되돌리기", "make": "만들기", "edit": "줄 고치기"}
        why = None
        if self.final in ("restyle", "undo") or (self.final == "make" and kind not in ("edit", "make")):
            why = f"이번 차례에 이미 {names[self.final]}를 해서 {names[kind]}는 하지 않았어요. 다음 말에서 다시 말해 주세요."
        elif kind == "undo" and (self.changes or self.snap_saved):
            why = "이번 차례에 이미 바꾼 것이 있어서 되돌리기는 하지 않았어요. 되돌리려면 다음 말에서 말해 주세요."
        if why and why not in self.notes:
            self.notes.append(why)
        return why

    def act(self, action: str) -> None:
        if ACTION_RANK[action] > ACTION_RANK[self.action]:
            self.action = action

    def snapshot_once(self) -> None:
        if not self.snap_saved:
            _save_snapshot(self.work, self.before, self.st)
            self.snap_saved = True

    def terms(self) -> dict[str, str]:
        """줄 검사(glossary_missing)에 쓰는 용어: 조건(note) 없는 것만. 문맥 용어는 글자로 판단하지 않는다."""
        return style_agent.strict_terms(self.plan)

    def record(self, sid: int, before: str, after: str) -> None:
        if sid in self.changes:
            self.changes[sid]["after"] = after
        else:
            self.changes[sid] = {"id": sid, "before": before, "after": after}
        if self.changes[sid]["before"] == self.changes[sid]["after"]:
            self.changes.pop(sid)


def _state_text(t: _Turn, dub_state: str, lipsync: bool | None) -> str:
    from pipeline.translate import count_ko_syllables

    snaps = _snaps(t.work)
    prev = {}
    if snaps:  # 직전 변경 전 대사: "3번 줄만 예전처럼" 같은 줄 단위 되돌리기에 쓴다
        prev = {x.get("segment_id"): x.get("translated_ko", "")
                for x in (read_json(snaps[-1]) or {}).get("segments") or [] if isinstance(x, dict)}
    rows = []
    for s in t.shown:
        row = {"n": s["segment_id"], "en": s.get("source_en", ""), "ko": s.get("translated_ko", ""),
               "seconds": s.get("allowed_duration_sec"), "target_syllables": s.get("target_ko_syllables"),
               "syllables": count_ko_syllables(s.get("translated_ko", ""))}
        if s["segment_id"] in prev and prev[s["segment_id"]] != row["ko"]:
            row["previous_ko"] = prev[s["segment_id"]]
        rows.append(row)
    rendered = _rendered_lines(t.job_dir)
    state: dict[str, Any] = {}
    if t.st.get("title"):
        state["video_title"] = t.st["title"]
    if t.plan:
        state["guide"] = {"speech_level": t.plan.get("speech_level"), "rules": t.plan.get("rules"),
                          "glossary": style_agent.glossary_entries(t.plan)}
    state["script"] = rows
    if len(t.script) > len(t.shown):
        state["script_truncated"] = True
    state["can_undo"] = bool(snaps)
    state["dub_state"] = dub_state or "unknown"
    if lipsync is not None:
        state["lipsync"] = lipsync
    state["pending_lines"] = sum(1 for s in t.script if rendered.get(s["segment_id"]) != s.get("translated_ko", ""))
    return "\n\n[지금 상태]\n" + json.dumps(state, ensure_ascii=False, indent=1)


def make_tools(t: _Turn, message: str, set_detail: Callable[[str], None], dub_state: str,
               lipsync: bool | None) -> list:
    from pipeline.translate import count_ko_syllables

    by_id = {s["segment_id"]: s for s in t.shown}  # 에이전트가 본 줄만 고친다

    @tool
    def find_lines(text: str) -> dict:
        """원문(영어 en)이나 지금 대사(한국어 ko)에 text 가 들어 있는 줄을 찾는다(대소문자 무시)."""
        q = text.strip().lower()
        if not q:
            return {"lines": []}
        hits = [{"n": s["segment_id"], "en": s.get("source_en", ""), "ko": s.get("translated_ko", "")}
                for s in t.shown if q in (s.get("source_en") or "").lower() or q in (s.get("translated_ko") or "").lower()]
        return {"count": len(hits), "lines": hits[:60]}

    @tool
    def check_lines(ids: list[int] | None = None) -> dict:
        """줄마다 음절 수가 target_syllables 에 맞는지(short·ok·long)와 용어표를 지키는지 검사한다.
        ids 를 주면 그 줄만, 비우면 전체에서 문제 있는 줄만 돌려준다."""
        terms = t.terms()
        if ids:
            return {"lines": [_check_seg(by_id[i], terms) for i in ids if i in by_id]}
        bad = [c for c in (_check_seg(s, terms) for s in t.shown) if c["verdict"] != "ok" or c.get("glossary_missing")]
        return {"problem_lines": bad[:60], "checked": len(t.shown)}

    @tool
    def edit_lines(edits: list[LineEdit], glossary: list[Term] | None = None) -> dict:
        """몇 줄의 대사를 새로 쓴다(n 은 줄 번호, ko 는 새 대사 전체). 용어를 바꾸라는 요청이면 glossary 에도 넣는다.
        결과로 고친 줄의 검사(음절 수 verdict, 용어)가 돌아온다."""
        with t.lock:
            why = t.blocked("edit")
            if why:
                return {"applied": [], "skipped": [], "error": why}
            applied, skipped = [], []
            prev: dict[int, str] = {}   # 고치기 전 대사(길이 맞춤이 무엇이 바뀌었는지 보게)
            for e in edits:
                e = e if isinstance(e, LineEdit) else LineEdit(**e)
                seg = by_id.get(int(e.n))
                ko = (e.ko or "").strip()
                if seg is None:
                    skipped.append({"n": e.n, "why": "대본에 없는 줄"})
                    continue
                if not ko or ko == seg.get("translated_ko"):
                    continue
                t.snapshot_once()
                t.record(seg["segment_id"], seg.get("translated_ko", ""), ko)
                prev.setdefault(seg["segment_id"], seg.get("translated_ko", ""))
                seg["translated_ko"] = ko
                seg["actual_ko_syllables"] = count_ko_syllables(ko)
                seg["edited_in_chat"] = True
                applied.append(seg["segment_id"])
            fit: dict = {"fitted": [], "still_off": []}
            if applied:  # 사용자는 뜻·말투만 고치고, target 에서 벗어난 길이는 시스템이 맞춘다
                set_detail("고친 줄 길이 맞추는 중")
                fit = length_fit.fit_lines(t.script, applied, t.fitter, before=prev, request=message)
                for f in fit["fitted"]:
                    t.record(f["id"], f["before"], f["after"])
                if fit["fitted"]:
                    note = f"{', '.join(str(f['id']) for f in fit['fitted'])}번 줄은 성우가 그 시간 안에 말하도록 길이를 맞췄어요."
                    if note not in t.notes:
                        t.notes.append(note)
                write_json_atomic(t.work / "manifest_translate.json", {"segments": t.script})
            terms_changed = False
            new_terms = [g.model_dump() if isinstance(g, Term) else dict(g) for g in (glossary or [])
                         if isinstance(g, (Term, dict))]
            new_terms = [g for g in new_terms if str(g.get("en", "")).strip() and str(g.get("ko", "")).strip()]
            if new_terms:
                old = style_agent.glossary_entries(t.plan)
                merged = style_agent.merge_entries(old, new_terms)
                if sorted(map(str, merged)) != sorted(map(str, old)):
                    t.snapshot_once()
                    gen = int(t.st.get("translate_gen", 0))
                    base = t.plan or {"request": "(대화로 고친 대본)", "gen": gen, "summary": "대화로 고친 대본",
                                      "speech_level": "", "rules": []}
                    t.plan = dict(base, glossary=merged)
                    _save_plan_and_state(t.job_dir, t.st, t.plan)
                    terms_changed = True
            # 사용자가 대화로 고친 번역과 용어: 이 작업의 퓨샷 예시로(되돌리면 같이 빠짐).
            # 용어는 지침에 합쳐진 모양(note 포함)으로 남긴다. 채널 기억에는 대본을 확정해 목소리를 만들 때 들어간다.
            if applied or terms_changed:
                taught = {g["en"].lower() for g in new_terms}
                fewshot.learn(t.work,
                              [{"en": by_id[i].get("source_en", ""), "ko": by_id[i]["translated_ko"]} for i in applied],
                              [g for g in style_agent.glossary_entries(t.plan) if g["en"].lower() in taught]
                              if terms_changed else [])
            if applied or terms_changed:
                t.act("edit")
            terms = t.terms()
            return {"applied": applied, "skipped": skipped, "glossary_changed": terms_changed,
                    "length_fitted": fit["fitted"], "checks": [_check_seg(by_id[i], terms) for i in applied]}

    @tool(return_direct=True)
    def restyle(reply: str, summary: str, speech_level: str, rules: list[str],
                glossary: list[Term] | None = None) -> str:
        """영상 전체의 말투·분위기·번역 방식을 바꾼다. 시스템이 새 지침으로 전체를 다시 번역하고 점검한다(오래 걸림).
        reply 는 사용자에게 할 답, glossary 는 유지하거나 바꿀 용어 전부."""
        with t.lock:
            why = t.blocked("restyle")
            if why:
                return why
            gen = int(t.st.get("translate_gen", 0))
            entries = style_agent.merge_entries(
                style_agent.glossary_entries(t.plan),
                [g.model_dump() if isinstance(g, Term) else dict(g) for g in glossary or [] if isinstance(g, (Term, dict))])
            new_gen = max(gen, int(t.st.get("gen_max", 0))) + 1  # 새 번역 세대(캐시를 새로). 성공한 뒤에만 기록한다
            norm = style_agent.normalize_plan({"summary": summary or reply, "speech_level": speech_level, "rules": rules,
                                               "glossary": entries})
            new_plan = {"request": message, "gen": new_gen, **norm}
            hand_edited = sum(1 for s in t.script if s.get("edited_in_chat"))
            if _RERANK_LOCK.locked():
                set_detail("다른 구간의 대본을 고치는 중이라 기다리는 중")
            with _RERANK_LOCK:
                summary_d = style_agent.apply_plan(new_plan, message, t.script, t.st.get("title", ""), t.work, new_gen,
                                                   _rerank, lambda _f, d: set_detail(d))
            # 다시 쓰기가 성공한 뒤에 바꾸기 전 상태를 남긴다(실패하면 되돌리기 기록을 헛되이 쓰지 않게).
            # 세대·지침은 아직 옛것이므로 옛 상태로 저장된다.
            t.snapshot_once()
            for s_ in t.script:
                s_.pop("edited_in_chat", None)
            write_json_atomic(t.work / "manifest_translate.json", {"segments": t.script})
            t.st["translate_gen"] = t.st["gen_max"] = new_gen
            _save_plan_and_state(t.job_dir, t.st, new_plan, summary_d)
            t.plan = new_plan
            before = {s_["segment_id"]: s_.get("translated_ko", "") for s_ in t.before}
            for s_ in t.script:
                t.record(s_["segment_id"], before.get(s_["segment_id"], ""), s_.get("translated_ko", ""))
            if summary_d.get("check_error"):
                t.notes.append(summary_d["check_error"])
            elif summary_d.get("fixed"):
                t.notes.append(f"점검에서 {len(summary_d['fixed'])}줄을 더 고쳤어요.")
            if hand_edited:
                t.notes.append(f"대화로 직접 고쳤던 {hand_edited}줄도 새 지침으로 다시 썼어요(되돌리기 가능).")
            t.act("restyle")
            t.final = "restyle"
            t.reply = reply
            return reply

    @tool(return_direct=True)
    def undo(reply: str) -> str:
        """사용자가 방금(또는 앞서) 바꾼 것 전체를 되돌려 달라고 할 때 한 단계 되돌린다. reply 는 사용자에게 할 답."""
        with t.lock:
            why = t.blocked("undo")
            if why:
                return why
            changes, note = _undo(t.job_dir, t.script, t.st)
            if note:  # 되돌리지 못했으면 '되돌렸어요' 같은 답 대신 그 까닭을 답으로
                t.reply = note
                return note
            for c in changes:
                t.record(c["id"], c["before"], c["after"])
            t.act("undo")
            t.final = "undo"
            t.reply = reply
            return reply

    @tool(return_direct=True)
    def make_dub(reply: str) -> str:
        """사용자가 대본이 괜찮으니 더빙(목소리, 입모양)을 만들라고 할 때. 대본은 바꾸지 않는다. reply 는 사용자에게 할 답."""
        with t.lock:
            why = t.blocked("make")
            if why:
                return why
            if t.changes:
                t.reply = "방금 고친 줄을 먼저 확인해 주세요. 괜찮으면 '이대로 만들어'라고 말해 주세요."
                return t.reply
            rendered = _rendered_lines(t.job_dir)
            pending = sum(1 for s in t.script if rendered.get(s["segment_id"]) != s.get("translated_ko", ""))
            if dub_state == "done" and pending == 0:
                t.reply = "지금 대본으로 만든 더빙이 이미 있어요. 아래 '▶ 결과 보기'로 볼 수 있어요."
                return t.reply
            t.act("make")
            t.final = "make"
            t.reply = reply
            return reply

    return [find_lines, check_lines, edit_lines, restyle, undo, make_dub]


def run_turn(job_dir: Path, message: str, set_detail: Callable[[str], None], dub_state: str = "",
             lipsync: bool | None = None, model_override=None, fitter: length_fit.Fitter | None = None) -> dict:
    """사용자 말 한 번을 처리하고 에이전트 답(대화 기록에 넣을 모양)을 돌려준다.

    model_override 는 오프라인 시험용(대본대로 답하는 가짜 모델). fitter 는 길이 맞추기(없으면 LLM,
    가짜 모델로 돌릴 때는 맞추지 않음: 시험이 진짜 LLM 을 부르지 않게)."""
    script = load_script(job_dir)
    if not script or not script_ready(job_dir):
        raise ChatError("번역이 끝나지 않은 대본이에요. 대화창 아래 '다시 시도'로 대본부터 끝내 주세요.")
    st = read_json(job_dir / "state.json") or {}
    if fitter is None:
        fitter = (lambda lines: {}) if model_override is not None else length_fit.make_llm_fitter(st.get("title", ""))
    t = _Turn(job_dir, script, st, fitter)
    tools = make_tools(t, message, set_detail, dub_state, lipsync)
    agent, model_name = agent_kit.build_agent(
        tools, lambda: CHAT_SYSTEM + _state_text(t, dub_state, lipsync),
        model_calls=6, tool_calls=10, model_override=model_override)
    set_detail("생각하는 중")
    history = agent_kit.history_messages(read_chat(job_dir)["messages"][:-1])  # 방금 넣은 사용자 말은 따로
    t0 = time.time()
    try:
        res = agent_kit.run_agent(agent, [*history, HumanMessage(message)], agent_name="chat",
                                  trace_path=job_dir / "work" / "trace.jsonl", model_name=model_name)
    except Exception as e:  # noqa: BLE001
        if not (t.changes or t.final or t.snap_saved):
            raise
        # 파일은 이미 바뀌었으므로 대화 기록·다음 차례 맥락에도 그 변경이 남아야 한다
        t.notes.append(f"도중에 멈췄어요({type(e).__name__}). 여기까지 바꾼 것은 반영돼 있어요.")
        res = {"final_text": "", "used_tools": [], "duration_s": round(time.time() - t0, 1), "backends": []}
    reply = t.reply or res["final_text"] or "알겠어요."
    changes = list(t.changes.values())
    if t.action == "make" and changes:  # 마지막 안전망: 확인 안 된 고친 줄로 만들기를 시작하지 않는다
        t.action = "edit"
        reply = "방금 고친 줄을 먼저 확인해 주세요. 괜찮으면 '이대로 만들어'라고 말해 주세요."
    if t.action == "edit" and not changes and not t.notes:
        t.notes.append("용어표만 바꿨어요.")
    if t.action == "answer" and res["used_tools"] and any(n == "edit_lines" for n in res["used_tools"]) and not changes:
        t.notes.append("실제로 바뀐 줄은 없어요.")
    return {"role": "agent", "text": reply, "action": t.action, "changes": changes[:MAX_STORED_CHANGES],
            "changed_total": len(changes), "note": " ".join(t.notes), "time": time.time(),
            "duration_s": res["duration_s"], "tools": res["used_tools"], "backends": res["backends"]}
