"""더빙 작업 하나를 LangGraph 상태 그래프로 돌린다(worker.run_job 이 부름).

    download → separate → asr ─┬─ translate ──────┬─ script_gate ─┬─ tts → tts_qa → mix ─┬─ lipsync → finish
                               └─ face_prep_start ┘   (interrupt)  └─ face_prep ───────────┘
                                                                     (병렬 가지, 합류)

- 단계 노드: worker 의 stage_* 를 그대로 부른다(개발 모드가 바꿔 끼운 함수도 그대로 쓰이게 부를 때 찾음).
  끝난 단계는 state.json 의 done 으로 건너뛴다(이어 하기·--from 은 예전 그대로).
- script_gate: 대본까지만 하는 실행(--until translate)이면 interrupt() 로 그래프를 멈추고 실행기는 끝난다.
  사람이 대화창에서 대본을 다듬고 '만들기'를 하면 서버가 실행기를 다시 띄우고, 실행기는
  체크포인트(job_dir/graph.sqlite)에서 Command(resume=사람 결정)로 바로 이 관문 뒤부터 이어 간다.
- face_prep_start: 받아쓰기가 끝나면 얼굴 전처리를 따로 띄운다(번역·사람 확인 동안 그래픽카드가 놂).
  face_prep: 만들기 때, 전처리가 아직 없거나(입모양을 나중에 켬) 실패했으면 목소리 합성과 나란히 다시 띄운다.
  띄우기만 하고 바로 돌아오므로 합성→점검→섞기 사슬을 막지 않는다. 끝나기를 기다리는 것은 lipsync 단계의 앞부분.
- 체크포인터: 노드가 끝날 때마다 그래프 상태를 SQLite 에 남겨 멈춤·이어 하기·실행 기록 보기에 쓴다.
"""

from __future__ import annotations

import operator
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

import tracing
from jsonio import write_json_atomic

THREAD = {"configurable": {"thread_id": "job"}}
DEVICE_STAGES = ("separate", "asr", "tts", "tts_qa")


class JobState(TypedDict, total=False):
    lipsync: bool
    until: str | None
    log: Annotated[list[str], operator.add]   # 지나간 노드(병렬 가지가 같이 씀)
    face_prep: dict
    review: dict
    result: str


@dataclass
class JobCtx:
    """그래프 밖에 두는 실행 자원(체크포인트에 넣지 않음)."""
    ns: Any                 # worker 모듈
    job: dict
    job_dir: Path
    st: dict
    prog: Any
    gen: int
    resuming: bool = False
    device: str | None = None
    current: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    visited: list[str] = field(default_factory=list)

    def visit(self, name: str) -> dict:
        with self.lock:
            self.visited.append(name)
        return {"log": [name]}

    @property
    def work(self) -> Path:
        return self.job_dir / "work"

    @property
    def done(self) -> list[str]:
        return self.st.setdefault("done", [])

    def save(self) -> None:
        with self.lock:
            write_json_atomic(self.job_dir / "state.json", self.st)


def _device(c: JobCtx) -> str:
    if c.device is None:
        import pipeline.utils  # 개발 모드가 pipeline.utils.resolve_device 를 바꿔 끼우므로 부를 때 찾는다

        c.device = pipeline.utils.resolve_device("auto")
        print(f"연산 장치: {c.device}", flush=True)
    return c.device


def _call_stage(c: JobCtx, key: str, state: JobState) -> None:
    fn = getattr(c.ns, f"stage_{key}")
    if key == "download":
        fn(c.job, c.work, c.st, c.prog)
    elif key in ("separate", "asr", "tts"):
        if key == "tts":  # 대본 확인을 지나 목소리를 만든다 = 사용자가 대본을 확정함: 대화로 가르친 예시·용어를 채널 기억에
            import fewshot

            fewshot.commit_to_channel(c.work, c.st.get("channel", ""), c.job_dir.name)
        fn(c.work, c.st, _device(c), c.prog)
    elif key == "translate":
        fn(c.job, c.work, c.st, c.prog, c.gen)
    elif key == "tts_qa":
        fn(c.job_dir, c.work, c.st, _device(c), c.prog)
    elif key in ("mix", "lipsync"):
        fn(c.work, c.st, c.prog)
    elif key == "finish":
        c.st["result"] = fn(c.job_dir, c.st, bool(state.get("lipsync")))


def stage_node(key: str):
    def node(state: JobState, runtime: Runtime[JobCtx]) -> dict:
        c = runtime.context
        if key == "lipsync" and not state.get("lipsync"):
            return c.visit("lipsync:off")
        if key in c.done and key != "finish":
            c.prog.end(key, skipped=True)
            return c.visit(f"{key}:skip")
        if key == "tts_qa" and "mix" in c.done:
            # 점검 단계가 생기기 전에 섞기까지 끝낸 작업: 점검을 끼워 넣으면 섞은 소리와 어긋나므로 건너뜀
            c.done.append(key)
            c.save()
            c.prog.end(key, skipped=True)
            return c.visit(f"{key}:legacy")
        c.current = key
        c.prog.begin(key)
        t0 = time.time()
        _call_stage(c, key, state)
        if key not in c.done:
            c.done.append(key)
        c.save()
        c.prog.end(key)
        tracing.emit("stage", stage=key, ms=round((time.time() - t0) * 1000))
        out: dict = c.visit(key)
        if key == "finish":
            out["result"] = c.st["result"]
        return out

    node.__name__ = f"stage_{key}"
    return node


def face_prep_start(state: JobState, runtime: Runtime[JobCtx]) -> dict:
    """받아쓰기 뒤: 입모양을 만들 작업이면 얼굴 전처리를 따로 띄워 둔다(번역·사람 확인과 나란히)."""
    c = runtime.context
    if not state.get("lipsync") or "lipsync" in c.done:
        return c.visit("face_prep_start:off")
    try:
        info = c.ns.face_prep_launch(c.work, c.st)
    except Exception as e:  # noqa: BLE001  전처리는 덤이다: 실패해도 립싱크가 직접 계산한다
        info = {"status": "failed", "why": f"{type(e).__name__}: {e}"[:300]}
    tracing.emit("face_prep_start", **{k: v for k, v in info.items() if k in ("status", "why", "pid")})
    return {**c.visit("face_prep_start"), "face_prep": info}


def script_gate(state: JobState, runtime: Runtime[JobCtx]) -> dict:
    """사람 대본 확인 관문. 대본까지만 하는 실행이면 여기서 멈춘다(interrupt)."""
    c = runtime.context
    if state.get("until") != "translate":
        return {**c.visit("script_gate:pass"), "review": {"how": "no_review"}}
    if not c.resuming:
        c.prog.pause()
        print(f"[멈춤] 대본 확인 대기 ({time.time() - c.prog.started:.0f}초)", flush=True)
        tracing.emit("interrupt", node="script_gate", lines=c.st.get("segments"))
    decision = interrupt({"kind": "script_review", "job": c.job_dir.name, "lines": c.st.get("segments")})
    decision = decision if isinstance(decision, dict) else {"value": decision}
    return {**c.visit("script_gate:resumed"), "review": decision, "until": None,
            "lipsync": bool(decision.get("lipsync", state.get("lipsync")))}


def face_prep(state: JobState, runtime: Runtime[JobCtx]) -> dict:
    """만들기 때 목소리 합성과 나란히: 전처리가 없거나 실패했으면 다시 띄운다(기다리지 않고 바로 돌아옴)."""
    c = runtime.context
    if not state.get("lipsync") or "lipsync" in c.done:
        return c.visit("face_prep:off")
    try:
        info = c.ns.face_prep_launch(c.work, c.st)
    except Exception as e:  # noqa: BLE001
        info = {"status": "failed", "why": f"{type(e).__name__}: {e}"[:300]}
    tracing.emit("face_prep", **{k: v for k, v in info.items() if k in ("status", "why", "pid")})
    return {**c.visit("face_prep"), "face_prep": info}


def build(checkpointer=None):
    g = StateGraph(JobState, context_schema=JobCtx)
    for key in ("download", "separate", "asr", "translate", "tts", "tts_qa", "mix", "lipsync", "finish"):
        g.add_node(key, stage_node(key))
    g.add_node("face_prep_start", face_prep_start)
    g.add_node("script_gate", script_gate)
    g.add_node("face_prep", face_prep)
    g.add_edge(START, "download")
    g.add_edge("download", "separate")
    g.add_edge("separate", "asr")
    g.add_edge("asr", "translate")
    g.add_edge("asr", "face_prep_start")
    g.add_edge(["translate", "face_prep_start"], "script_gate")
    g.add_edge("script_gate", "tts")
    g.add_edge("script_gate", "face_prep")
    g.add_edge("tts", "tts_qa")
    g.add_edge("tts_qa", "mix")
    g.add_edge(["mix", "face_prep"], "lipsync")
    g.add_edge("lipsync", "finish")
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer)


def _pending_gate(app) -> bool:
    snap = app.get_state(THREAD)
    return any(getattr(i, "value", None) and isinstance(i.value, dict) and i.value.get("kind") == "script_review"
               for t in (snap.tasks or ()) for i in (getattr(t, "interrupts", None) or ()))


def run(ctx: JobCtx, *, lipsync: bool, until: str | None, from_stage: str | None) -> dict:
    """그래프를 한 번 돌린다. 돌려주는 값: {"paused": bool, "result": str|None, "log": [...], "resumed": bool}."""
    db = ctx.job_dir / "graph.sqlite"
    conn = sqlite3.connect(str(db), check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        app = build(saver)
        # 대본 확인에서 멈춘 그래프가 있고, 이번 실행이 그 뒤(목소리부터)를 하는 실행이면 이어 간다.
        # 번역부터(또는 그 앞부터) 다시 하는 실행은 새로 처음부터 돈다(끝난 단계는 done 으로 건너뜀).
        from config import STAGE_KEYS

        later = from_stage is None or STAGE_KEYS.index(from_stage) > STAGE_KEYS.index("translate")
        resume = until is None and later and _pending_gate(app)
        ctx.resuming = resume
        if resume:
            print("[그래프] 대본 확인 관문에서 이어 감(체크포인트)", flush=True)
            # 관문 앞 노드는 다시 돌지 않으므로, 새 진행 화면에 끝난 단계를 여기서 표시한다
            for k in [x["key"] for x in ctx.prog.stages]:
                if k in ctx.done and k != "finish":
                    ctx.prog.end(k, skipped=True)
            inp: Any = Command(resume={"how": "chat_make", "lipsync": lipsync, "from": from_stage,
                                       "time": time.time()})
        else:
            inp = {"lipsync": lipsync, "until": until, "log": [], "face_prep": {}, "review": {}}
        out = app.invoke(inp, THREAD, context=ctx)
        paused = bool(out.get("__interrupt__"))
        return {"paused": paused, "result": out.get("result"), "log": list(ctx.visited), "resumed": resume}
    finally:
        conn.close()


def history(job_dir: Path, limit: int = 30) -> list[dict]:
    """체크포인트 기록(최근 순): 어느 노드 뒤에 무엇이 남았는지. 디버깅·보고용."""
    db = job_dir / "graph.sqlite"
    if not db.is_file():
        return []
    conn = sqlite3.connect(str(db), check_same_thread=False)
    try:
        app = build(SqliteSaver(conn))
        out = []
        for snap in app.get_state_history(THREAD, limit=limit):
            out.append({"next": list(snap.next), "step": (snap.metadata or {}).get("step"),
                        "log_tail": (snap.values.get("log") or [])[-3:], "created": snap.created_at})
        return out
    finally:
        conn.close()
