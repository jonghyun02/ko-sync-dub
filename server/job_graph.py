"""더빙 작업 하나를 LangGraph 상태 그래프로 돌린다(worker.run_job 이 부름).

    download → separate → asr ─┬─ translate ──────┬─ script_gate → tts ─┬─ mix ───────┬─ lipsync → finish
                               └─ face_prep_start ┘   (interrupt)       └─ face_prep ─┘
                                                                          (CPU·GPU 병렬 합류)

- 단계 노드: worker 의 stage_* 를 그대로 부른다(시험용 실행기가 바꿔 끼운 함수도 그대로 쓰이게 부를 때 찾음).
  끝난 단계는 state.json 의 done 으로 건너뛴다(이어 하기·--from 은 예전 그대로).
- script_gate: 대본까지만 하는 실행(--until translate)이면 interrupt() 로 그래프를 멈추고 실행기는 끝난다.
  사람이 대화창에서 대본을 다듬고 '만들기'를 하면 서버가 실행기를 다시 띄우고, 실행기는
  체크포인트(job_dir/graph.sqlite)에서 Command(resume=사람 결정)로 바로 이 관문 뒤부터 이어 간다.
- face_prep_start: 대본 확인 멈춤(--until translate)일 때 받아쓰기 뒤 얼굴 전처리를 따로 띄운다(대기 동안 그래픽카드가 놂).
  원클릭 실행(until 없음)에서는 MOSS-TTS 4B 와 GPU VRAM 경합을 피하려고 tts 뒤로 미룬다.
- face_prep: tts 완료 뒤 mix(CPU)와 나란히 얼굴 전처리를 띄운다(이미 됐거나 실패했으면 재시도, 바로 돌아옴).
  끝나기를 기다리는 것은 lipsync 단계의 앞부분.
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


def _reset_graph_db(db: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        p = db if not suffix else db.with_name(db.name + suffix)
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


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
    force_download: bool = False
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
        import pipeline.utils  # 시험용 실행기가 pipeline.utils.resolve_device 를 바꿔 끼우므로 부를 때 찾는다

        c.device = pipeline.utils.resolve_device("auto")
        print(f"연산 장치: {c.device}", flush=True)
    return c.device


def _call_stage(c: JobCtx, key: str, state: JobState) -> None:
    fn = getattr(c.ns, f"stage_{key}")
    if key == "download":
        fn(c.job, c.work, c.st, c.prog, force=c.force_download)
    elif key in ("separate", "asr"):
        fn(c.work, c.st, _device(c), c.prog)
    elif key == "tts":
        fn(c.work, c.st, _device(c), c.prog, lipsync=bool(state.get("lipsync", True)))
    elif key == "translate":
        fn(c.job, c.work, c.st, c.prog, c.gen)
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
        c.current = key
        c.prog.begin(key)
        t0 = time.time()
        _call_stage(c, key, state)
        if key not in c.done:
            c.done.append(key)
        c.save()
        c.prog.end(key)
        c.current = None
        tracing.emit("stage", stage=key, ms=round((time.time() - t0) * 1000))
        out: dict = c.visit(key)
        if key == "finish":
            out["result"] = c.st["result"]
        return out

    node.__name__ = f"stage_{key}"
    return node


def face_prep_start(state: JobState, runtime: Runtime[JobCtx]) -> dict:
    """받아쓰기 뒤: 대본 확인에서 멈추는 실행(--until translate)이면 대기 시간 동안 얼굴 전처리를 미리 띄워 둔다.
    멈추지 않고 바로 tts(MOSS-TTS 4B)로 이어지는 실행은 GPU VRAM 경합(OOM)을 피하려고 tts 뒤(mix 와 병렬)로 미룬다."""
    c = runtime.context
    if not state.get("lipsync") or "lipsync" in c.done:
        return c.visit("face_prep_start:off")
    if state.get("until") != "translate":
        return c.visit("face_prep_start:defer")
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
    """목소리 합성 뒤 섞기(CPU)와 나란히: 전처리가 없거나 실패했으면 띄운다(기다리지 않고 바로 돌아옴)."""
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
    for key in ("download", "separate", "asr", "translate", "tts", "mix", "lipsync", "finish"):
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
    g.add_edge("tts", "mix")
    g.add_edge("tts", "face_prep")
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
    from config import STAGE_KEYS

    db = ctx.job_dir / "graph.sqlite"
    ctx.force_download = from_stage == "download"
    later = from_stage is None or STAGE_KEYS.index(from_stage) > STAGE_KEYS.index("translate")
    if not later:
        # 대본 관문 이전부터 다시 돌릴 때는 오래된 체크포인트·interrupt 누적을 비운다
        _reset_graph_db(db)

    for attempt in range(2):
        conn = sqlite3.connect(str(db), check_same_thread=False)
        try:
            saver = SqliteSaver(conn)
            app = build(saver)
            pre_done = {"download", "separate", "asr", "translate"} <= set(ctx.done)
            resume = until is None and later and pre_done and _pending_gate(app)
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
        except sqlite3.DatabaseError as e:
            conn.close()
            msg_l = str(e).lower()
            non_corrupt = isinstance(e, sqlite3.OperationalError) and any(
                k in msg_l for k in ("disk is full", "readonly", "locked", "unable to open", "permission")
            )
            if attempt == 0 and not non_corrupt:
                print(f"[그래프] 손상된 체크포인트 DB 초기화({e})", flush=True)
                _reset_graph_db(db)
                ctx.visited.clear()
                ctx.current = None
                ctx.resuming = False
                prog_lock = getattr(ctx.prog, "_lock", None)
                if prog_lock is not None:
                    with prog_lock:
                        ctx.prog.state = "running"
                        ctx.prog.current = None
                        ctx.prog.frac = 0.0
                        ctx.prog.detail = ""
                        ctx.prog.error = None
                        for s in ctx.prog.stages:
                            s["status"] = "pending"
                else:
                    ctx.prog.state = "running"
                    for s in getattr(ctx.prog, "stages", ()):
                        s["status"] = "pending"
                continue
            raise
        finally:
            try:
                conn.close()
            except Exception:
                pass
    raise RuntimeError("그래프 실행에 실패했습니다.")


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
