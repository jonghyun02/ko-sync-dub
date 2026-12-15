"""더빙 작업 하나를 LangGraph 상태 그래프로 돌린다(worker.run_job 이 부름).

    download → separate → asr → translate → tts → mix → lipsync → finish

- 단계 노드: worker 의 stage_* 를 그대로 부른다(시험용 실행기가 바꿔 끼운 함수도 그대로 쓰이게 부를 때 찾음).
  끝난 단계는 state.json 의 done 으로 건너뛴다(이어 하기·--from 은 예전 그대로).
- 체크포인터: 노드가 끝날 때마다 그래프 상태를 SQLite 에 남겨 실행 기록 보기(history)에 쓴다.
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
    log: Annotated[list[str], operator.add]   # 지나간 노드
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
    elif key in ("separate", "asr", "tts"):
        fn(c.work, c.st, _device(c), c.prog)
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


def build(checkpointer=None):
    g = StateGraph(JobState, context_schema=JobCtx)
    keys = ("download", "separate", "asr", "translate", "tts", "mix", "lipsync", "finish")
    for key in keys:
        g.add_node(key, stage_node(key))
    for a, b in zip((START, *keys), (*keys, END)):
        g.add_edge(a, b)
    return g.compile(checkpointer=checkpointer)


def run(ctx: JobCtx, *, lipsync: bool, from_stage: str | None) -> dict:
    """그래프를 한 번 돌린다(끝난 단계는 done 으로 건너뜀). 돌려주는 값: {"result": str|None, "log": [...]}."""
    from config import STAGE_KEYS

    db = ctx.job_dir / "graph.sqlite"
    ctx.force_download = from_stage == "download"
    if from_stage is not None and STAGE_KEYS.index(from_stage) <= STAGE_KEYS.index("translate"):
        # 번역이나 그 앞부터 다시 돌릴 때는 오래된 체크포인트를 비운다
        _reset_graph_db(db)

    for attempt in range(2):
        conn = sqlite3.connect(str(db), check_same_thread=False)
        try:
            saver = SqliteSaver(conn)
            app = build(saver)
            inp = {"lipsync": lipsync, "log": []}
            out = app.invoke(inp, THREAD, context=ctx)
            return {"result": out.get("result"), "log": list(ctx.visited)}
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
