"""에이전트 관측: LLM 호출·도구 호출을 작업 폴더의 trace.jsonl 에 한 줄씩 남긴다.

- 실행기(worker.py)는 프로세스 하나가 작업 하나라서 set_sink(경로)로 정해 두면 그 뒤 LLM 호출이 다 거기로 간다.
- 서버의 대화 에이전트는 스레드마다 작업이 달라서 use_sink(경로) 문맥으로 그 차례에만 건다(contextvars).
- LangChain 에이전트는 JsonlTracer 를 callbacks 로 넘기면 모델·도구 호출이 같은 파일로 간다.
LANGSMITH_TRACING=true 와 LANGSMITH_API_KEY 가 있으면 LangSmith 에도 따로 올라간다(LangChain 기본 동작).
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import threading
import time
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

_SINK: contextvars.ContextVar[Path | None] = contextvars.ContextVar("dubapp_trace_sink", default=None)
_GLOBAL_SINK: Path | None = None
_LOCK = threading.Lock()
PREVIEW = 240


def set_sink(path: Path | None) -> None:
    """이 프로세스의 기본 기록 파일(실행기용)."""
    global _GLOBAL_SINK
    _GLOBAL_SINK = path


@contextlib.contextmanager
def use_sink(path: Path | None):
    """이 문맥(스레드)에서만 기록 파일을 바꾼다(서버의 대화 차례용)."""
    token = _SINK.set(path)
    try:
        yield
    finally:
        _SINK.reset(token)


def current_sink() -> Path | None:
    return _SINK.get() or _GLOBAL_SINK


def emit(event: str, **fields: Any) -> None:
    path = current_sink()
    if path is None:
        return
    rec = {"t": round(time.time(), 3), "event": event, **fields}
    line = json.dumps(rec, ensure_ascii=False, default=str)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass  # 기록 실패로 더빙을 멈추지 않는다


def _short(x: Any) -> str:
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, default=str)
    return s if len(s) <= PREVIEW else s[:PREVIEW] + "…"


class JsonlTracer(BaseCallbackHandler):
    """LangChain 콜백: 모델 호출(걸린 시간·토큰·고른 도구)과 도구 호출(입력·결과 앞부분)을 남긴다."""

    def __init__(self, agent: str, path: Path | None = None) -> None:
        self.agent = agent
        self.path = path
        self._t0: dict[UUID, float] = {}
        self._names: dict[UUID, str] = {}

    def _emit(self, event: str, **fields: Any) -> None:
        if self.path is not None:
            with use_sink(self.path):
                emit(event, agent=self.agent, **fields)
        else:
            emit(event, agent=self.agent, **fields)

    def on_chat_model_start(self, serialized: dict, messages: list, *, run_id: UUID, **kw: Any) -> None:
        self._t0[run_id] = time.time()
        params = kw.get("invocation_params") or {}
        self._names[run_id] = str(params.get("model") or params.get("model_name") or (serialized or {}).get("name") or "")

    def on_llm_end(self, response: Any, *, run_id: UUID, **kw: Any) -> None:
        t0 = self._t0.pop(run_id, None)
        gen = response.generations[0][0] if response.generations and response.generations[0] else None
        msg = getattr(gen, "message", None)
        usage = getattr(msg, "usage_metadata", None) or {}
        meta = getattr(msg, "response_metadata", None) or {}
        self._emit("llm", model=self._names.pop(run_id, "") or meta.get("model_name", ""),
                   backend=meta.get("backend", "claude"), ms=round((time.time() - t0) * 1000) if t0 else None,
                   tokens_in=usage.get("input_tokens"), tokens_out=usage.get("output_tokens"),
                   tool_calls=[c.get("name") for c in (getattr(msg, "tool_calls", None) or [])],
                   text=_short(str(getattr(msg, "text", "") or "")))

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kw: Any) -> None:
        self._t0.pop(run_id, None)
        self._emit("llm_error", model=self._names.pop(run_id, ""), error=_short(f"{type(error).__name__}: {error}"))

    def on_tool_start(self, serialized: dict, input_str: str, *, run_id: UUID, **kw: Any) -> None:
        self._t0[run_id] = time.time()
        self._names[run_id] = str((serialized or {}).get("name") or kw.get("name") or "")
        self._emit("tool_start", tool=self._names[run_id], input=_short(kw.get("inputs") or input_str))

    def on_tool_end(self, output: Any, *, run_id: UUID, **kw: Any) -> None:
        t0 = self._t0.pop(run_id, None)
        out = getattr(output, "content", output)
        self._emit("tool_end", tool=self._names.pop(run_id, ""), ms=round((time.time() - t0) * 1000) if t0 else None,
                   output=_short(out))

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kw: Any) -> None:
        self._t0.pop(run_id, None)
        self._emit("tool_error", tool=self._names.pop(run_id, ""), error=_short(f"{type(error).__name__}: {error}"))
