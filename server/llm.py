"""LLM 호출을 한 곳에 모은다: Claude API(Anthropic SDK).

키는 환경변수(도커는 .env)의 ANTHROPIC_API_KEY. 없으면 부를 때 '키가 없다'는 LLMError(provider()).
모델은 config.py 의 CLAUDE_AGENT_MODEL(에이전트). 번역 단계(pipeline/translate)는 자기 호출기
(translator.Claude, 추론 끔)로 CLAUDE_MODEL 을 부른다.

쓰는 곳
  chat_model()                       에이전트(create_agent)에 넣을 LangChain 채팅 모델
  ClaudeChat                         Claude API 를 LangChain 채팅 모델로 감싼 것(도구는 API 의 tool_use 그대로)
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import threading
import time
from typing import Any, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

from config import CLAUDE_AGENT_EFFORT, CLAUDE_AGENT_MODEL, CLAUDE_MODEL

MAX_TOKENS = 16000       # 답이 잘리면(stop_reason max_tokens) 실패로 본다
NO_KEY_HELP = "API 키가 없습니다. .env(도커) 또는 환경변수에 ANTHROPIC_API_KEY 를 넣어 주세요."
KEY_HELP = "Claude API 키가 맞지 않습니다. .env(도커) 또는 환경변수의 ANTHROPIC_API_KEY 를 확인해 주세요."


class LLMError(RuntimeError):
    pass


def provider() -> str:
    """ANTHROPIC_API_KEY 가 있으면 "claude", 없으면 ""."""
    return "claude" if os.environ.get("ANTHROPIC_API_KEY", "").strip() else ""


def _need_provider() -> str:
    p = provider()
    if not p:
        raise LLMError(NO_KEY_HELP)
    return p


def describe() -> str:
    """사람에게 보여 줄 한 줄(서버 시작 안내·상태 API)."""
    if provider():
        return f"Claude API (번역 {CLAUDE_MODEL}, 에이전트 {CLAUDE_AGENT_MODEL})"
    return "API 키 없음(.env 에 ANTHROPIC_API_KEY 를 넣어 주세요)"


# ---------------------------------------------------------------- Claude API

_client_obj = None
_client_key: str | None = None
_client_lock = threading.Lock()


def _client():
    global _client_obj, _client_key
    cur_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    with _client_lock:
        if _client_obj is None or _client_key != cur_key:
            import anthropic

            _client_obj = anthropic.Anthropic(api_key=cur_key)  # 공백 제거된 키를 명시 전달
            _client_key = cur_key
        return _client_obj


def _create(timeout: float, retries: int = 3, **req: Any):
    """messages.create 한 번. 과부하·사용량 제한·연결 오류는 SDK 가 retries 번까지 다시 한다."""
    import anthropic

    try:
        return _client().with_options(timeout=float(timeout), max_retries=retries).messages.create(**req)
    except (anthropic.AuthenticationError, anthropic.CredentialsError) as e:
        raise LLMError(KEY_HELP) from e
    except anthropic.APIStatusError as e:
        raise LLMError(f"Claude API 오류({e.status_code}): {e.message}"[:500]) from e
    except anthropic.APITimeoutError as e:  # APIConnectionError 의 하위라 먼저 잡는다
        raise LLMError(f"Claude API 가 {timeout:.0f}초 안에 답하지 않았습니다.") from e
    except anthropic.APIConnectionError as e:
        raise LLMError(f"Claude API 에 닿지 않습니다: {e}"[:300]) from e
    except anthropic.AnthropicError as e:
        raise LLMError(f"Claude API 오류: {e}"[:300]) from e


def _check_stop(resp: Any) -> None:
    if resp.stop_reason == "refusal":
        cat = getattr(getattr(resp, "stop_details", None), "category", None)
        raise LLMError(f"Claude 가 이 요청에 답하지 않았습니다(거절{f': {cat}' if cat else ''}).")
    if resp.stop_reason == "max_tokens":
        raise LLMError(f"Claude 의 답이 {MAX_TOKENS} 토큰에서 잘렸습니다.")


def _text_of(resp: Any) -> str:
    return "".join(b.text for b in resp.content if b.type == "text")


# ---------------------------------------------------------------- 에이전트용 채팅 모델

# 대화 한 차례의 마감 시각(에이전트가 모델을 여러 번 부르므로, 한 차례 전체 시간을 묶는다)
_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar("llm_deadline", default=None)


@contextlib.contextmanager
def turn_deadline(seconds: float):
    token = _DEADLINE.set(time.monotonic() + seconds)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def deadline_left() -> float | None:
    """이번 차례 마감까지 남은 초(마감이 없으면 None)."""
    d = _DEADLINE.get()
    return None if d is None else d - time.monotonic()


def _plain(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # LangChain 내용 블록: 글만 모은다(thinking 등은 뺀다)
        return "".join(c if isinstance(c, str) else str(c.get("text") or "")
                       for c in content if isinstance(c, str) or (isinstance(c, dict) and c.get("type") == "text"))
    return json.dumps(content, ensure_ascii=False)


def to_api_messages(messages: Sequence[BaseMessage]) -> tuple[str, list[dict]]:
    """LangChain 메시지 → (system 글, Claude API messages).

    같은 역할이 이어지면 한 메시지로 합친다(동시에 부른 도구들의 결과는 한 user 메시지에 모아야 한다).
    assistant 차례는 글과 tool_use 만 다시 보낸다. thinking 블록은 보내지 않는다: 에이전트가 부를 때마다
    시스템 프롬프트(지금 상태)를 다시 만들고 오래된 도구 결과를 지우므로, 보낸 thinking 블록이 앞 내용과
    어긋나 거절될 수 있다(고친 차례부터 thinking 블록을 빼는 것은 API 가 허용하는 방법)."""
    system_parts: list[str] = []
    out: list[dict] = []

    def add(role: str, blocks: list[dict]) -> None:
        if not blocks:
            return
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for m in messages:
        text = _plain(m.content)
        if isinstance(m, SystemMessage):
            if text.strip():
                system_parts.append(text)
        elif isinstance(m, ToolMessage):
            block: dict[str, Any] = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": text or "(빈 결과)"}
            if getattr(m, "status", "") == "error":
                block["is_error"] = True
            add("user", [block])
        elif isinstance(m, AIMessage):
            blocks = [{"type": "text", "text": text.strip()}] if text.strip() else []
            blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c.get("args") or {}}
                       for c in m.tool_calls or []]
            add("assistant", blocks)
        else:  # HumanMessage 와 그 밖
            add("user", [{"type": "text", "text": text if text.strip() else "(빈 메시지)"}])
    return "\n\n".join(system_parts), out


class ClaudeChat(BaseChatModel):
    """Claude API 를 LangChain 채팅 모델로 쓴다(대화 에이전트의 모델).

    도구는 API 의 tool_use·tool_result 로 주고받고, LangChain 에는 보통의 tool_calls 로 돌려주므로
    create_agent·ToolNode 가 그대로 돈다. 대화 한 차례의 마감(turn_deadline)을 넘기지 않게 시간 초과를 줄인다."""

    model: str = CLAUDE_AGENT_MODEL
    effort: str = CLAUDE_AGENT_EFFORT
    timeout_s: float = 180   # 한 번 부르기(대화 한 차례 전체는 turn_deadline 이 묶음)

    @property
    def _llm_type(self) -> str:
        return "claude-api"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model, "effort": self.effort}

    def bind_tools(self, tools: Sequence[Any], *, tool_choice: Any = None, **kwargs: Any):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: CallbackManagerForLLMRun | None = None, tools: list[dict] | None = None,
                  **kwargs: Any) -> ChatResult:
        timeout, retries = self.timeout_s, 3
        left = deadline_left()
        if left is not None:
            if left < 10:
                raise LLMError("이번 대화 차례의 시간을 다 썼습니다")
            if left >= 70:
                # 1회 재시도(최대 2회 호출) + 백오프 여유 10초가 남은 마감 시간 안에 들도록 단건 타임아웃을 제한
                timeout = min(timeout, (left - 10) / 2)
                retries = 1
            else:
                timeout = min(timeout, left)
                retries = 0
        system, api_msgs = to_api_messages(messages)
        req: dict[str, Any] = {"model": self.model, "max_tokens": MAX_TOKENS, "messages": api_msgs,
                               "output_config": {"effort": self.effort}}
        if system:
            req["system"] = system
        if tools:
            specs = [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
                      "input_schema": t["function"].get("parameters") or {"type": "object", "properties": {}}}
                     for t in tools]
            specs[-1]["cache_control"] = {"type": "ephemeral"}  # 도구 목록은 매번 같아서 캐시에 둔다
            req["tools"] = specs
        t0 = time.time()
        resp = _create(timeout, retries, **req)
        _check_stop(resp)
        calls = [{"name": b.name, "args": dict(b.input or {}), "id": b.id, "type": "tool_call"}
                 for b in resp.content if b.type == "tool_use"]
        u = resp.usage
        msg = AIMessage(content=_text_of(resp), tool_calls=calls,
                        response_metadata={"backend": "claude", "model_name": resp.model,
                                           "stop_reason": resp.stop_reason,
                                           "duration_s": round(time.time() - t0, 1)},
                        usage_metadata={"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                                        "total_tokens": u.input_tokens + u.output_tokens})
        return ChatResult(generations=[ChatGeneration(message=msg)])


def chat_model() -> BaseChatModel:
    """에이전트에 넣을 채팅 모델(키가 없으면 LLMError)."""
    _need_provider()
    return ClaudeChat()
