"""LLM 호출을 한 곳에 모은다: Claude API(Anthropic SDK) 또는 OpenAI API(OpenAI SDK).

키는 환경변수(도커는 .env): ANTHROPIC_API_KEY 가 있으면 Claude, 없고 OPENAI_API_KEY 만 있으면 OpenAI,
둘 다 없으면 부를 때 '키가 없다'는 LLMError(provider()).
모델은 config.py: Claude 는 번역 쪽 CLAUDE_MODEL·에이전트 CLAUDE_AGENT_MODEL, OpenAI 는 OPENAI_MODEL·OPENAI_AGENT_MODEL.
OpenAI 는 번역 쪽을 Chat Completions(구조화 출력)로, 에이전트를 Responses API(도구 호출)로 부른다.

쓰는 곳
  structured(system, user, schema)   한 번 묻고 JSON 받기(번역 후보·지침·점검·길이 맞춤)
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

import tracing
from config import (CLAUDE_AGENT_EFFORT, CLAUDE_AGENT_MODEL, CLAUDE_EFFORT, CLAUDE_MODEL, CLAUDE_TIMEOUT_S,
                    OPENAI_AGENT_EFFORT, OPENAI_AGENT_MODEL, OPENAI_EFFORT, OPENAI_MODEL)

MAX_TOKENS = 16000       # 답이 잘리면(stop_reason max_tokens) 실패로 본다
NO_KEY_HELP = "API 키가 없습니다. .env(도커) 또는 환경변수에 ANTHROPIC_API_KEY 나 OPENAI_API_KEY 를 넣어 주세요."
KEY_HELP = "Claude API 키가 맞지 않습니다. .env(도커) 또는 환경변수의 ANTHROPIC_API_KEY 를 확인해 주세요."
OPENAI_KEY_HELP = "OpenAI API 키가 맞지 않습니다. .env(도커) 또는 환경변수의 OPENAI_API_KEY 를 확인해 주세요."


class LLMError(RuntimeError):
    pass


def provider() -> str:
    """키로 고른다: ANTHROPIC_API_KEY 가 있으면 "claude", 없고 OPENAI_API_KEY 만 있으면 "openai", 둘 다 없으면 ""."""
    if os.environ.get("ANTHROPIC_API_KEY", "").strip():
        return "claude"
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return "openai"
    return ""


def _need_provider() -> str:
    p = provider()
    if not p:
        raise LLMError(NO_KEY_HELP)
    return p


def _openai_model(agent: bool) -> str:
    model = OPENAI_AGENT_MODEL if agent else OPENAI_MODEL
    if not model:
        raise LLMError("OpenAI 모델이 정해지지 않았습니다. .env 에 DUBAPP_OPENAI_MODEL 을 넣어 주세요.")
    return model


def describe() -> str:
    """사람에게 보여 줄 한 줄(서버 시작 안내·상태 API)."""
    p = provider()
    if p == "openai":
        return f"OpenAI API (번역 {OPENAI_MODEL or '모델 미지정'}, 에이전트 {OPENAI_AGENT_MODEL or '모델 미지정'})"
    if p == "claude":
        return f"Claude API (번역 {CLAUDE_MODEL}, 에이전트 {CLAUDE_AGENT_MODEL})"
    return "API 키 없음(.env 에 ANTHROPIC_API_KEY 나 OPENAI_API_KEY 를 넣어 주세요)"


# ---------------------------------------------------------------- JSON 답 꺼내기

def extract_json(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("\n") + 1:] if "\n" in text else text
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < 0:
        raise LLMError(f"응답에서 JSON 을 찾지 못했습니다: {text[:300]}")
    try:
        data = json.loads(text[a: b + 1])
    except json.JSONDecodeError as e:
        raise LLMError(f"JSON 해석 실패: {e}: {text[:300]}") from e
    if not isinstance(data, dict):
        raise LLMError(f"JSON 객체가 아닙니다: {text[:300]}")
    return data


# ---------------------------------------------------------------- Claude API

_client_obj = None
_client_lock = threading.Lock()


def _client():
    global _client_obj
    with _client_lock:
        if _client_obj is None:
            import anthropic

            _client_obj = anthropic.Anthropic()  # 키는 ANTHROPIC_API_KEY 에서 읽는다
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


def _usage(resp: Any) -> dict:
    u = resp.usage
    return {"tokens_in": u.input_tokens, "tokens_out": u.output_tokens,
            "cache_read": getattr(u, "cache_read_input_tokens", None)}


# 구조화 출력이 받지 않는 제약(숫자·글자 수·배열 길이). 빼고 보내고, 지키는 일은 프롬프트와 코드가 맡는다.
_UNSUPPORTED = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
                "minLength", "maxLength", "maxItems", "uniqueItems"}


def api_schema(s: Any) -> Any:
    """Claude 구조화 출력이 받는 모양으로 바꾼다: 모든 object 에 additionalProperties false, 안 받는 제약은 뺀다."""
    if isinstance(s, list):
        return [api_schema(x) for x in s]
    if not isinstance(s, dict):
        return s
    out: dict[str, Any] = {}
    for k, v in s.items():
        if k in _UNSUPPORTED or (k == "minItems" and isinstance(v, int) and v > 1):
            continue
        out[k] = {name: api_schema(p) for name, p in v.items()} if k == "properties" else api_schema(v)
    if out.get("type") == "object":
        out["additionalProperties"] = False
    return out


def call_claude(system: str, user: str, schema: dict, model: str = CLAUDE_MODEL,
                timeout: float = CLAUDE_TIMEOUT_S, effort: str = CLAUDE_EFFORT) -> tuple[dict, dict]:
    """Claude API 를 도구 없이 한 번 부르고 (구조화 출력, 메타) 를 돌려준다.

    시스템 프롬프트는 번역 묶음마다 같으므로 캐시에 둔다(짧아서 캐시 최소 길이에 못 미치면 API 가 그냥 넘긴다)."""
    t0 = time.time()
    req: dict[str, Any] = {
        "model": model, "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": user}],
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": api_schema(schema)}},
    }
    if system:
        req["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    resp = _create(timeout, **req)
    _check_stop(resp)
    data = extract_json(_text_of(resp))
    return data, {"backend": "claude", "model": model, "duration_s": round(time.time() - t0, 1), **_usage(resp)}


# ---------------------------------------------------------------- OpenAI API

_openai_obj = None


def _openai_client():
    """OpenAI 클라이언트 하나(연결 풀을 같이 쓴다). 키는 OPENAI_API_KEY, 주소는 OPENAI_BASE_URL 에서 읽는다."""
    global _openai_obj
    with _client_lock:
        if _openai_obj is None:
            import openai

            _openai_obj = openai.OpenAI()
        return _openai_obj


def call_openai(system: str, user: str, schema: dict, model: str = "",
                timeout: float = CLAUDE_TIMEOUT_S, effort: str = OPENAI_EFFORT) -> tuple[dict, dict]:
    """OpenAI API 를 도구 없이 한 번 부르고 (구조화 출력, 메타) 를 돌려준다. 키는 OPENAI_API_KEY.

    스키마는 strict 없이 준다(선택 속성이 있는 스키마도 받게). 지키는지는 받은 뒤 코드가 본다."""
    import openai

    model = model or _openai_model(agent=False)
    t0 = time.time()
    try:
        resp = _openai_client().with_options(timeout=float(timeout), max_retries=3).chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
            **({"reasoning_effort": effort} if effort else {}),
        )
    except openai.AuthenticationError as e:
        raise LLMError(OPENAI_KEY_HELP) from e
    except openai.APITimeoutError as e:
        raise LLMError(f"OpenAI API 가 {timeout:.0f}초 안에 답하지 않았습니다.") from e
    except openai.OpenAIError as e:
        raise LLMError(f"OpenAI API 오류: {e}"[:500]) from e
    choice = resp.choices[0]
    if getattr(choice.message, "refusal", None):
        raise LLMError(f"OpenAI 가 이 요청에 답하지 않았습니다: {choice.message.refusal}"[:300])
    if choice.finish_reason == "length":
        raise LLMError("OpenAI 의 답이 길이 한도에서 잘렸습니다.")
    data = extract_json(choice.message.content or "")
    usage = getattr(resp, "usage", None)
    return data, {"backend": "openai", "model": model, "duration_s": round(time.time() - t0, 1),
                  "tokens_in": getattr(usage, "prompt_tokens", None),
                  "tokens_out": getattr(usage, "completion_tokens", None)}


def structured(system: str, user: str, schema: dict, *, purpose: str = "") -> tuple[dict, dict]:
    """한 번 묻고 스키마 모양의 JSON 을 받는다(provider() 가 고른 쪽으로, 키가 없으면 LLMError)."""
    if _need_provider() == "openai":
        data, meta = call_openai(system, user, schema)
    else:
        data, meta = call_claude(system, user, schema)
    tracing.emit("structured", purpose=purpose, **meta)
    return data, meta


# ---------------------------------------------------------------- 에이전트용 채팅 모델

# 대화 한 차례의 마감 시각(에이전트가 모델을 여러 번 부르므로, 한 차례 전체 시간을 묶는다)
_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar("llm_deadline", default=None)


@contextlib.contextmanager
def turn_deadline(seconds: float):
    token = _DEADLINE.set(time.time() + seconds)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def deadline_left() -> float | None:
    """이번 차례 마감까지 남은 초(마감이 없으면 None)."""
    d = _DEADLINE.get()
    return None if d is None else d - time.time()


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
            timeout = min(timeout, left)
            retries = 1 if left > 2 * timeout + 10 else 0  # SDK 는 시간 초과도 다시 하므로 두 번이 남은 시간에 들 때만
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


def _deadline_kwargs(kwargs: dict) -> dict:
    """OpenAI 에이전트 호출에 차례 마감에 맞춘 요청별 시간 초과를 넣는다(한 번 다시 하므로 남은 시간의 절반)."""
    left = deadline_left()
    if left is None:
        return kwargs
    if left < 10:
        raise LLMError("이번 대화 차례의 시간을 다 썼습니다")
    return {**kwargs, "timeout": min(180.0, left / 2)}


_openai_chat_cls = None


def _openai_chat():
    """ChatOpenAI 에 차례 마감을 더한 클래스(langchain_openai 는 쓸 때만 불러온다)."""
    global _openai_chat_cls
    if _openai_chat_cls is None:
        from langchain_openai import ChatOpenAI

        class DeadlineChatOpenAI(ChatOpenAI):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                res = super()._generate(messages, stop=stop, run_manager=run_manager, **_deadline_kwargs(kwargs))
                for g in res.generations:  # 기록(trace)·대화 기록의 backends 에 쓰인다
                    g.message.response_metadata["backend"] = "openai"
                return res

            def _stream(self, messages, stop=None, run_manager=None, **kwargs):
                return super()._stream(messages, stop=stop, run_manager=run_manager, **_deadline_kwargs(kwargs))

        _openai_chat_cls = DeadlineChatOpenAI
    return _openai_chat_cls


def chat_model() -> BaseChatModel:
    """에이전트에 넣을 채팅 모델(provider() 가 고른 쪽, 키가 없으면 LLMError). OpenAI 는 LangChain 의 ChatOpenAI.

    OpenAI 는 Responses API 로 부른다(GPT-6 대의 도구 호출은 Responses API 가 기준이다)."""
    if _need_provider() == "openai":
        return _openai_chat()(model=_openai_model(agent=True), timeout=180, max_retries=1, use_responses_api=True,
                              reasoning={"effort": OPENAI_AGENT_EFFORT} if OPENAI_AGENT_EFFORT else None)
    return ClaudeChat()
