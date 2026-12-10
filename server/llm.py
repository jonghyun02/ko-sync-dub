"""LLM 백엔드를 한 곳에 모은다.

우선: OpenAI 호환 서버(예: Colab 에서 vLLM 으로 띄운 Gemma 4). 주소·키·모델은 server/llm.json
      ({"backend": "openai", "base_url": ".../v1", "api_key": "...", "model": "..."})
대체: claude -p (구독 로그인). llm.json 이 없거나, Gemma 서버가 꺼져 있거나, 호출이 실패하면 여기로 넘어간다.

쓰는 곳
  structured(system, user, schema)   한 번 묻고 JSON 받기(번역 후보·지침·점검·합성 검사의 줄이기)
  agent_models()                     에이전트용 LangChain 채팅 모델과 대체 모델 목록
                                     (create_agent(model=…) 와 ModelFallbackMiddleware(*대체) 에 넣는다)
  ClaudeCLIChat                      claude -p 를 LangChain 채팅 모델로 감싼 것(도구 호출은 JSON 으로 흉내)

llm.json 은 호출할 때마다 다시 읽는다. Colab 을 새로 켜서 주소가 바뀌어도 서버를 다시 켤 필요가 없다.
환경변수가 있으면 파일보다 앞선다: DUBAPP_LLM_BACKEND(openai|claude) DUBAPP_LLM_URL DUBAPP_LLM_KEY DUBAPP_LLM_MODEL
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

import tracing
from config import APP_DIR, CLAUDE_MODEL, CLAUDE_TIMEOUT_S
from jsonio import read_json

CONFIG_PATH = Path(os.environ.get("DUBAPP_LLM_CONFIG", str(APP_DIR / "llm.json")))
DEFAULTS: dict[str, Any] = {
    "backend": "claude",          # openai = vLLM(Gemma) 우선, claude = claude -p 만
    "base_url": "",
    "api_key": "",
    "model": "",
    "fallback": "claude",         # openai 가 안 될 때 넘어갈 곳(none 이면 넘어가지 않고 실패)
    "timeout_s": 120,
    "temperature": 0.4,
    # 요청마다 생각(thinking)을 켜고 끄는 vLLM 인자. 모델·버전마다 이름이 달라 llm.json 에서 바꿀 수 있게 둔다.
    "thinking": {"on": {"chat_template_kwargs": {"enable_thinking": True}},
                 "off": {"chat_template_kwargs": {"enable_thinking": False}}},
}
HEALTH_OK_TTL = 60.0     # 살아 있다고 본 뒤 이만큼은 다시 묻지 않는다
HEALTH_BAD_TTL = 20.0    # 죽어 있다고 본 뒤 이만큼은 바로 대체로 간다(매번 시간 초과를 기다리지 않게)


class LLMError(RuntimeError):
    pass


# ---------------------------------------------------------------- 설정

def settings() -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in (read_json(CONFIG_PATH) or {}).items() if v is not None})
    env = {"backend": "DUBAPP_LLM_BACKEND", "base_url": "DUBAPP_LLM_URL", "api_key": "DUBAPP_LLM_KEY",
           "model": "DUBAPP_LLM_MODEL"}
    for k, name in env.items():
        if os.environ.get(name):
            cfg[k] = os.environ[name].strip()
    cfg["backend"] = str(cfg.get("backend") or "claude").lower()
    if cfg["backend"] == "openai" and not (cfg.get("base_url") and cfg.get("model")):
        cfg["backend"] = "claude"  # 주소·모델이 없으면 Gemma 를 쓸 수 없다
    cfg["base_url"] = str(cfg.get("base_url") or "").rstrip("/")
    return cfg


def thinking_extra(cfg: dict, thinking: bool) -> dict:
    t = cfg.get("thinking") or {}
    return dict(t.get("on" if thinking else "off") or {})


def describe() -> str:
    """사람에게 보여 줄 한 줄(서버 시작 안내·상태 API)."""
    cfg = settings()
    if cfg["backend"] == "openai":
        return f"Gemma 서버 {cfg['base_url']} ({cfg['model']}), 안 되면 {cfg['fallback']}"
    return f"claude -p ({CLAUDE_MODEL})"


# ---------------------------------------------------------------- Gemma(vLLM) 살아 있는지

_health: dict[str, tuple[float, bool]] = {}
_health_lock = threading.Lock()


def _probe(cfg: dict) -> bool:
    req = urllib.request.Request(f"{cfg['base_url']}/models",
                                 headers={"Authorization": f"Bearer {cfg.get('api_key') or 'EMPTY'}"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def openai_ready(cfg: dict) -> bool:
    key = cfg["base_url"]
    with _health_lock:
        t, ok = _health.get(key, (0.0, False))
        if time.time() - t < (HEALTH_OK_TTL if ok else HEALTH_BAD_TTL):
            return ok
    ok = _probe(cfg)
    with _health_lock:
        _health[key] = (time.time(), ok)
    if not ok:
        tracing.emit("llm_unreachable", base_url=key)
    return ok


def mark_unhealthy(cfg: dict) -> None:
    with _health_lock:
        _health[cfg["base_url"]] = (time.time(), False)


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


# ---------------------------------------------------------------- claude -p

def call_claude(system: str, user: str, schema: dict, model: str = CLAUDE_MODEL,
                timeout: int = CLAUDE_TIMEOUT_S, attempts: int = 3) -> tuple[dict, dict]:
    """claude -p 를 도구 없이 한 번 부르고 (구조화 출력, 메타) 를 돌려준다.

    system 은 명령줄 인자로 가므로 짧아야 한다(Windows 명령줄은 32,767자까지). 긴 내용은 user(표준 입력)로."""
    exe = shutil.which("claude")
    if not exe:
        raise LLMError("claude CLI 를 찾을 수 없습니다. Claude Code 설치와 로그인을 확인하세요.")
    cmd = [
        exe, "-p", "--model", model,
        "--safe-mode",            # 사용자 CLAUDE.md·훅·플러그인·메모리를 읽지 않음(로그인은 유지)
        "--effort", "medium",     # 전역 설정이 xhigh 면 몇 배 느려짐
        "--tools", "",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--system-prompt", system,
        "--output-format", "json",
        "--json-schema", json.dumps(schema, ensure_ascii=False),
    ]
    # 구독 로그인으로 쓴다. API 키가 환경에 있으면 CLI 가 그쪽으로 과금하므로 뺀다.
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "ANTHROPIC_API_KEY")}
    last_err: Exception | None = None
    proc = None
    for attempt in range(max(1, attempts)):  # 과부하·사용량 제한·시간 초과 같은 일시 오류는 기다렸다 다시
        if attempt:
            time.sleep(15 * attempt)
        try:
            proc = subprocess.run(cmd, input=user, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", env=env, timeout=timeout, cwd=tempfile.gettempdir())
        except subprocess.TimeoutExpired:
            last_err = LLMError(f"claude 응답 시간 초과({timeout}초)")
            continue
        except OSError as e:  # 명령줄이 너무 길거나(WinError 206) 실행 파일 문제: 다시 해도 같다
            raise LLMError(f"claude 를 실행하지 못했습니다: {e}") from e
        if proc.returncode != 0:
            last_err = LLMError(f"claude 실패(exit {proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}")
            continue
        break
    else:
        assert last_err is not None
        raise last_err
    assert proc is not None
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise LLMError(f"claude 출력 해석 실패: {proc.stdout[:300]}") from e
    if payload.get("is_error"):
        raise LLMError(f"claude 오류: {payload.get('result')}")
    data = payload.get("structured_output")
    if not isinstance(data, dict):
        data = extract_json(payload.get("result") or "")
    meta = {
        "backend": "claude", "model": model,
        "cost_usd": payload.get("total_cost_usd"),
        "duration_s": round((payload.get("duration_ms") or 0) / 1000, 1),
    }
    return data, meta


# ---------------------------------------------------------------- Gemma(vLLM) 구조화 출력

def _openai_client(cfg: dict):
    from openai import OpenAI

    return OpenAI(base_url=cfg["base_url"], api_key=cfg.get("api_key") or "EMPTY",
                  timeout=float(cfg.get("timeout_s") or 120), max_retries=1)


def _openai_structured(cfg: dict, system: str, user: str, schema: dict, thinking: bool) -> tuple[dict, dict]:
    t0 = time.time()
    resp = _openai_client(cfg).chat.completions.create(
        model=cfg["model"],
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        # vLLM 구조화 출력: 스키마에 맞는 JSON 만 나오게 디코딩을 묶는다
        response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
        temperature=float(cfg.get("temperature", 0.4)),
        extra_body=thinking_extra(cfg, thinking),
    )
    msg = resp.choices[0].message
    data = extract_json(msg.content or "")
    usage = getattr(resp, "usage", None)
    return data, {"backend": "gemma", "model": cfg["model"], "duration_s": round(time.time() - t0, 1),
                  "tokens_in": getattr(usage, "prompt_tokens", None),
                  "tokens_out": getattr(usage, "completion_tokens", None)}


def structured(system: str, user: str, schema: dict, *, thinking: bool = False, purpose: str = "") -> tuple[dict, dict]:
    """한 번 묻고 스키마 모양의 JSON 을 받는다. Gemma 가 안 되면 claude 로 넘어간다."""
    cfg = settings()
    fell_back = ""
    if cfg["backend"] == "openai":
        if openai_ready(cfg):
            try:
                data, meta = _openai_structured(cfg, system, user, schema, thinking)
                tracing.emit("structured", purpose=purpose, **meta)
                return data, meta
            except Exception as e:  # noqa: BLE001  연결 끊김·시간 초과·이상한 답: 대체로 넘어간다
                mark_unhealthy(cfg)
                fell_back = f"{type(e).__name__}: {e}"[:300]
                print(f"[LLM] Gemma 호출 실패, 대체로 넘어감: {fell_back}", flush=True)
        else:
            fell_back = "Gemma 서버에 연결되지 않음"
        if cfg.get("fallback") != "claude":
            raise LLMError(f"Gemma 를 쓸 수 없고 대체도 꺼져 있습니다: {fell_back}")
    data, meta = call_claude(system, user, schema)
    if fell_back:
        meta["fallback_from"] = "gemma"
        meta["fallback_reason"] = fell_back
    tracing.emit("structured", purpose=purpose, **meta)
    return data, meta


# ---------------------------------------------------------------- 에이전트용 채팅 모델

CLI_SYSTEM = ("입력 JSON 의 system 이 당신의 시스템 프롬프트(역할·규칙·지금 상태·도구 사용 방법)이고, conversation 이 "
              "지금까지의 대화입니다. system 의 지시를 따라 conversation 의 마지막 말에 대한 다음 행동을 정하세요.")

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


TOOL_PROTOCOL = """

[도구 사용 방법]
아래 tools 의 도구를 쓸 수 있습니다. 도구를 부르려면 tool_calls 에 name 과 arguments_json(인자를 담은 JSON 객체 글)을 넣으세요.
서로 기대지 않는 조회 도구는 한 번에 여러 개 불러도 되지만, 대본을 바꾸는 도구는 한 번에 하나만 부르세요.
도구 결과는 다음 차례에 conversation 의 tool 항목으로 옵니다.
도구가 더 필요 없으면 tool_calls 를 빈 목록으로 두고 reply 에 사용자에게 할 최종 답을 쓰세요.
tools:
"""


def _render_transcript(messages: Sequence[BaseMessage]) -> tuple[str, list[dict]]:
    system_parts: list[str] = []
    convo: list[dict] = []
    for m in messages:
        text = m.content if isinstance(m.content, str) else json.dumps(m.content, ensure_ascii=False)
        if isinstance(m, SystemMessage):
            system_parts.append(text)
        elif isinstance(m, HumanMessage):
            convo.append({"role": "user", "text": text})
        elif isinstance(m, AIMessage):
            item: dict[str, Any] = {"role": "assistant", "text": text}
            if m.tool_calls:
                item["tool_calls"] = [{"id": c.get("id"), "name": c["name"], "args": c.get("args", {})}
                                      for c in m.tool_calls]
            convo.append(item)
        elif isinstance(m, ToolMessage):
            convo.append({"role": "tool", "tool_call_id": m.tool_call_id, "name": getattr(m, "name", ""),
                          "result": text})
        else:
            convo.append({"role": getattr(m, "type", "other"), "text": text})
    return "\n\n".join(system_parts), convo


class ClaudeCLIChat(BaseChatModel):
    """claude -p 를 LangChain 채팅 모델로 쓴다(대체용).

    claude -p 는 도구를 우리 쪽에서 돌려야 하므로, 도구 목록을 프롬프트에 넣고 '부를 도구'를 JSON 스키마로 받는다.
    LangChain 에는 보통의 tool_calls 로 돌려주므로 create_agent·ToolNode 가 그대로 돌아간다.
    """

    model: str = CLAUDE_MODEL
    timeout_s: int = 180     # 한 번 부르기(대화 한 차례 전체는 turn_deadline 이 묶음)

    @property
    def _llm_type(self) -> str:
        return "claude-cli"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model}

    def bind_tools(self, tools: Sequence[Any], *, tool_choice: Any = None, **kwargs: Any):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], tool_choice=tool_choice, **kwargs)

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: CallbackManagerForLLMRun | None = None, tools: list[dict] | None = None,
                  tool_choice: Any = None, **kwargs: Any) -> ChatResult:
        system, convo = _render_transcript(messages)
        names = [t["function"]["name"] for t in tools or []]
        if names:
            specs = [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
                      "parameters": t["function"].get("parameters", {})} for t in tools or []]
            system = system + TOOL_PROTOCOL + json.dumps(specs, ensure_ascii=False, indent=1)
            schema = {
                "type": "object",
                "properties": {
                    "reply": {"type": "string"},
                    "tool_calls": {"type": "array", "items": {
                        "type": "object",
                        "properties": {"name": {"type": "string", "enum": names}, "arguments_json": {"type": "string"}},
                        "required": ["name", "arguments_json"]}},
                },
                "required": ["reply", "tool_calls"],
            }
        else:
            schema = {"type": "object", "properties": {"reply": {"type": "string"}}, "required": ["reply"]}
        timeout, attempts = self.timeout_s, 2
        deadline = _DEADLINE.get()
        if deadline is not None:
            left = deadline - time.time()
            if left < 10:
                raise LLMError("이번 대화 차례의 시간을 다 썼습니다")
            timeout = int(min(timeout, left))
            attempts = 2 if left > 2 * timeout + 20 else 1
        # 대본·도구 명세가 든 시스템 글은 길어서 명령줄이 아니라 표준 입력으로 보낸다
        data, meta = call_claude(CLI_SYSTEM, json.dumps({"system": system or "", "conversation": convo},
                                                        ensure_ascii=False, indent=1),
                                 schema, model=self.model, timeout=timeout, attempts=attempts)
        calls = []
        for c in data.get("tool_calls") or []:
            if not isinstance(c, dict) or c.get("name") not in names:
                continue
            try:
                args = json.loads(c.get("arguments_json") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"name": c["name"], "args": args if isinstance(args, dict) else {},
                          "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"})
        msg = AIMessage(content=str(data.get("reply") or ""), tool_calls=calls,
                        response_metadata={"backend": "claude", "model_name": f"claude-cli:{self.model}",
                                           "duration_s": meta.get("duration_s")})
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _gemma_chat(cfg: dict, thinking: bool) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=cfg["model"], base_url=cfg["base_url"], api_key=cfg.get("api_key") or "EMPTY",
                      timeout=float(cfg.get("timeout_s") or 120), max_retries=1,
                      temperature=float(cfg.get("temperature", 0.4)), extra_body=thinking_extra(cfg, thinking))


def agent_models(thinking: bool = False) -> tuple[BaseChatModel, list[BaseChatModel]]:
    """(주 모델, 대체 모델들). Gemma 가 살아 있으면 Gemma 를 주 모델로, claude 를 대체로 둔다."""
    cfg = settings()
    if cfg["backend"] == "openai" and openai_ready(cfg):
        fallbacks = [ClaudeCLIChat()] if cfg.get("fallback") == "claude" else []
        return _gemma_chat(cfg, thinking), fallbacks
    if cfg["backend"] == "openai" and cfg.get("fallback") != "claude":
        raise LLMError("Gemma 서버에 연결되지 않고 대체도 꺼져 있습니다.")
    return ClaudeCLIChat(), []
