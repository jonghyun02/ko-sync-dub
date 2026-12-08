"""시작 전 대화·대본 대화 에이전트가 같이 쓰는 부품.

LangChain 1.x create_agent(= LangGraph 의 ReAct 그래프: 모델 노드 ⇄ 도구 노드) 위에 미들웨어를 건다.
  ModelFallbackMiddleware   Gemma(Colab) 가 실패하면 claude -p 로 넘어감
  ContextEditingMiddleware  오래된 도구 결과는 지움(요약이 아니라 삭제, 토큰 회수)
  ModelCallLimitMiddleware  한 차례에 모델 호출 상한(무한 루프·비용 폭주 막기, 종료 조건을 코드에)
  ToolCallLimitMiddleware   한 차례에 도구 호출 상한
  dynamic_prompt            호출 때마다 지금 상태(영상·대본)로 시스템 프롬프트를 다시 만든다.
                            고정 규칙을 앞에, 바뀌는 상태를 뒤에 둬서 vLLM 접두부 캐시가 먹게 한다.
대화 기억은 화면 기록(chat.json)을 창(window)으로 잘라 메시지로 넣는다. 서버 알림·되돌리기 버튼처럼
에이전트 밖에서 생긴 일도 같은 기록에 있어서, 체크포인터 대신 이 기록을 단기 기억의 원본으로 쓴다.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Sequence

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ToolCallLimitMiddleware,
    dynamic_prompt,
    wrap_model_call,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

import llm
import tracing

HISTORY_MESSAGES = 12
MIN_CALL_S = 5.0   # 차례 마감까지 이보다 적게 남았으면 모델을 새로 부르지 않는다
LIMIT_PREFIX = "Model call limits exceeded"   # ModelCallLimitMiddleware 가 끝낼 때 넣는 내부 문구
LIMIT_REPLY = "요청을 이번 차례 안에 끝내지 못했어요. 조금 더 구체적으로 말씀해 주시겠어요?"


def history_messages(messages: list[dict], limit: int = HISTORY_MESSAGES) -> list[BaseMessage]:
    """chat.json 기록 → LangChain 메시지(최근 limit 개). 실제로 한 일(note·changes)은 답 뒤에 붙인다."""
    out: list[BaseMessage] = []
    for m in messages[-limit:]:
        text = str(m.get("text") or "")
        if m.get("role") == "user":
            out.append(HumanMessage(text))
            continue
        extra = []
        if m.get("note"):
            extra.append(f"(시스템 기록: {m['note']})")
        if m.get("changes"):
            ch = "; ".join(f"{c['id']}번 '{c['before']}' → '{c['after']}'" for c in m["changes"][:10])
            extra.append(f"(바꾼 줄: {ch})")
        if m.get("action") == "status":
            text = f"[알림] {text}"
        text = "\n".join([text, *extra]).strip()
        if out and isinstance(out[-1], AIMessage):  # 알림 뒤 답처럼 같은 역할이 이어지면 합친다(역할 교대를 강제하는 템플릿)
            out[-1] = AIMessage(f"{out[-1].content}\n{text}")
        else:
            out.append(AIMessage(text))
    # 모델에 따라 첫 메시지가 assistant 면 거부하므로 앞쪽 assistant 는 잘라 낸다
    while out and not isinstance(out[0], HumanMessage):
        out.pop(0)
    return out


def build_agent(tools: Sequence[Any], prompt_fn: Callable[[], str], *, thinking: bool = False,
                model_calls: int = 6, tool_calls: int = 8,
                model_override: BaseChatModel | None = None) -> tuple[Any, str]:
    """(에이전트 그래프, 주 모델 이름). model_override 는 오프라인 시험용(대본 모델)."""
    if model_override is not None:
        model, fallbacks = model_override, []
    else:
        model, fallbacks = llm.agent_models(thinking=thinking)

    @dynamic_prompt
    def system_prompt(request) -> str:  # noqa: ARG001
        return prompt_fn()

    @wrap_model_call
    def deadline_guard(request, handler):
        """모델(Gemma·claude 어느 쪽이든)을 부르기 전에 차례 마감을 본다. 넘었으면 대체 모델로도 가지 않고 멈춘다."""
        left = llm.deadline_left()
        if left is not None and left < MIN_CALL_S:
            raise llm.LLMError("이번 차례에 쓸 시간이 다 됐어요.")
        return handler(request)

    middleware: list[Any] = [deadline_guard, system_prompt]
    if fallbacks:
        middleware.append(ModelFallbackMiddleware(*fallbacks))
    middleware += [
        ContextEditingMiddleware(edits=[ClearToolUsesEdit(trigger=6000, keep=3, placeholder="[지난 도구 결과 지움]")]),
        ModelCallLimitMiddleware(run_limit=model_calls, exit_behavior="end"),
        ToolCallLimitMiddleware(run_limit=tool_calls, exit_behavior="continue"),
    ]
    agent = create_agent(model, tools=list(tools), middleware=middleware)
    name = getattr(model, "model_name", None) or getattr(model, "model", None) or type(model).__name__
    return agent, str(name)


def run_agent(agent: Any, messages: list[BaseMessage], *, agent_name: str, trace_path: Path | None,
              recursion_limit: int = 150, model_name: str = "", deadline_s: float = 600) -> dict:
    """에이전트를 한 차례 돌리고 {messages, final_text, used_tools, duration_s} 를 돌려준다.

    미들웨어의 before/after 훅도 그래프 단계로 세므로 LangGraph 재귀 한도는 넉넉히 둔다.
    실제 멈춤은 ModelCallLimitMiddleware·ToolCallLimitMiddleware 가 맡는다(종료 조건은 코드에)."""
    t0 = time.time()
    tracer = tracing.JsonlTracer(agent_name, trace_path)
    with tracing.use_sink(trace_path), llm.turn_deadline(deadline_s):
        tracing.emit("agent_start", agent=agent_name, model=model_name)
        result = agent.invoke({"messages": messages},
                              config={"callbacks": [tracer], "recursion_limit": recursion_limit})
        out_msgs = result.get("messages", [])
        new = out_msgs[len(messages):]
        used = [c["name"] for m in new if isinstance(m, AIMessage) for c in (m.tool_calls or [])]
        limited = any(isinstance(m, AIMessage) and str(m.content).startswith(LIMIT_PREFIX) for m in new)
        final = ""
        for m in reversed(new):
            if isinstance(m, AIMessage) and not m.tool_calls and str(m.content).strip():
                final = str(m.content).strip()
                break
        if final.startswith(LIMIT_PREFIX):
            final = LIMIT_REPLY
        backends = sorted({str((m.response_metadata or {}).get("backend") or "gemma") for m in new
                           if isinstance(m, AIMessage) and not str(m.content).startswith(LIMIT_PREFIX)})
        dur = round(time.time() - t0, 1)
        tracing.emit("agent_end", agent=agent_name, ms=round(dur * 1000), tools=used, backends=backends,
                     limited=limited)
    return {"messages": new, "final_text": final, "used_tools": used, "duration_s": dur, "backends": backends,
            "limited": limited,
            "tool_messages": [m for m in new if isinstance(m, ToolMessage)]}
