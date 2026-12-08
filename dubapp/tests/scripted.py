"""오프라인 시험용 가짜 채팅 모델: 미리 적어 둔 답(도구 호출 포함)을 차례로 돌려준다.

먼작귀 미니프로젝트의 ScriptedLLM 과 같은 생각: LLM 없이 그래프·도구·상한·상태 처리가 맞는지만 본다.
"""

from __future__ import annotations

import uuid
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def call(name: str, **args: Any) -> dict:
    return {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}


class ScriptedChat(BaseChatModel):
    script: list[Any]
    seen: list[list[BaseMessage]] = []
    systems: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any):
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        self.seen.append(list(messages))
        self.systems.append(next((str(m.content) for m in messages if m.type == "system"), ""))
        if not self.script:
            raise AssertionError("대본에 남은 답이 없는데 모델을 또 불렀습니다")
        step = self.script.pop(0)
        if isinstance(step, str):
            msg = AIMessage(step)
        elif isinstance(step, list):
            msg = AIMessage("", tool_calls=step)
        else:
            msg = step
        msg.response_metadata = {"backend": "scripted"}
        return ChatResult(generations=[ChatGeneration(message=msg)])
