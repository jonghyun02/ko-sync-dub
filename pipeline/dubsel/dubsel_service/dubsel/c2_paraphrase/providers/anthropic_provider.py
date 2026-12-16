"""Anthropic 어댑터 (미구현: 현재 사용자는 OpenAI 를 씁니다)."""
from __future__ import annotations

from ..llm_port import LLMPort


class AnthropicLLM(LLMPort):
    provider = "anthropic"

    def __init__(self, cfg):
        raise NotImplementedError("anthropic 어댑터는 구현하지 않았다(c2.provider=openai 사용)")

    def generate(self, prompt: str, *, temperature: float, seed: int) -> str:  # pragma: no cover
        raise NotImplementedError
