"""OpenAI 어댑터 (공식 openai SDK, Responses API).

설치된 SDK(openai 3.x)에서 확인한 시그니처: client.responses.create(model=, input=, reasoning={"effort":..},
temperature=, text={"format": {...}}, extra_body=, ...). seed 인자는 SDK 시그니처에 없어 extra_body 로 보냅니다.
모델이 temperature/seed/reasoning/구조화 출력을 받지 않으면(400) 그 인자를 빼고 다시 요청하고
경고 LLM_PARAM_UNSUPPORTED:<인자> 를 남깁니다. 결정성은 캐시로 보장합니다.
"""
from __future__ import annotations

import logging
import time

from ..llm_port import LLMFatalError, LLMPort, LLMTransientError, load_dotenv_value

log = logging.getLogger(__name__)

LLM_PARAM_UNSUPPORTED = "LLM_PARAM_UNSUPPORTED"

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"candidates": {"type": "array", "items": {"type": "string"}}},
    "required": ["candidates"],
    "additionalProperties": False,
}


class OpenAILLM(LLMPort):
    provider = "openai"

    def __init__(self, cfg):
        super().__init__()
        self.model = cfg.c2.model
        self.reasoning_effort = cfg.c2.reasoning_effort
        self.timeout_s = float(cfg.c2.get("timeout_s", 120.0))
        env_name = cfg.c2.api_key_env
        key = load_dotenv_value(env_name)
        if not key:
            raise LLMFatalError(f"API 키가 없습니다: 환경변수 또는 .env 의 {env_name}")
        try:
            import openai  # noqa: F401
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover
            raise LLMFatalError("openai 패키지가 없습니다: requirements/c2.txt 설치 필요") from e
        # 재시도는 상위(paraphrase_segment)의 지수 백오프가 맡습니다.
        self.client = OpenAI(api_key=key, max_retries=0, timeout=self.timeout_s)
        self._dropped: set[str] = set()
        self._use_schema = True

    # -- 요청 --
    def _kwargs(self, prompt, temperature, seed) -> dict:
        kw: dict = {"model": self.model, "input": prompt}
        if "reasoning" not in self._dropped and self.reasoning_effort:
            kw["reasoning"] = {"effort": self.reasoning_effort}
        if "temperature" not in self._dropped:
            kw["temperature"] = temperature
        if "seed" not in self._dropped:
            kw["extra_body"] = {"seed": seed}
        if self._use_schema:
            kw["text"] = {"format": {"type": "json_schema", "name": "c2_candidates", "strict": True,
                                     "schema": RESPONSE_SCHEMA}}
        return kw

    def _note_drop(self, what: str, detail: str) -> None:
        self.warnings.append(f"{LLM_PARAM_UNSUPPORTED}:{what}")
        log.warning("%s 모델 %s 이(가) %s 인자를 받지 않아 빼고 다시 요청합니다: %s",
                    LLM_PARAM_UNSUPPORTED, self.model, what, detail[:200])

    def generate(self, prompt: str, *, temperature: float, seed: int) -> str:
        import openai

        for _ in range(6):
            kw = self._kwargs(prompt, temperature, seed)
            t0 = time.perf_counter()
            try:
                resp = self.client.responses.create(**kw)
            except openai.BadRequestError as e:
                msg = str(e)
                low = msg.lower()
                changed = False
                for name in ("temperature", "seed", "reasoning"):
                    if name in low and name not in self._dropped and (name != "seed" or "extra_body" in kw):
                        self._dropped.add(name)
                        self._note_drop(name, msg)
                        changed = True
                if self._use_schema and any(k in low for k in ("json_schema", "text.format", "structured", "response_format")):
                    self._use_schema = False
                    self._note_drop("json_schema", msg)
                    changed = True
                if not changed:
                    raise LLMFatalError(f"OpenAI 요청 거부(400): {msg[:300]}") from e
                continue
            except (openai.APITimeoutError, openai.APIConnectionError, openai.RateLimitError,
                    openai.InternalServerError) as e:
                raise LLMTransientError(f"{type(e).__name__}: {str(e)[:200]}") from e
            except openai.APIStatusError as e:
                raise LLMFatalError(f"OpenAI 오류 {getattr(e, 'status_code', '?')}: {str(e)[:300]}") from e
            dt = time.perf_counter() - t0
            usage = getattr(resp, "usage", None)
            self.usage_log.append({
                "model": self.model,
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "reasoning_tokens": getattr(getattr(usage, "output_tokens_details", None), "reasoning_tokens", None),
                "duration_s": round(dt, 3),
                "dropped_params": sorted(self._dropped),
                "structured": self._use_schema,
            })
            return resp.output_text or ""
        raise LLMFatalError("OpenAI 요청: 인자 제거 재시도 한도 초과")
