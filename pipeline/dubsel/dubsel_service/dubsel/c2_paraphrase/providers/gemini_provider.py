"""Gemini 어댑터 (공식 google-genai SDK, generate_content).

OpenAI 어댑터와 같은 동작을 합니다: 모델이 temperature/seed/구조화 출력(response_schema)을 받지 않으면(HTTP 400)
그 인자를 빼고 다시 요청하고 경고 LLM_PARAM_UNSUPPORTED:<인자> 를 남깁니다. 결정성은 캐시로 보장합니다.
- 응답은 JSON({"candidates": [...]})로 요청합니다(response_mime_type=application/json + response_schema).
- 오류 분류: 429·5xx·시간 초과·연결 오류 = LLMTransientError(상위 백오프가 재시도), 그 밖의 4xx = LLMFatalError.
- c2.reasoning_effort 는 쓰지 않습니다(Gemini 의 thinking 설정은 모델마다 달라 이 어댑터는 건드리지 않음).
- 키: 환경변수 또는 .env 의 c2.api_key_env (값은 로그에 남기지 않습니다).
"""
from __future__ import annotations

import logging
import time

from ..llm_port import LLMFatalError, LLMPort, LLMTransientError, load_dotenv_value

log = logging.getLogger(__name__)

LLM_PARAM_UNSUPPORTED = "LLM_PARAM_UNSUPPORTED"

# Gemini 의 response_schema 는 additionalProperties 를 받지 않습니다.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"candidates": {"type": "array", "items": {"type": "string"}}},
    "required": ["candidates"],
}


class GeminiLLM(LLMPort):
    provider = "gemini"

    def __init__(self, cfg):
        super().__init__()
        self.model = cfg.c2.model
        self.timeout_s = float(cfg.c2.get("timeout_s", 120.0))
        env_name = cfg.c2.api_key_env
        key = load_dotenv_value(env_name)
        if not key:
            raise LLMFatalError(f"API 키가 없습니다: 환경변수 또는 .env 의 {env_name}")
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:  # pragma: no cover
            raise LLMFatalError("google-genai 패키지가 없습니다: requirements/c2.txt 설치 필요") from e
        self._types = types
        # 재시도는 상위(paraphrase_segment)의 지수 백오프가 맡습니다. timeout 단위는 밀리초.
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(self.timeout_s * 1000)))
        self._dropped: set[str] = set()
        self._use_schema = True

    # -- 요청 --
    def _config(self, temperature, seed):
        kw: dict = {}
        if "temperature" not in self._dropped:
            kw["temperature"] = temperature
        if "seed" not in self._dropped:
            kw["seed"] = int(seed)
        kw["response_mime_type"] = "application/json"
        if self._use_schema:
            kw["response_schema"] = RESPONSE_SCHEMA
        return self._types.GenerateContentConfig(**kw)

    def _note_drop(self, what: str, detail: str) -> None:
        self.warnings.append(f"{LLM_PARAM_UNSUPPORTED}:{what}")
        log.warning("%s 모델 %s 이(가) %s 인자를 받지 않아 빼고 다시 요청합니다: %s",
                    LLM_PARAM_UNSUPPORTED, self.model, what, detail[:200])

    def generate(self, prompt: str, *, temperature: float, seed: int) -> str:
        import httpx
        from google.genai import errors

        for _ in range(6):
            cfg = self._config(temperature, seed)
            t0 = time.perf_counter()
            try:
                resp = self.client.models.generate_content(model=self.model, contents=prompt, config=cfg)
            except errors.ClientError as e:
                code = getattr(e, "code", None)
                msg = str(e)
                if code == 429:
                    raise LLMTransientError(f"요청 제한(429): {msg[:200]}") from e
                if code == 400:
                    low = msg.lower()
                    changed = False
                    for name in ("temperature", "seed"):
                        if name in low and name not in self._dropped:
                            self._dropped.add(name)
                            self._note_drop(name, msg)
                            changed = True
                    if self._use_schema and any(k in low for k in ("response_schema", "responseschema", "response_mime_type",
                                                                    "json mode", "schema")):
                        self._use_schema = False
                        self._note_drop("json_schema", msg)
                        changed = True
                    if changed:
                        continue
                raise LLMFatalError(f"Gemini 요청 거부({code}): {msg[:300]}") from e
            except errors.ServerError as e:
                raise LLMTransientError(f"Gemini 서버 오류 {getattr(e, 'code', '?')}: {str(e)[:200]}") from e
            except (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError, TimeoutError, ConnectionError) as e:
                raise LLMTransientError(f"{type(e).__name__}: {str(e)[:200]}") from e
            dt = time.perf_counter() - t0
            um = getattr(resp, "usage_metadata", None)
            self.usage_log.append({
                "model": self.model,
                "input_tokens": getattr(um, "prompt_token_count", None),
                "output_tokens": getattr(um, "candidates_token_count", None),
                "reasoning_tokens": getattr(um, "thoughts_token_count", None),
                "duration_s": round(dt, 3),
                "dropped_params": sorted(self._dropped),
                "structured": self._use_schema,
            })
            return resp.text or ""
        raise LLMFatalError("Gemini 요청: 인자 제거 재시도 한도 초과")
