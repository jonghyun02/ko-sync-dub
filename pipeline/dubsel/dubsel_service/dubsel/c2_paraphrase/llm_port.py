"""LLM Port. Real 은 providers/, Mock 은 테스트 전용."""
from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

from ..common.config import repo_root


class LLMTransientError(Exception):
    """시간 초과·요청 제한·일시적 서버 오류 등 재시도하면 될 수 있는 오류."""


class LLMFatalError(Exception):
    """인증 실패·잘못된 요청 등 재시도해도 소용없는 오류."""


class LLMPort(ABC):
    """LLM 호출 Port.

    - generate: 프롬프트 -> 원문 응답 문자열
    - bind: 이후 호출이 어느 세그먼트·라운드 것인지 알려 줍니다(Mock 이 고정 응답을 고르는 데 사용, Real 은 무시)
    - warnings: 어댑터가 호출 중 남긴 경고(예: LLM_PARAM_UNSUPPORTED). drain_warnings 로 비웁니다.
    - usage_log: 호출마다 {"input_tokens", "output_tokens", ...} 기록
    """

    is_mock = False
    provider = "unknown"
    model = ""

    def __init__(self):
        self.warnings: list[str] = []
        self.usage_log: list[dict] = []

    @abstractmethod
    def generate(self, prompt: str, *, temperature: float, seed: int) -> str:
        """프롬프트 -> 원문 응답 문자열."""

    def bind(self, seg_id: Optional[str] = None, round: int = 0) -> None:  # noqa: A002
        return None

    def drain_warnings(self) -> list[str]:
        out, self.warnings = self.warnings, []
        return out

    def drain_usage(self) -> list[dict]:
        out, self.usage_log = self.usage_log, []
        return out


_ONE_BEST_RE = re.compile(r"^\[기준 번역\] (.*)$", re.M)


class MockLLM(LLMPort):
    """seg_id·round 별 고정 응답 사전, 호출 횟수 기록. 테스트 전용(is_mock = True).

    responses: {(seg_id, round): 응답} 또는 {seg_id: 응답}(round 0) 또는 {"*": 응답}.
      응답은 문자열 하나, 또는 호출 순서대로 쓰는 리스트(마지막 값 반복). 리스트 항목이 예외 객체/클래스이면
      그 예외를 던집니다(타임아웃 시험용). 응답 항목이 dict 이면 JSON 으로 직렬화합니다
      (후보 목록만 주려면 {"candidates": [...]} 로 감쌉니다. 최상위 list 는 '호출 순서별 응답 목록'으로 해석됩니다).
    키가 없으면 기준 번역에 접두어를 붙인 후보 n 개를 만들어 돌려줍니다(--mock-llm 실행 확인용).
    """

    is_mock = True
    provider = "mock"
    model = "mock"

    def __init__(self, responses: Optional[dict] = None):
        super().__init__()
        self.responses = dict(responses or {})
        self.calls: list[dict] = []
        self._seg_id: Optional[str] = None
        self._round = 0
        self._counters: dict = {}

    @property
    def n_calls(self) -> int:
        return len(self.calls)

    def bind(self, seg_id=None, round=0) -> None:  # noqa: A002
        self._seg_id, self._round = seg_id, round

    def _lookup(self):
        for key in ((self._seg_id, self._round), (self._seg_id, None), self._seg_id, "*"):
            if key in self.responses:
                return key, self.responses[key]
        return None, None

    def _default(self, prompt: str) -> str:
        m = _ONE_BEST_RE.search(prompt)
        base = m.group(1).strip() if m else "대사"
        prefixes = ["정말 ", "사실 ", "역시 ", "그냥 ", "아무튼 ", "어쨌든 ", "솔직히 ", "분명히 ", "결국 ", "원래 ",
                    "차라리 ", "혹시 "]
        return json.dumps({"candidates": [p + base for p in prefixes[:10]]}, ensure_ascii=False)

    def generate(self, prompt: str, *, temperature: float, seed: int) -> str:
        self.calls.append({"seg_id": self._seg_id, "round": self._round, "prompt": prompt,
                           "temperature": temperature, "seed": seed})
        key, resp = self._lookup()
        if key is None:
            out = self._default(prompt)
        elif isinstance(resp, list):  # 호출 순서대로 쓰는 응답 목록
            idx = self._counters.get(key, 0)
            self._counters[key] = idx + 1
            item = resp[min(idx, len(resp) - 1)]
            out = self._emit(item)
        else:
            out = self._emit(resp)
        self.usage_log.append({"input_tokens": len(prompt), "output_tokens": len(out), "mock": True})
        return out

    @staticmethod
    def _emit(item: Any) -> str:
        if isinstance(item, BaseException) or (isinstance(item, type) and issubclass(item, BaseException)):
            raise item if isinstance(item, BaseException) else item()
        if isinstance(item, (dict, list)):
            return json.dumps(item if isinstance(item, dict) else {"candidates": item}, ensure_ascii=False)
        return str(item)


def load_dotenv_value(name: str) -> Optional[str]:
    """환경변수에 없으면 저장소 루트(또는 워크트리 상위)의 .env 에서 읽습니다. 값은 로그에 남기지 않습니다."""
    v = os.environ.get(name)
    if v:
        return v
    here = repo_root()
    for d in [here, *here.parents][:6]:
        p = Path(d) / ".env"
        if p.is_file():
            try:
                for line in p.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, _, val = line.partition("=")
                    if k.strip() == name and val.strip():
                        return val.strip().strip('"').strip("'")
            except OSError:
                pass
    return None


def make_llm(cfg, mock: bool = False, mock_responses: Optional[dict] = None) -> LLMPort:
    """cfg.c2.provider 에 맞는 어댑터를 만듭니다. mock=True 면 MockLLM."""
    if mock:
        return MockLLM(mock_responses)
    provider = cfg.c2.provider
    if provider == "openai":
        from .providers.openai_provider import OpenAILLM
        return OpenAILLM(cfg)
    if provider == "anthropic":
        from .providers.anthropic_provider import AnthropicLLM
        return AnthropicLLM(cfg)
    if provider == "gemini":
        from .providers.gemini_provider import GeminiLLM
        return GeminiLLM(cfg)
    raise ValueError(f"알 수 없는 c2.provider: {provider!r} (anthropic|openai|gemini)")
