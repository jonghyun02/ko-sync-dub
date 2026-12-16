"""Claude API 키 확인과 안내 글.

키는 환경변수(도커는 .env)의 ANTHROPIC_API_KEY. 실제 호출은 번역 단계(pipeline/translate 의 translator.Claude)가 합니다.
"""

from __future__ import annotations

import os

from config import CLAUDE_MODEL

NO_KEY_HELP = "API 키가 없습니다. .env(도커) 또는 환경변수에 ANTHROPIC_API_KEY 를 넣어 주세요."
KEY_HELP = "Claude API 키가 맞지 않습니다. .env(도커) 또는 환경변수의 ANTHROPIC_API_KEY 를 확인해 주세요."


def describe() -> str:
    """사람에게 보여 줄 한 줄(서버 시작 안내·상태 API)."""
    if os.environ.get("ANTHROPIC_API_KEY", "").strip():
        return f"Claude API (번역 {CLAUDE_MODEL})"
    return "API 키 없음(.env 에 ANTHROPIC_API_KEY 를 넣어 주세요)"
