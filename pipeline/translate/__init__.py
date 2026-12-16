"""Stage 3 번역: 번역단(대본 전체를 한 번에) + 검사단(CED → CETC → 수정). 코드는 translator.py, 프롬프트는 prompts/.

서버(server/worker.py 의 stage_translate)는 translator.run 을 부릅니다.
"""

from __future__ import annotations

import re

from ..config import ACRONYM_SYL


def count_ko_syllables(text: str | None) -> int:
    """소리 내어 읽을 때의 한국어 음절 수(숫자·영어·% 도 읽는 소리로 셈). 대본 보기의 줄별 음절 수에 씁니다."""
    s = str(text or "").strip()
    total = s.count("%") * 3
    s = s.replace("%", " ")
    for m in re.finditer(r"\d+", s):
        total += max(1, int(round(len(m.group(0)) * 1.5)))
    for m in re.finditer(r"[A-Za-z]+", s):
        w = m.group(0)
        total += ACRONYM_SYL.get(w.upper(), len(w))
    total += len(re.findall(r"[가-힣]", s))
    return total
