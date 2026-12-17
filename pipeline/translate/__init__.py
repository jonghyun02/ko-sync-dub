"""Stage 3 번역: 번역단(대본 전체를 한 번에) + 검사단(CED → CETC → 수정). 코드는 translator.py, 프롬프트는 prompts/.

서버(server/worker.py 의 stage_translate)는 translator.run 을 부릅니다.
"""

from __future__ import annotations
