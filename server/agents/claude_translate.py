"""3단계 번역 후보를 LLM(우선 Colab 의 Gemma 4, 안 되면 claude CLI)으로 만든다.

pipeline/translate.py 는 Anthropic API 키로 문장마다 따로 묻는다. 여기서는 같은 함수 자리
(`translate_all_segments_with_claude`)를 바꿔 끼워서, 여러 문장을 앞뒤 문맥과 함께 한 번에
묻고 문장마다 후보 3개(목표 음절 -2, 0, +2)를 받는다. 후보를 고르는 리랭커는 pipeline/translate.py 것 그대로.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import fewshot
import llm
from config import CLAUDE_CHUNK, CLAUDE_MODEL, CLAUDE_PARALLEL
from jsonio import read_json, write_json_atomic
from llm import LLMError, call_claude  # noqa: F401  (옛 import 자리: call_claude 는 llm.py 로 옮김)

SYSTEM_PROMPT = """당신은 영어 영상을 한국어로 더빙하는 전문 더빙 작가입니다.
눈으로 읽는 자막이 아니라 성우가 소리 내어 말할 한국어 대사를 씁니다.

규칙
1. 앞뒤 문맥을 보고 화자와 상황(강연, 대화, 설명, 인터뷰)에 맞는 말투를 고르고, 한 영상 안에서 일관되게 유지하세요. 줄마다 해요체와 하십시오체가 바뀌지 않게 하세요.
2. 같은 용어와 이름은 영상 전체에서 같은 한국어로 쓰세요. 고유명사는 한국어 발음 표기로 쓰세요.
3. 번역투를 피하고 입에 붙는 구어체로 쓰세요. 숫자와 기호는 읽는 소리대로 한글로 풀어 쓰세요.
4. 원문 한 줄이 문장 중간에서 끊겨 다음 줄로 이어지면, 한국어도 그 줄 시간 안에 말할 만큼만 담되 이어 들었을 때 자연스럽게 하세요.
5. 각 줄마다 후보 3개를 쓰세요. 소리 내어 읽을 때의 음절 수가 target_syllables 의 세 값(짧게, 기준, 길게)에 각각 맞도록 길이를 조절하세요.
6. context 줄은 참고용입니다. lines 에 있는 줄만 번역해서 id 를 그대로 돌려주세요.
7. 줄에 fix_request 가 있으면 previous_ko 의 그 문제를 고친 후보를 쓰세요. 고칠 점 말고는 previous_ko 를 크게 바꾸지 마세요.
   neighbors 는 바로 앞뒤 줄의 원문과 지금 한국어입니다. 문장이 줄에 걸쳐 이어지면 옆 줄과 내용이 겹치거나 빠지지 않게 하세요.
8. glossary_notes 의 용어는 note 의 조건에 맞을 때만 그 한국어로 쓰세요. 같은 영어 낱말이 조건과 다른 뜻이면(예: 인물 이름이 아니라 물건) 뜻대로 옮기세요. 받아쓰기가 이름을 소문자로 적었을 수 있습니다.
9. examples 는 이 영상이나 같은 채널에서 사용자가 확정한 번역입니다. 이름, 호칭, 용어를 옮기는 방식은 예시를 따르되, 말투는 style_request 가 있으면 그것을 따르세요. 예시 문장을 그대로 베끼지는 마세요."""

SCHEMA = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "candidates": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 3,
                        "maxItems": 3,
                    },
                },
                "required": ["id", "candidates"],
            },
        }
    },
    "required": ["lines"],
}

DELTAS = (-2, 0, 2)  # pipeline/translate.py sampling_plan 과 같은 음절 폭
CONTEXT_LINES = 8


class TranslateError(LLMError):
    pass


def cached_claude(cache_dir: Path | None, system: str, user: str, schema: dict, model: str = CLAUDE_MODEL,
                  salt: str = "", complete: Callable[[dict], bool] | None = None,
                  purpose: str = "") -> tuple[dict, dict]:
    """같은 요청을 이미 받아 뒀으면 다시 묻지 않는다(중간에 끊긴 작업을 이어 할 때).

    이름은 옛것 그대로지만 이제 llm.structured 를 부른다: llm.json 에 Gemma 서버가 있으면 Gemma, 없거나 실패하면 claude.
    salt 는 번역 세대 번호다. 번역을 새로 시작할 때마다 바뀌므로, 같은 스타일로 다시 번역해도 새로 묻고,
    이어 할 때만 같은 세대의 답을 다시 쓴다. complete 가 거짓인 답(문장을 빠뜨린 답 등)은 저장하지 않는다.
    model 인자는 캐시 열쇠에만 남는다(옛 캐시와 겹치지 않게).
    """
    h = hashlib.sha1((system + model + salt + user).encode("utf-8")).hexdigest()[:16]
    cache = cache_dir / f"cache_{h}.json" if cache_dir is not None else None
    if cache is not None:
        saved = read_json(cache)
        if saved and isinstance(saved.get("response"), dict):
            return saved["response"], dict(saved.get("meta") or {}, cached=True)
    data, meta = llm.structured(system, user, schema, purpose=purpose)
    if cache is not None and (complete is None or complete(data)):
        cache.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(cache, {"request": json.loads(user), "response": data, "meta": meta})
    return data, meta


def _neighbors(all_segs: list[dict], seg_id: int, n: int = 2) -> list[dict]:
    """고칠 줄의 바로 앞뒤 n줄(원문과 지금 한국어)."""
    i = next(k for k, s in enumerate(all_segs) if s["segment_id"] == seg_id)
    out = []
    for s in all_segs[max(0, i - n) : i] + all_segs[i + 1 : i + 1 + n]:
        out.append({"id": s["segment_id"], "en": s["source_en"], "ko": s.get("translated_ko", "")})
    return out


def _build_user_message(chunk: list[dict], all_segs: list[dict], title: str, style: str,
                        glossary: dict[str, str], fixes: dict[int, str] | None = None,
                        notes: list[dict] | None = None, examples: list[dict] | None = None) -> str:
    ids = [s["segment_id"] for s in chunk]
    first = next(i for i, s in enumerate(all_segs) if s["segment_id"] == ids[0])
    last = next(i for i, s in enumerate(all_segs) if s["segment_id"] == ids[-1])
    before = all_segs[max(0, first - CONTEXT_LINES) : first]
    after = all_segs[last + 1 : last + 1 + CONTEXT_LINES]
    payload: dict[str, Any] = {}
    if title:
        payload["video_title"] = title
    if style:
        payload["style_request"] = style
    if glossary:
        payload["glossary"] = glossary
    if notes:
        payload["glossary_notes"] = notes
    if examples:
        payload["examples"] = examples
    payload["context_before"] = [s["source_en"] for s in before]
    payload["lines"] = [
        {
            "id": s["segment_id"],
            "en": s["source_en"],
            "seconds": s["allowed_duration_sec"],
            "target_syllables": [max(6, s["target_ko_syllables"] + d) for d in DELTAS],
            **({"previous_ko": s.get("translated_ko", ""), "fix_request": fixes[s["segment_id"]],
                "neighbors": _neighbors(all_segs, s["segment_id"])}
               if fixes and s["segment_id"] in fixes else {}),
        }
        for s in chunk
    ]
    payload["context_after"] = [s["source_en"] for s in after]
    return json.dumps(payload, ensure_ascii=False, indent=1)


def make_cli_translator(title: str = "", style: str = "", log_dir: Path | None = None,
                        on_progress: Callable[[int, int], None] | None = None,
                        model: str = CLAUDE_MODEL, salt: str = "",
                        fixes: dict[int, str] | None = None, context_all: list[dict] | None = None,
                        term_notes: list[dict] | None = None, examples: list[dict] | None = None):
    """pipeline/translate.py 의 translate_all_segments_with_claude 와 같은 모양의 함수를 만든다.

    salt: 번역 세대(cached_claude 참고). fixes: 문장 id 별 고칠 점(점검에서 걸린 줄만 다시 쓸 때).
    context_all: 일부 줄만 다시 쓸 때 앞뒤 문맥을 가져올 전체 문장 목록.
    term_notes: 문맥 용어(조건 note 가 붙은 용어). 파이프라인 재순위의 용어 검사에는 넣지 않고 번역 모델에만 준다.
    examples: 퓨샷 예시 모음. 묶음마다 그 줄에 가까운 것만 골라 넣는다(fewshot.select).
    """

    async def translate_all_segments_with_claude(
        manifest_list: list[dict[str, Any]],
        anthropic_api_key: str = "",
        claude_model_id: str = "",
        max_concurrency: int = CLAUDE_PARALLEL,
        glossary: dict[str, str] | None = None,
        k_candidates: int = 3,
    ) -> None:
        glossary_map = glossary or {}
        chunks = [manifest_list[i : i + CLAUDE_CHUNK] for i in range(0, len(manifest_list), CLAUDE_CHUNK)]
        done = 0
        sem = asyncio.Semaphore(CLAUDE_PARALLEL)
        print(f"[Stage 3 | {llm.describe()}] {len(manifest_list)}문장을 {len(chunks)}묶음으로 번역", flush=True)

        def ask(user: str, want: set[int]) -> tuple[dict, dict]:
            def complete(data: dict) -> bool:  # 요청한 문장을 전부 돌려준 답만 저장
                got = {int(it.get("id", -1)) for it in data.get("lines", [])
                       if isinstance(it, dict) and any(str(c).strip() for c in it.get("candidates", []))}
                return want <= got
            return cached_claude(log_dir, SYSTEM_PROMPT, user, SCHEMA, model=model, salt=salt, complete=complete,
                                 purpose="translate")

        def run_chunk(ci: int, chunk: list[dict]) -> None:
            pending = list(chunk)
            for attempt in (1, 2):
                texts = [seg["source_en"] for seg in pending]
                user = _build_user_message(pending, context_all or manifest_list, title, style, glossary_map, fixes,
                                           notes=fewshot.relevant_notes(term_notes, texts),
                                           examples=fewshot.select(examples or [], texts, notes=term_notes))
                data, meta = ask(user, {seg["segment_id"] for seg in pending})
                got = {}
                for item in data.get("lines", []):
                    cands = [str(c).strip() for c in item.get("candidates", []) if str(c).strip()]
                    if cands:
                        got[int(item.get("id", -1))] = cands
                still = []
                for seg in pending:
                    cands = got.get(seg["segment_id"])
                    if cands:
                        uniq = list(dict.fromkeys(cands))[:k_candidates]
                        seg["generated_candidates"] = uniq
                    else:
                        still.append(seg)
                took = "저장해 둔 답" if meta.get("cached") else f"{meta['duration_s']}초"
                print(f"  묶음 {ci + 1}/{len(chunks)} 시도 {attempt}: {len(pending) - len(still)}/{len(pending)}문장 "
                      f"({took})", flush=True)
                pending = still
                if not pending:
                    return
            raise TranslateError(
                f"LLM 이 {len(pending)}문장을 돌려주지 않았습니다: id {[s['segment_id'] for s in pending]}")

        async def guarded(ci: int, chunk: list[dict]) -> None:
            nonlocal done
            async with sem:
                await asyncio.to_thread(run_chunk, ci, chunk)
            done += 1
            if on_progress:
                on_progress(done, len(chunks))

        await asyncio.gather(*(guarded(ci, c) for ci, c in enumerate(chunks)))

    return translate_all_segments_with_claude
