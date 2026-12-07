"""3단계 번역 후보를 claude CLI(구독 로그인)로 만든다.

dubpipe 의 stage3 는 Anthropic API 키로 문장마다 따로 묻는다. 여기서는 같은 함수 자리
(`translate_all_segments_with_claude`)를 바꿔 끼워서, 여러 문장을 앞뒤 문맥과 함께 한 번에
묻고 문장마다 후보 3개(목표 음절 -2, 0, +2)를 받는다. 후보를 고르는 리랭커는 dubpipe 것 그대로.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from config import CLAUDE_CHUNK, CLAUDE_MODEL, CLAUDE_PARALLEL, CLAUDE_TIMEOUT_S
from jsonio import read_json, write_json_atomic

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
   neighbors 는 바로 앞뒤 줄의 원문과 지금 한국어입니다. 문장이 줄에 걸쳐 이어지면 옆 줄과 내용이 겹치거나 빠지지 않게 하세요."""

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

DELTAS = (-2, 0, 2)  # dubpipe sampling_plan 과 같은 음절 폭
CONTEXT_LINES = 8


class TranslateError(RuntimeError):
    pass


def _extract_json(text: str) -> dict:
    text = (text or "").strip()
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < 0:
        raise TranslateError(f"claude 응답에서 JSON 을 찾지 못했습니다: {text[:300]}")
    return json.loads(text[a : b + 1])


def call_claude(system: str, user: str, schema: dict, model: str = CLAUDE_MODEL,
                timeout: int = CLAUDE_TIMEOUT_S) -> tuple[dict, dict]:
    """claude -p 를 도구 없이 한 번 부르고 (구조화 출력, 메타) 를 돌려준다."""
    exe = shutil.which("claude")
    if not exe:
        raise TranslateError("claude CLI 를 찾을 수 없습니다. Claude Code 설치와 로그인을 확인하세요.")
    cmd = [
        exe, "-p", "--model", model,
        "--safe-mode",            # 사용자 CLAUDE.md·훅·플러그인·메모리를 읽지 않음(로그인은 유지)
        "--effort", "medium",     # 전역 설정이 xhigh 면 몇 배 느려짐
        "--tools", "",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--system-prompt", system,
        "--output-format", "json",
        "--json-schema", json.dumps(schema, ensure_ascii=False),
    ]
    # 구독 로그인으로 쓴다. API 키가 환경에 있으면 CLI 가 그쪽으로 과금하므로 뺀다.
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "ANTHROPIC_API_KEY")}
    last_err: Exception | None = None
    for attempt in range(3):  # 과부하·사용량 제한·시간 초과 같은 일시 오류는 기다렸다 다시
        if attempt:
            time.sleep(15 * attempt)
        try:
            proc = subprocess.run(cmd, input=user, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", env=env, timeout=timeout, cwd=tempfile.gettempdir())
        except subprocess.TimeoutExpired:
            last_err = TranslateError(f"claude 응답 시간 초과({timeout}초)")
            continue
        if proc.returncode != 0:
            last_err = TranslateError(f"claude 실패(exit {proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}")
            continue
        break
    else:
        assert last_err is not None
        raise last_err
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise TranslateError(f"claude 출력 해석 실패: {proc.stdout[:300]}") from e
    if payload.get("is_error"):
        raise TranslateError(f"claude 오류: {payload.get('result')}")
    data = payload.get("structured_output")
    if not isinstance(data, dict):
        data = _extract_json(payload.get("result") or "")
    meta = {
        "cost_usd": payload.get("total_cost_usd"),
        "duration_s": round((payload.get("duration_ms") or 0) / 1000, 1),
    }
    return data, meta


def cached_claude(cache_dir: Path | None, system: str, user: str, schema: dict, model: str = CLAUDE_MODEL,
                  salt: str = "", complete: Callable[[dict], bool] | None = None) -> tuple[dict, dict]:
    """같은 요청을 이미 받아 뒀으면 다시 묻지 않는다(중간에 끊긴 작업을 이어 할 때).

    salt 는 번역 세대 번호다. 번역을 새로 시작할 때마다 바뀌므로, 같은 스타일로 다시 번역해도 새로 묻고,
    이어 할 때만 같은 세대의 답을 다시 쓴다. complete 가 거짓인 답(문장을 빠뜨린 답 등)은 저장하지 않는다.
    """
    h = hashlib.sha1((system + model + salt + user).encode("utf-8")).hexdigest()[:16]
    cache = cache_dir / f"cache_{h}.json" if cache_dir is not None else None
    if cache is not None:
        saved = read_json(cache)
        if saved and isinstance(saved.get("response"), dict):
            return saved["response"], dict(saved.get("meta") or {}, cached=True)
    data, meta = call_claude(system, user, schema, model=model)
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
                        glossary: dict[str, str], fixes: dict[int, str] | None = None) -> str:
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
                        fixes: dict[int, str] | None = None, context_all: list[dict] | None = None):
    """dubpipe 의 translate_all_segments_with_claude 와 같은 모양의 함수를 만든다.

    salt: 번역 세대(cached_claude 참고). fixes: 문장 id 별 고칠 점(점검에서 걸린 줄만 다시 쓸 때).
    context_all: 일부 줄만 다시 쓸 때 앞뒤 문맥을 가져올 전체 문장 목록.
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
        print(f"[Stage 3 | claude CLI] {len(manifest_list)}문장을 {len(chunks)}묶음으로 번역 (모델 {model})", flush=True)

        def ask(user: str, want: set[int]) -> tuple[dict, dict]:
            def complete(data: dict) -> bool:  # 요청한 문장을 전부 돌려준 답만 저장
                got = {int(it.get("id", -1)) for it in data.get("lines", [])
                       if isinstance(it, dict) and any(str(c).strip() for c in it.get("candidates", []))}
                return want <= got
            return cached_claude(log_dir, SYSTEM_PROMPT, user, SCHEMA, model=model, salt=salt, complete=complete)

        def run_chunk(ci: int, chunk: list[dict]) -> None:
            pending = list(chunk)
            for attempt in (1, 2):
                user = _build_user_message(pending, context_all or manifest_list, title, style, glossary_map, fixes)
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
                f"claude 가 {len(pending)}문장을 돌려주지 않았습니다: id {[s['segment_id'] for s in pending]}")

        async def guarded(ci: int, chunk: list[dict]) -> None:
            nonlocal done
            async with sem:
                await asyncio.to_thread(run_chunk, ci, chunk)
            done += 1
            if on_progress:
                on_progress(done, len(chunks))

        await asyncio.gather(*(guarded(ci, c) for ci, c in enumerate(chunks)))

    return translate_all_segments_with_claude
