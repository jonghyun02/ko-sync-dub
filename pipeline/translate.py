"""Stage 3: Claude API 비동기 번역 & Zero-VRAM PS-TTS 모음 DTW 리랭커."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from .config import (
    ACRONYM_SYL,
    DEFAULT_CLAUDE_MODEL_ID,
    DEFAULT_MAX_CONCURRENCY,
    EN_TO_KO_SYSTEM_PROMPT,
    EN_VOWEL_2D,
    JUNGSUNG_LIST,
    KO_VOWEL_2D,
)


def count_ko_syllables(text: str) -> int:
    s = text.strip()
    total = s.count("%") * 3
    s = s.replace("%", " ")
    for m in re.finditer(r"\d+", s):
        total += max(1, int(round(len(m.group(0)) * 1.5)))
    for m in re.finditer(r"[A-Za-z]+", s):
        w = m.group(0)
        total += ACRONYM_SYL.get(w.upper(), len(w))
    total += len(re.findall(r"[가-힣]", s))
    return total


def extract_ko_vowels_2d(text: str) -> tuple[list[tuple[float, float]], str]:
    seq: list[tuple[float, float]] = []
    syms: list[str] = []
    for ch in re.findall(r"[가-힣]", text):
        v = JUNGSUNG_LIST[((ord(ch) - 0xAC00) // 28) % 21]
        syms.append(v)
        seq.append(KO_VOWEL_2D[v])
    return seq, "".join(syms)


def extract_en_vowels_2d(text: str) -> tuple[list[tuple[float, float]], str]:
    chars = re.findall(r"[aeiouy]", text.lower())
    return [EN_VOWEL_2D[c] for c in chars], "".join(c.upper() for c in chars)


def compute_dtw_ps_score(en_text: str, ko_text: str) -> float:
    import numpy as np

    v_en, _ = extract_en_vowels_2d(en_text)
    v_ko, _ = extract_ko_vowels_2d(ko_text)
    n, m = len(v_en), len(v_ko)
    if n == 0 or m == 0:
        return 0.5
    dtw = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    dtw[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dist = np.sqrt(
                (v_en[i - 1][0] - v_ko[j - 1][0]) ** 2
                + (v_en[i - 1][1] - v_ko[j - 1][1]) ** 2
            )
            dtw[i, j] = dist + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])
    norm_cost = float(dtw[n, m]) / (max(n, m) * np.sqrt(2.0))
    return round(float(max(0.0, min(1.0, 1.0 - norm_cost))), 4)


def parse_llm_ko_output(raw_str: str) -> str:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_str.strip(), flags=re.IGNORECASE).strip()
    try:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m:
            data = json.loads(m.group(0))
            if "translation" in data and str(data["translation"]).strip():
                return str(data["translation"]).strip()
            if "candidates" in data and isinstance(data["candidates"], list) and data["candidates"]:
                return str(data["candidates"][0]).strip()
    except Exception:
        pass
    return re.sub(r'^[\{"\s]*(translation)?[\s:"]*|["\}\s]*$', "", cleaned).strip()


async def _request_single_candidate(
    client: Any,
    sem: asyncio.Semaphore,
    seg: dict[str, Any],
    delta: int,
    temp: float,
    claude_model_id: str,
    glossary: dict[str, str],
) -> str:
    b_syl = max(6, seg["target_ko_syllables"] + delta)
    msg_lines: list[str] = []
    if glossary:
        msg_lines.append(f"[영-한 용어집]: {json.dumps(glossary, ensure_ascii=False)}")
    msg_lines.append(f"[허용 발화 시간]: {seg['allowed_duration_sec']}초 (목표 한국어 발화 음절 수: {b_syl}음절)")
    msg_lines.append(f"[영어 원문(EN)]: {seg['source_en']}")
    user_msg = "\n".join(msg_lines)

    async with sem:
        resp = await client.messages.create(
            model=claude_model_id,
            max_tokens=160,
            system=EN_TO_KO_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
            extra_body={"temperature": temp},
        )
    raw_text = "".join(
        block.text for block in resp.content if getattr(block, "type", None) == "text"
    )
    return parse_llm_ko_output(raw_text)


async def translate_all_segments_with_claude(
    manifest_list: list[dict[str, Any]],
    anthropic_api_key: str,
    claude_model_id: str = DEFAULT_CLAUDE_MODEL_ID,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    glossary: dict[str, str] | None = None,
    k_candidates: int = 3,
) -> None:
    from anthropic import AsyncAnthropic

    glossary_map = glossary or {}
    sampling_plan = [(-4, 0.35), (-2, 0.55), (0, 0.75)][:k_candidates]
    sem = asyncio.Semaphore(max_concurrency)
    errors: list[Exception] = []
    success_count = 0

    print(
        f"[Stage 3] Claude API ({claude_model_id}) 비동기 병렬 번역 시작... "
        f"(총 {len(manifest_list)}문장 × {len(sampling_plan)}후보 = {len(manifest_list) * len(sampling_plan)}회 호출)"
    )

    async with AsyncAnthropic(api_key=anthropic_api_key, max_retries=4) as client:
        async def _process_segment(seg: dict[str, Any]) -> None:
            nonlocal success_count
            tasks = [
                _request_single_candidate(
                    client, sem, seg, delta, temp, claude_model_id, glossary_map
                )
                for delta, temp in sampling_plan
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            cands: list[str] = []
            for res in results:
                if isinstance(res, Exception):
                    errors.append(res)
                    print(f"  [경고] Seg #{seg['segment_id']} 후보 생성 오류: {res}")
                    continue
                if res:
                    success_count += 1
                    if res not in cands:
                        cands.append(res)
            seg["generated_candidates"] = cands if cands else [seg["source_en"]]

        await asyncio.gather(*(_process_segment(seg) for seg in manifest_list))

    if success_count == 0 and errors:
        raise RuntimeError(
            f"모든 Claude API 요청이 실패했습니다. 첫 번째 오류: {errors[0]}"
        ) from errors[0]

    print(f"[Stage 3] Claude API 비동기 번역 완료 (성공 응답: {success_count}건).")


def stage3_translate_and_rerank(
    segments_manifest: list[dict[str, Any]],
    anthropic_api_key: str,
    claude_model_id: str = DEFAULT_CLAUDE_MODEL_ID,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    glossary: dict[str, str] | None = None,
    k_candidates: int = 3,
) -> list[dict[str, Any]]:
    glossary_map = glossary or {}

    asyncio.run(
        translate_all_segments_with_claude(
            manifest_list=segments_manifest,
            anthropic_api_key=anthropic_api_key,
            claude_model_id=claude_model_id,
            max_concurrency=max_concurrency,
            glossary=glossary_map,
            k_candidates=k_candidates,
        )
    )

    # Zero-VRAM PS-TTS 모음 DTW 리랭커 평가 (100% CPU)
    alpha, beta, gamma = 0.40, 0.35, 0.25
    print("=" * 95)
    print(
        f"[Stage 3 OUTPUT] {claude_model_id} 비동기 추론 후보(K={k_candidates}) & "
        "Zero-VRAM PS-TTS 모음 DTW 리랭커 평가 결과"
    )
    print("=" * 95)

    for seg in segments_manifest:
        cands = seg["generated_candidates"]
        scored_cands: list[dict[str, Any]] = []
        req_terms = [
            ko_t
            for en_t, ko_t in glossary_map.items()
            if en_t.lower() in seg["source_en"].lower()
        ]
        for idx, ko_c in enumerate(cands, 1):
            syl = count_ko_syllables(ko_c)
            tgt = max(1, seg["target_ko_syllables"])
            # 목표보다 길면 말이 빨라져 립싱크가 깨지므로 3배로 벌점, 짧은 쪽은 그대로(무음이 남을 뿐)
            rel_err = (syl - tgt) * 3 / tgt if syl > tgt else (tgt - syl) / tgt
            s_iso = round(max(0.0, 1.0 - rel_err), 4)
            s_ps = compute_dtw_ps_score(seg["source_en"], ko_c)
            term_hit = (
                sum(1 for t in req_terms if t in ko_c) / max(1, len(req_terms))
                if req_terms
                else 1.0
            )
            style_bonus = 1.0
            s_sem = round(0.7 * term_hit + 0.3 * style_bonus, 4)
            total = round(alpha * s_iso + beta * s_ps + gamma * s_sem, 4)
            _, ko_v_str = extract_ko_vowels_2d(ko_c)
            scored_cands.append({
                "id": idx,
                "text": ko_c,
                "syl": syl,
                "s_iso": s_iso,
                "s_ps": s_ps,
                "s_sem": s_sem,
                "total": total,
                "vowels": ko_v_str,
            })

        scored_cands.sort(key=lambda x: x["total"], reverse=True)
        best = scored_cands[0]
        seg["candidates"] = cands
        seg["translated_ko"] = best["text"]
        seg["actual_ko_syllables"] = best["syl"]
        seg["ps_scores"] = best

        print(
            f'\n▶ Seg #{seg["segment_id"]} EN 원문: "{seg["source_en"]}" '
            f'(목표: {seg["target_ko_syllables"]}음절, 허용: {seg["allowed_duration_sec"]}초)'
        )
        for rank, c in enumerate(scored_cands, 1):
            mark = "채택" if rank == 1 else f"   {rank}위 "
            print(
                f"  {mark} [Cand #{c['id']}] Total={c['total']:.4f} "
                f"(S_iso={c['s_iso']:.3f}, S_ps={c['s_ps']:.3f}, S_sem={c['s_sem']:.3f}) "
                f'| {c["syl"]}음절 | "{c["text"]}"'
            )

    return segments_manifest
