"""번역 스타일 에이전트.

사용자가 한 줄로 말한 스타일("반말로, 유튜버처럼 신나게")을 받아
  1) 지침 만들기: 말투·규칙·용어표로 바꾼다. 요청이 바꾸라고 하지 않은 용어는 지금 번역대로 둔다.
  2) 번역: 그 지침으로 전체를 번역한다(번역기와 dubpipe 재순위는 그대로).
  3) 점검: 지침·용어표·원문 뜻에 어긋난 줄만 골라 고칠 점을 붙여 다시 쓰게 하고, 다시 순위를 매긴다.
결과 요약은 state.json 의 style_agent 에 남겨 확장 화면에 보여 준다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import fewshot
from claude_translate import cached_claude, make_cli_translator
from config import CLAUDE_MODEL
from jsonio import read_json, write_json_atomic

PLAN_SYSTEM = """당신은 영어 영상을 한국어로 더빙하는 작업의 번역 감독입니다.
사용자가 짧게 말한 번역 스타일 요청을 더빙 작가가 그대로 따를 수 있는 지침으로 바꿉니다.

규칙
1. speech_level 에 말투를 하나로 정하세요(예: 반말, 해요체, 하십시오체). 요청에 말투 언급이 없으면 current_translation 의 말투를 유지하세요.
2. rules 는 3~6개, 작가가 줄마다 바로 적용할 수 있게 구체적으로 쓰세요(어미, 호칭, 감탄사, 문장 길이, 전문 용어를 풀지 여부 등). 요청에 없는 취향은 더하지 마세요.
3. glossary 에는 영상에서 되풀이되거나 번역이 흔들리기 쉬운 용어와 이름을 넣으세요. current_glossary 나 current_translation 에서 쓰던 한국어가 있으면, 요청이 그 용어를 바꾸라고 하지 않는 한 그대로 쓰세요(note 도 그대로).
   이름이 흔한 영어 낱말과 같거나(예: 캐릭터 이름 Knife, Rose) 같은 낱말이 뜻에 따라 다르게 옮겨지면 note 에 언제 이 한국어를 쓰는지 쓰세요(예: "캐릭터 이름일 때만. 물건 칼은 칼"). 늘 같은 한국어면 note 는 비워 두세요.
4. 원문에 없는 내용을 지어내라는 규칙은 만들지 마세요. 의역을 원하는 요청이면 뜻을 지키는 선에서 표현을 자유롭게 하라고 쓰세요.
5. summary 는 사용자에게 보여 줄 한 문장입니다. 요청을 어떻게 이해했는지 쓰세요."""

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "speech_level": {"type": "string"},
        "rules": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 8},
        "glossary": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"en": {"type": "string"}, "ko": {"type": "string"}, "note": {"type": "string"}},
                "required": ["en", "ko"],
            },
            "maxItems": 40,
        },
    },
    "required": ["summary", "speech_level", "rules", "glossary"],
}

CHECK_SYSTEM = """당신은 한국어 더빙 대사를 점검하는 감독입니다. 번역 지침과 용어표에 비추어 대사를 봅니다.
고쳐야 할 줄만 issues 에 넣으세요. 문제로 보는 것은 다음 넷뿐입니다.
1. speech_level 과 다른 말투(어미)
2. glossary 와 다른 용어(glossary_notes 의 용어는 note 의 조건에 맞는 줄에서만 그 한국어여야 합니다)
3. rules 를 어긴 표현
4. 원문 뜻을 틀리게 옮기거나 중요한 내용을 빠뜨림(원문 줄이 문장 중간에서 끊겨 한국어도 끊긴 것은 문제가 아님)
취향 차이나 사소한 표현은 넣지 마세요. 길이(음절 수)는 따로 맞추므로 문제로 보지 마세요.
problem 에는 무엇이 문제인지, fix 에는 어떻게 고칠지를 짧게 쓰세요. 문제가 없으면 빈 목록을 돌려주세요."""

CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "problem": {"type": "string"}, "fix": {"type": "string"}},
                "required": ["id", "problem", "fix"],
            },
        }
    },
    "required": ["issues"],
}

MAX_PLAN_LINES = 400      # 지침을 만들 때 보여 줄 원문 줄 수(긴 영상은 앞부분만)
MAX_PREV_KO = 80          # 지금 번역은 이만큼만 보여 준다(말투·용어 파악용)
CHECK_CHUNK = 60          # 점검은 이만큼씩 나눠 묻는다


def style_text(plan: dict, request: str) -> str:
    """번역기의 style_request 로 넘길 지침 글."""
    rules = "\n".join(f"- {r}" for r in plan.get("rules", []))
    return (f"사용자 요청: {request}\n해석: {plan.get('summary', '')}\n"
            f"말투: {plan.get('speech_level', '')}\n규칙:\n{rules}")


def glossary_map(plan: dict) -> dict[str, str]:
    """보여 주기용 전체 용어표(영어 → 한국어)."""
    out: dict[str, str] = {}
    for g in plan.get("glossary", []):
        en, ko = str(g.get("en", "")).strip(), str(g.get("ko", "")).strip()
        if en and ko:
            out[en] = ko
    return out


def glossary_entries(plan: dict | None) -> list[dict]:
    """용어 목록(note 포함)."""
    out = []
    for g in (plan or {}).get("glossary", []):
        en, ko, note = str(g.get("en", "")).strip(), str(g.get("ko", "")).strip(), str(g.get("note") or "").strip()
        if en and ko:
            out.append({"en": en, "ko": ko, **({"note": note} if note else {})})
    return out


def strict_terms(plan: dict | None) -> dict[str, str]:
    """늘 같은 한국어로 옮기는 용어(조건 없음). dubpipe 재순위·줄 검사가 글자로 확인해도 되는 것만."""
    return {g["en"]: g["ko"] for g in glossary_entries(plan) if not g.get("note")}


def noted_terms(plan: dict | None) -> list[dict]:
    """조건(note)이 붙은 문맥 용어. 글자로 강요하지 않고 번역 모델이 문맥으로 판단한다."""
    return [g for g in glossary_entries(plan) if g.get("note")]


NOTE_CLEAR = "-"   # note 를 이 값으로 주면 조건을 지운다(늘 이 한국어로)


def merge_entries(old: list[dict], new: list[dict]) -> list[dict]:
    """같은 영어 용어(대소문자 무시)는 새것으로. 새 항목에 note 가 비어 있으면 옛 note 를 지키고, '-' 면 지운다."""
    out = {g["en"].lower(): dict(g) for g in old}
    for g in new:
        en, ko, note = str(g.get("en", "")).strip(), str(g.get("ko", "")).strip(), str(g.get("note") or "").strip()
        if not (en and ko):
            continue
        prev = out.get(en.lower(), {})
        note = "" if note == NOTE_CLEAR else (note or prev.get("note", ""))
        out[en.lower()] = {"en": en, "ko": ko, **({"note": note} if note else {})}
    return list(out.values())


def normalize_plan(data: dict) -> dict:
    """구조화 출력이 없어 글에서 뽑은 답은 모양이 다를 수 있다. 쓰기 전에 정리한다."""
    rules = data.get("rules")
    if isinstance(rules, str):
        rules = [rules]
    rules = [str(r).strip() for r in (rules or []) if str(r).strip()]
    raw = data.get("glossary") or []
    pairs: list[dict] = []
    if isinstance(raw, dict):
        pairs = [{"en": k, "ko": v} for k, v in raw.items()]
    elif isinstance(raw, list):
        for g in raw:
            if isinstance(g, dict):
                pairs.append({"en": g.get("en", ""), "ko": g.get("ko", ""), "note": g.get("note") or ""})
            elif isinstance(g, str) and "=" in g:
                en, ko = g.split("=", 1)
                pairs.append({"en": en, "ko": ko})
    pairs = [{"en": str(p["en"]).strip(), "ko": str(p["ko"]).strip(),
              **({"note": str(p["note"]).strip()} if str(p.get("note") or "").strip() else {})} for p in pairs]
    return {"summary": str(data.get("summary") or "").strip(), "speech_level": str(data.get("speech_level") or "").strip(),
            "rules": rules, "glossary": [p for p in pairs if p["en"] and p["ko"]]}


def _previous_plan(agent_dir: Path, gen: int) -> dict | None:
    for g in range(gen - 1, -1, -1):
        d = read_json(agent_dir / f"plan_{g}.json")
        if d:
            return d
    return None


def make_plan(request: str, manifest: list[dict], prev_manifest: list[dict] | None, title: str,
              user_glossary: dict[str, str], agent_dir: Path, gen: int,
              known_terms: list[dict] | None = None) -> dict:
    """1) 스타일 요청을 지침으로. 같은 세대의 지침이 있으면(이어 하기) 그대로 쓴다."""
    path = agent_dir / f"plan_{gen}.json"
    saved = read_json(path)
    if saved and saved.get("request") == request:
        return saved
    prev = _previous_plan(agent_dir, gen)
    # 같은 채널에서 확정한 용어 → 지난 지침 → 사용자 용어 순으로 덮는다(note 는 지킴)
    current_glossary = merge_entries(merge_entries(known_terms or [], glossary_entries(prev)),
                                     [{"en": k, "ko": v} for k, v in user_glossary.items()])
    payload: dict[str, Any] = {"style_request": request}
    if title:
        payload["video_title"] = title
    if prev:
        payload["current_guide"] = {"speech_level": prev.get("speech_level"), "rules": prev.get("rules")}
    if current_glossary:
        payload["current_glossary"] = current_glossary
    if prev_manifest:
        payload["current_translation"] = [
            {"en": s["source_en"], "ko": s.get("translated_ko", "")} for s in prev_manifest[:MAX_PREV_KO]]
    payload["lines"] = [s["source_en"] for s in manifest[:MAX_PLAN_LINES]]
    data, meta = cached_claude(agent_dir, PLAN_SYSTEM, json.dumps(payload, ensure_ascii=False, indent=1),
                               PLAN_SCHEMA, model=CLAUDE_MODEL, salt=str(gen), purpose="style_plan")
    plan = {"request": request, "gen": gen, **normalize_plan(data)}
    # 지금 용어(채널 기억·지난 지침) 위에 지침 LLM 의 답을 합친다: 빠뜨린 용어는 남고, LLM 이 note 를 빠뜨려도
    # 옛 note 를 이어받는다. 사용자가 직접 준 용어는 에이전트보다 앞선다.
    plan["glossary"] = merge_entries(merge_entries(current_glossary, plan["glossary"]),
                                     [{"en": k, "ko": v} for k, v in user_glossary.items()])
    write_json_atomic(path, plan)
    print(f"[에이전트] 지침: {plan.get('summary')} | 말투 {plan.get('speech_level')} | "
          f"규칙 {len(plan.get('rules', []))}개 | 용어 {len(plan.get('glossary', []))}개 "
          f"({'저장해 둔 답' if meta.get('cached') else str(meta.get('duration_s')) + '초'})", flush=True)
    return plan


def check(plan: dict, manifest: list[dict], agent_dir: Path, gen: int, round_no: int) -> list[dict]:
    """3) 지침에 어긋난 줄 찾기."""
    issues: dict[int, dict] = {}
    for i in range(0, len(manifest), CHECK_CHUNK):
        chunk = manifest[i : i + CHECK_CHUNK]
        ids = {s["segment_id"] for s in chunk}  # 이번에 보여 준 줄만 받는다
        payload = {
            "speech_level": plan.get("speech_level"),
            "rules": plan.get("rules"),
            "glossary": strict_terms(plan),
            **({"glossary_notes": noted_terms(plan)} if noted_terms(plan) else {}),
            "lines": [{"id": s["segment_id"], "en": s["source_en"], "ko": s.get("translated_ko", "")} for s in chunk],
        }
        data, meta = cached_claude(agent_dir, CHECK_SYSTEM, json.dumps(payload, ensure_ascii=False, indent=1),
                                   CHECK_SCHEMA, model=CLAUDE_MODEL, salt=f"{gen}-check{round_no}",
                                   purpose="style_check")
        hit = set()
        for it in data.get("issues", []):
            if not (isinstance(it, dict) and it.get("id") in ids):
                continue
            sid, problem, fix = int(it["id"]), str(it.get("problem", "")).strip(), str(it.get("fix", "")).strip()
            hit.add(sid)
            if sid in issues:  # 같은 줄이 두 번 오면 합친다
                issues[sid]["problem"] += f" / {problem}"
                issues[sid]["fix"] += f" / {fix}"
            else:
                issues[sid] = {"id": sid, "problem": problem, "fix": fix}
        print(f"[에이전트] 점검 {round_no}: {i + 1}~{i + len(chunk)}줄 중 {len(hit)}줄 걸림 "
              f"({'저장해 둔 답' if meta.get('cached') else str(meta.get('duration_s')) + '초'})", flush=True)
    return list(issues.values())


def run(request: str, manifest: list[dict], prev_manifest: list[dict] | None, title: str,
        user_glossary: dict[str, str], work: Path, gen: int,
        rerank: Callable[[list[dict], Callable, dict[str, str]], None],
        update: Callable[[float, str], None], known_terms: list[dict] | None = None) -> dict:
    """에이전트 전체. rerank(줄 목록, 번역 함수, 용어표) 는 dubpipe 번역·재순위를 부른다."""
    agent_dir = work / "s3_agent"
    agent_dir.mkdir(parents=True, exist_ok=True)

    update(0.02, "스타일 지침 만드는 중")
    plan = make_plan(request, manifest, prev_manifest, title, user_glossary, agent_dir, gen, known_terms)
    return apply_plan(plan, request, manifest, title, work, gen, rerank, update)


def save_plan(work: Path, plan: dict) -> None:
    """대화 에이전트가 만든 지침을 같은 자리(plan_<세대>.json)에 둔다. 다음 스타일 요청이 용어를 이어받는다."""
    agent_dir = work / "s3_agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(agent_dir / f"plan_{plan['gen']}.json", plan)


def apply_plan(plan: dict, request: str, manifest: list[dict], title: str, work: Path, gen: int,
               rerank: Callable[[list[dict], Callable, dict[str, str]], None],
               update: Callable[[float, str], None]) -> dict:
    """2) 지침대로 전체 번역 → 3) 점검·걸린 줄 다시 쓰기."""
    agent_dir = work / "s3_agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    style = style_text(plan, request)
    terms = strict_terms(plan)          # 재순위가 글자로 확인하는 용어(조건 없는 것만)
    notes = noted_terms(plan)           # 문맥 용어: 번역 모델에만
    examples = fewshot.load(work)       # 퓨샷 예시 모음(묶음마다 가까운 것만 고름)

    def on_progress(done: int, total: int) -> None:
        update(0.15 + 0.5 * done / total, f"지침대로 번역 중 · 묶음 {done}/{total}")

    update(0.15, f"지침대로 번역 중 · {len(manifest)}문장")
    tr = make_cli_translator(title=title, style=style, log_dir=work / "s3_claude", on_progress=on_progress,
                             model=CLAUDE_MODEL, salt=str(gen), term_notes=notes, examples=examples)
    rerank(manifest, tr, terms)

    # 점검·고치기가 실패해도(사용량 한도 등) 지침대로 한 1차 번역은 지킨다
    update(0.7, "지침에 맞는지 점검 중")
    check_error = ""
    try:
        issues = check(plan, manifest, agent_dir, gen, 1)
    except Exception as e:  # noqa: BLE001
        issues, check_error = [], f"점검 실패: {e}"[:300]
        print(f"[에이전트] {check_error} (1차 번역을 그대로 씀)", flush=True)
    fixed: list[dict] = []
    if issues:
        by_id = {s["segment_id"]: s for s in manifest}
        fixes = {it["id"]: f"{it['problem']} → {it['fix']}" for it in issues}
        targets = [by_id[i] for i in sorted(fixes)]
        before = {s["segment_id"]: s.get("translated_ko", "") for s in targets}
        update(0.8, f"걸린 {len(targets)}줄 다시 쓰는 중")
        tr_fix = make_cli_translator(title=title, style=style, log_dir=work / "s3_claude", model=CLAUDE_MODEL,
                                     salt=f"{gen}-fix1", fixes=fixes, context_all=manifest, term_notes=notes,
                                     examples=examples)
        try:
            rerank(targets, tr_fix, terms)
        except Exception as e:  # noqa: BLE001  재순위 전에 실패하므로 translated_ko 는 1차 번역 그대로
            check_error = f"고치기 실패: {e}"[:300]
            print(f"[에이전트] {check_error} (1차 번역을 그대로 씀)", flush=True)
            issues = []
        for it in issues:
            s = by_id[it["id"]]
            fixed.append({"id": it["id"], "problem": it["problem"], "before": before[it["id"]],
                          "after": s.get("translated_ko", "")})
            print(f"  #{it['id']} {it['problem']}\n     전: {before[it['id']]}\n     후: {s.get('translated_ko', '')}",
                  flush=True)
    summary = {
        "request": request, "summary": plan.get("summary", ""), "speech_level": plan.get("speech_level", ""),
        "rules": plan.get("rules", []), "glossary": glossary_map(plan), "checked": len(manifest), "fixed": fixed,
        "gen": gen,
        "check_error": check_error,
    }
    write_json_atomic(agent_dir / f"result_{gen}.json", summary)
    update(1.0, check_error or f"점검 끝 · {len(fixed)}줄 고침")
    return summary
