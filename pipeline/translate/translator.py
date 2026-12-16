"""번역단 + 검사단: 대본 전체를 한 번에 번역하고, 독립 검사자 둘이 모두 오류라고 본 줄만 고칩니다.


<처리 순서 정리>
  ① 번역단  prompts/<언어>/step1_translate.txt           대본 전체를 한 번에 번역 (맥락 분석 → 단서 → 현상 탐지 → 점검 → 번역)
  ② CED     prompts/<언어>/step2_find_errors.txt         독립 검사자 1: 치명적 오류가 있는 줄을 고름 (없으면 여기서 끝)
  ③ CETC    prompts/<언어>/step3_confirm_error_type.txt  독립 검사자 2: ②가 고른 줄의 오류 유형 분류. NOT(오류 아님)이면 안 고침
  ④ 수정    prompts/<언어>/step4_fix.txt                 ②와 ③이 모두 오류라고 한 줄만 고침


<모델과 원문 언어 정리>
모델: Claude Haiku 5.5, 추론(thinking) 끔. 영상 1개에 호출 2~4번.
원문 언어: 앞단(전사)이 넘긴 lang 을 우선 따르고, 없으면 원문 글자(한자 수 vs 영어 단어 수)로 판단 → prompts/english/ 또는 prompts/chinese/
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Callable

try:
    from ..config import ACRONYM_SYL
except ImportError:
    ACRONYM_SYL = {"AI": 2, "LLM": 3, "GPU": 3, "CPU": 3, "VRAM": 3, "API": 3}

_ALLOWED_ACRONYMS = frozenset(k.upper() for k in ACRONYM_SYL)

PROMPTS_ROOT = Path(__file__).resolve().parent / "prompts"
LANGS = {"en": "english", "zh": "chinese"}                 # 언어 코드 → 프롬프트 폴더
SOURCE_KEYS = ("source_en", "source_zh", "source", "text")   # 원문이 들어 있을 수 있는 칸 이름 (앞에서부터 찾음)
MODEL = "claude-haiku-5-5"
PRICE = {"input": 0.10, "output": 0.50}   # USD / 100만 토큰 (비용 표시용)

Say = Callable[[str], None]          # 진행 메시지를 받을 곳 (기본 print)
OnStep = Callable[[str], None]       # 모델을 부르기 직전에 단계 이름(translate·ced·cetc·fix)을 받을 곳


class TranslateError(RuntimeError):
    """번역을 이어 갈 수 없을 때. 메시지는 사람에게 그대로 보여 줍니다."""


def _print(msg: str) -> None:
    print(msg, flush=True)


def _no_step(step: str) -> None:
    pass


# ── 언어 판단 ─────────────────────────────────────────────────────────────
def find_source_key(segs):
    """원문이 들어 있는 칸 이름 찾기 (모든 줄에 있는 칸 중 SOURCE_KEYS 순서대로)."""
    for k in SOURCE_KEYS:
        if segs and all(isinstance(s.get(k), str) for s in segs):
            return k
    raise TranslateError(f"원문 칸을 찾지 못했어요: 전사 결과의 줄마다 {', '.join(SOURCE_KEYS)} 중 하나가 있어야 해요.")


def detect_language(segs, key, say: Say = _print):
    """원문 글자를 직접 보고 언어 판단: 한자 수 vs 영어 단어 수 (한자는 한 글자가 거의 한 단어라서 단어끼리 비교).
    한자가 영어 단어보다 많으면 중국어, 아니면 영어 (영어 영상에 중국어 이름 몇 개, 중국어 영상에 영어 이름 몇 개는 괜찮음)."""
    text = " ".join(s[key] for s in segs)
    han = len(re.findall(r"[一-鿿㐀-䶿]", text))
    latin = len(re.findall(r"[A-Za-z]+", text))
    if han + latin == 0:
        raise TranslateError("원문에 영어도 중국어도 없어서 언어를 판단하지 못했어요.")
    code = "zh" if han > latin else "en"
    say(f"  언어 판단: 한자 {han}자, 영어 단어 {latin}개 → {code}")
    named = {"source_en": "en", "source_zh": "zh"}.get(key)
    if named and named != code:
        say(f"  [경고] 원문 칸 이름은 {key} 인데 글자는 {code} 예요. 글자를 따라 {code} 로 번역해요.")
    return code


LANG_ALIASES = {"en": "en", "english": "en", "zh": "zh", "chinese": "zh", "mandarin": "zh"}


def choose_language(segs, key, given=None, say: Say = _print):
    """언어 정하기: 앞단(전사)이 알려 준 언어를 그대로 씀. 알려 준 게 없을 때만 원문 글자로 직접 판단(detect_language).
    given 예: "en", "zh", "zh-CN", "English". 앞단 값과 글자가 달라 보이면 경고만 띄우고 앞단 값을 따름."""
    if not given:
        say("  언어: 앞단이 알려 준 값이 없어서 원문 글자로 직접 판단해요.")
        return detect_language(segs, key, say)
    code = LANG_ALIASES.get(str(given).strip().lower().replace("_", "-").split("-")[0])
    if code is None:
        raise TranslateError(f"앞단이 알려 준 언어 '{given}' 은(는) 아직 지원하지 않아요 (en, zh 만). 프롬프트가 없어서 멈춰요.")
    text = " ".join(s[key] for s in segs)
    han = len(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]", text))
    latin = len(re.findall(r"[A-Za-z]+", text))
    say(f"  언어: 앞단이 알려 준 값 '{given}' → {code}")
    if han + latin and ("zh" if han > latin else "en") != code:
        say(f"  [경고] 원문 글자(한자 {han}자, 영어 단어 {latin}개)는 다른 언어처럼 보여요. 앞단 값 {code} 를 따라요.")
    return code


# ── 도구 ──────────────────────────────────────────────────────────────────
def read_prompt(prompts: Path, name):
    """프롬프트 파일을 읽음. '//'로 시작하는 줄(설명)은 빼고 모델에 보냄."""
    raw = (prompts / name).read_text(encoding="utf-8")
    return "\n".join(l for l in raw.splitlines() if not l.lstrip().startswith("//")).strip("\n")


def fill(template, **values):
    """프롬프트의 {{이름}} 자리에 값을 넣음."""
    def rep(m):
        k = m.group(1)
        if k not in values:
            raise KeyError(f"프롬프트 자리 {{{{{k}}}}} 에 넣을 값이 없어요")
        return str(values[k])
    return re.sub(r"\{\{\s*(\w+)\s*\}\}", rep, template)


def _norm_sid(v) -> str:
    if v is None or isinstance(v, bool):
        return ""
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    s = str(v).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    return s


def _one_line(s) -> str:
    return " ".join(str(s or "").split())


def _matches_json_array(
    val,
    required_keys: tuple[str, ...] | list[str] | None,
    *,
    allow_empty: bool = True,
    strict_keys: bool = True,
) -> bool:
    if not isinstance(val, list):
        return False
    if not val:
        return allow_empty
    if not all(isinstance(x, dict) for x in val):
        return False
    if required_keys:
        if strict_keys:
            return all(all(k in x for k in required_keys) for x in val)
        return any(all(k in x for k in required_keys) for x in val)
    return True


def _is_standalone_empty_array(text: str, idx: int, end: int) -> bool:
    raw = text[idx:end]
    if raw != "[]" and "\n" not in raw:
        return False
    line_start = text.rfind("\n", 0, idx) + 1
    line_end = text.find("\n", end)
    if line_end == -1:
        line_end = len(text)
    before = text[line_start:idx].strip()
    after = text[end:line_end].strip()
    if before.endswith("`") and after.startswith("`"):
        before = before.rstrip("`").strip()
        after = after.lstrip("`").strip()
    if after and not re.fullmatch(r"(?:\.|\([^)\n]{1,40}\)\.?)", after):
        return False
    return not before or before.endswith((":", "=>", "→"))


def last_json_array(
    text: str,
    required_keys: tuple[str, ...] | list[str] | None = None,
    *,
    allow_empty: bool = True,
    strict_keys: bool = True,
):
    """응답에서 마지막으로 읽을 수 있는 JSON 객체 배열(또는 단독 빈 배열 [] / [\\n]). 없으면 None."""
    if not isinstance(text, str) or not text:
        return None
    best_end = -1
    best_val = None
    # 1. 마크다운 코드 펜스(```json ... ```, 인라인 포함) 검사
    for m in re.finditer(r"```(?:json)?[ \t]*\r?\n?(.*?)\r?\n?[ \t]*```", text, re.S | re.I):
        body = m.group(1).strip()
        if not body.startswith("["):
            continue
        try:
            val = json.loads(body)
        except json.JSONDecodeError:
            continue
        if _matches_json_array(val, required_keys, allow_empty=allow_empty, strict_keys=strict_keys):
            if m.end() >= best_end:
                best_end, best_val = m.end(), val
    # 2. 본문 전체에서 최상위 JSON 배열을 스캔해 위치(end) 기준으로 가장 뒤의 유효 배열 선택
    dec = json.JSONDecoder()
    pos = 0
    while (idx := text.find("[", pos)) != -1:
        try:
            val, end = dec.raw_decode(text, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        if isinstance(val, list):
            matched = False
            if not val:
                matched = allow_empty and _is_standalone_empty_array(text, idx, end)
            else:
                matched = _matches_json_array(val, required_keys, allow_empty=allow_empty, strict_keys=strict_keys)
            if matched:
                if end > best_end:
                    best_end, best_val = end, val
                pos = end
                continue
        pos = idx + 1
    return best_val


def has_english_word(text: str, allowed_words: frozenset[str] | set[str] | None = None) -> bool:
    """수정 응답에 영어 단어(3글자 이상, 알려진 약어·기존 번역 내 단어 제외)가 섞이면 설명문이 섞인 것으로 보고 버림."""
    allowed = _ALLOWED_ACRONYMS if not allowed_words else (_ALLOWED_ACRONYMS | {w.upper() for w in allowed_words})
    return any(m.group(0).upper() not in allowed for m in re.finditer(r"[A-Za-z]{3,}", text))


# ── 모델 호출 ─────────────────────────────────────────────────────────────
class Claude:
    """Claude API 를 추론(thinking) 없이 한 번씩 부릅니다. 부를 때마다 토큰을 더해 비용을 셈."""

    def __init__(self, model: str = MODEL, say: Say = _print):
        import anthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise TranslateError("API 키가 없어요. 환경변수(도커는 .env)에 ANTHROPIC_API_KEY 를 넣어 주세요.")
        self.client = anthropic.Anthropic(api_key=api_key, max_retries=6, timeout=300.0)
        self.model, self.say = model, say
        self.tokens_in = self.tokens_out = 0

    def __call__(self, prompt, max_tokens):
        kw = dict(model=self.model, max_tokens=max_tokens, thinking={"type": "disabled"},
                  messages=[{"role": "user", "content": prompt}])
        for attempt in range(3):   # 안전 필터가 가끔 번역 요청을 잘못 거절함 → 최대 3번까지 다시 요청
            r = self.client.messages.create(**kw)
            self.tokens_in += r.usage.input_tokens
            self.tokens_out += r.usage.output_tokens
            if r.stop_reason != "refusal":
                break
            self.say(f"  [거절 {attempt + 1}/3] 다시 요청해요")
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
        else:
            raise TranslateError("모델이 응답을 3번 연속 거절했어요")
        text = "".join(b.text for b in r.content if b.type == "text").strip()
        return {"text": text, "stop_reason": r.stop_reason}

    def cost(self):
        return (self.tokens_in * PRICE["input"] + self.tokens_out * PRICE["output"]) / 1e6


# ── ① 번역단 ──────────────────────────────────────────────────────────────
def translate(llm, segs, key, prompts: Path, log, on_step: OnStep = _no_step):
    lines = "\n".join(
        f"[{_norm_sid(s['segment_id'])}] | {_one_line(s.get('speaker_id', 'SPEAKER'))} | {s.get('target_ko_syllables') or '-'} | {_one_line(s[key])}"
        for s in segs
    )
    prompt = fill(read_prompt(prompts, "step1_translate.txt"), transcript=lines)
    on_step("translate")
    r = llm(prompt, max_tokens=16000)
    log["calls"].append({"step": "translate", "prompt": prompt, **r})
    if r["stop_reason"] == "max_tokens":
        raise TranslateError("번역 응답이 너무 길어서 잘렸어요. 구간을 짧게 나눠 다시 해 주세요.")
    data = last_json_array(r["text"], required_keys=("segment_id", "translation_ko"), allow_empty=False)
    if not data:
        raise TranslateError("번역 응답에서 최종 번역(JSON 배열)을 찾지 못했어요")
    try:
        by_id: dict[str, str] = {}
        suspect: dict[str, str] = {}
        for d in data:
            sid = _norm_sid(d["segment_id"])
            val = d["translation_ko"]
            if not sid or not isinstance(val, str) or not val.strip():
                raise TranslateError(f"{sid or '?'}번 줄 번역이 비어 있거나 문자열이 아니에요")
            by_id[sid] = val.strip()
            if d.get("asr_suspect"):
                suspect[sid] = d["asr_suspect"]
    except (KeyError, TypeError, AttributeError) as e:   # 답의 줄에 칸이 빠졌으면 읽을 수 있는 말로 멈춥니다
        raise TranslateError(f"번역 응답의 JSON 줄에 segment_id·translation_ko 칸이 없어요 ({e!r})") from e
    # 검사단 호출 전에 빠진 줄을 먼저 확인해 불필요한 API 호출을 막습니다
    for s in segs:
        sid = _norm_sid(s["segment_id"])
        if sid not in by_id:
            raise TranslateError(f"{sid}번 줄 번역이 응답에 없어요")
    # 검사단에 넘길 맥락 분석 = 번역 응답의 1번 섹션(1번 안의 번호 목록 '2. ...' 에 잘리지 않게 2번 섹션 제목을 먼저 찾음)
    m = re.search(r"^[#*\s]*2[.)]\s*\*{0,2}\s*(?:Local\s+context|Step\s*2|국지|문맥)", r["text"], re.M | re.I)
    if not m:
        m = re.search(r"^[#*\s]*2[.)]\s", r["text"], re.M)
    context = (r["text"][:m.start()] if m else r["text"][:4000]).strip()
    return by_id, suspect, context


# ── ②③④ 검사단 ──────────────────────────────────────────────────────────
def check_and_fix(llm, segs, by_id, context, key, prompts: Path, log, on_step: OnStep = _no_step):
    src = {_norm_sid(s["segment_id"]): _one_line(s[key]) for s in segs}
    script = "\n".join(
        f"[{_norm_sid(s['segment_id'])}] | {_one_line(s[key])} | {_one_line(by_id.get(_norm_sid(s['segment_id']), ''))}"
        for s in segs
    )

    # ② CED: 오류가 있는 줄 고르기
    p = fill(read_prompt(prompts, "step2_find_errors.txt"), context=context, script=script)
    on_step("ced")
    r = llm(p, max_tokens=4000)
    log["calls"].append({"step": "ced", "prompt": p, **r})
    if r.get("stop_reason") == "max_tokens":
        raise TranslateError("검사(CED) 응답이 너무 길어서 잘렸어요. 구간을 짧게 나눠 다시 해 주세요.")
    err = last_json_array(r["text"], required_keys=("segment_id",), strict_keys=False)
    if err is None:
        raise TranslateError("검사(CED) 응답에서 JSON 배열을 찾지 못했어요")
    err = [
        {**e, "segment_id": _norm_sid(e.get("segment_id"))}
        for e in err
        if _norm_sid(e.get("segment_id")) in by_id and _norm_sid(e.get("segment_id")) in src
    ]
    log["ced"], log["cetc"], log["before_fix"] = err, [], {}
    if not err:
        return []

    # ③ CETC: 고른 줄의 오류 유형 분류 (NOT = 오류 아님)
    labels = json.loads((prompts / "step3_error_types.json").read_text(encoding="utf-8"))
    reported = "\n".join(
        f"[{e['segment_id']}] | {src[e['segment_id']]} | {_one_line(by_id[e['segment_id']])} | {_one_line(e.get('error', ''))}"
        for e in err
    )
    p = fill(read_prompt(prompts, "step3_confirm_error_type.txt"), context=context, script=script, reported=reported,
             label_descriptions="\n".join(f"- {k}: {v['description']}" for k, v in labels.items()),
             label_list=", ".join(labels))
    on_step("cetc")
    r = llm(p, max_tokens=4000)
    log["calls"].append({"step": "cetc", "prompt": p, **r})
    if r.get("stop_reason") == "max_tokens":
        raise TranslateError("검사(CETC) 응답이 너무 길어서 잘렸어요. 구간을 짧게 나눠 다시 해 주세요.")
    typed = last_json_array(r["text"], required_keys=("segment_id", "label"), strict_keys=False)
    if typed is None:
        raise TranslateError("검사(CETC) 응답에서 JSON 배열을 찾지 못했어요")
    log["cetc_all"] = typed
    ced_ids = {e["segment_id"] for e in err}
    found = [
        {**c, "segment_id": _norm_sid(c.get("segment_id"))}
        for c in typed
        if _norm_sid(c.get("segment_id")) in ced_ids
        and isinstance(c.get("label"), str)
        and c["label"] in labels
        and c["label"] != "NOT"
    ]
    log["cetc"] = found
    if not found:
        return []

    # ④ 수정: 두 검사자가 모두 오류라고 한 줄만
    reported = "\n".join(
        f"[{c['segment_id']}] | {src[c['segment_id']]} | {_one_line(by_id[c['segment_id']])} | {c['label']}: {_one_line(c.get('reason', ''))}"
        for c in found
    )
    p = fill(read_prompt(prompts, "step4_fix.txt"), context=context, script=script, reported=reported)
    on_step("fix")
    r = llm(p, max_tokens=4000)
    log["calls"].append({"step": "fix", "prompt": p, **r})
    if r.get("stop_reason") == "max_tokens":
        raise TranslateError("수정 응답이 너무 길어서 잘렸어요. 구간을 짧게 나눠 다시 해 주세요.")
    fixed = last_json_array(r["text"], required_keys=("segment_id", "translation_ko"), strict_keys=False)
    if fixed is None:
        raise TranslateError("수정 응답에서 JSON 배열을 찾지 못했어요")
    found_ids = {c["segment_id"] for c in found}
    seen_fixed: set[str] = set()
    rejected: list[dict] = []
    for d in fixed:
        sid = _norm_sid(d.get("segment_id"))
        raw_new = d.get("translation_ko")
        new = raw_new.strip() if isinstance(raw_new, str) else ""
        if sid not in found_ids:
            rejected.append({"segment_id": sid, "reason": "unknown_or_unflagged", "text": new[:80]})
            continue
        seen_fixed.add(sid)
        if not new:
            rejected.append({"segment_id": sid, "reason": "empty", "text": ""})
            continue
        if new == by_id[sid]:
            continue
        draft_latin = frozenset(m.group(0).upper() for m in re.finditer(r"[A-Za-z]{3,}", by_id[sid]))
        if has_english_word(new, allowed_words=draft_latin):
            rejected.append({"segment_id": sid, "reason": "english_word", "text": new[:80]})
            continue
        log["before_fix"].setdefault(sid, by_id[sid])
        by_id[sid] = new
    missing = sorted(found_ids - seen_fixed)
    if rejected:
        log["rejected_fixes"] = rejected
    if missing:
        log["missing_fixes"] = missing
    return found


# ── 실행 ──────────────────────────────────────────────────────────────────
def run(llm, segs, lang: str | None = None, say: Say = _print, on_step: OnStep = _no_step):
    """줄 목록(전사 결과)을 번역하고 검수합니다. lang 은 앞단(전사)이 알려 준 언어("en", "zh-CN", "English" 등)로,
    주면 그대로 따르고 없을 때만 원문 글자로 정합니다.

    돌려주는 것: (줄마다 translation_ko 를 붙인 새 목록, 기록). 검사단이 고친 줄에는 cetc·translation_before_revision,
    전사 오류가 의심되는 이름이 있는 줄에는 asr_suspect 가 붙습니다. 기록에는 모델에 보낸 프롬프트·응답 전문이 있습니다."""
    key = find_source_key(segs)
    code = choose_language(segs, key, lang, say)
    prompts = PROMPTS_ROOT / LANGS[code]
    log = {"lang": code, "source_key": key, "calls": []}
    by_id, suspect, context = translate(llm, segs, key, prompts, log, on_step)
    found = {_norm_sid(c["segment_id"]): c for c in check_and_fix(llm, segs, by_id, context, key, prompts, log, on_step)}
    out = []
    for s in segs:
        sid = _norm_sid(s["segment_id"])
        if sid not in by_id:
            raise TranslateError(f"{sid}번 줄 번역이 응답에 없어요")
        row = {**s, "translation_ko": by_id[sid]}
        if sid in found:
            row["cetc"] = {"label": found[sid]["label"], "reason": found[sid].get("reason", "")}
        if sid in log["before_fix"]:
            row["translation_before_revision"] = log["before_fix"][sid]
        if sid in suspect:
            row["asr_suspect"] = suspect[sid]   # 전사 오류가 의심되는 이름 (표시만 하고 고치지 않음)
        out.append(row)
    return out, log