"""번역단 + 검사단: 대본 전체를 한 번에 번역하고, 독립 검사자 둘이 모두 오류라고 본 줄만 고친다.

  ① 번역단  prompts/<언어>/step1_translate.txt           대본 전체를 한 번에 번역 (맥락 분석 → 단서 → 현상 탐지 → 점검 → 번역)
  ② CED     prompts/<언어>/step2_find_errors.txt         독립 검사자 1: 치명적 오류가 있는 줄을 고름 (없으면 여기서 끝)
  ③ CETC    prompts/<언어>/step3_confirm_error_type.txt  독립 검사자 2: ②가 고른 줄의 오류 유형 분류. NOT(오류 아님)이면 안 고침
  ④ 수정    prompts/<언어>/step4_fix.txt                 ②와 ③이 모두 오류라고 한 줄만 고침

모델: Claude Haiku 5.5, 추론(thinking) 끔. 영상 1개에 호출 2~4번.
원문 언어: 원문 글자를 직접 봄 (한자 수 vs 영어 단어 수) → prompts/english/ 또는 prompts/chinese/
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Callable

PROMPTS_ROOT = Path(__file__).resolve().parent / "prompts"
LANGS = {"en": "english", "zh": "chinese"}                 # 언어 코드 → 프롬프트 폴더
SOURCE_KEYS = ("source_en", "source_zh", "source", "text")   # 원문이 들어 있을 수 있는 칸 이름 (앞에서부터 찾음)
MODEL = "claude-haiku-5-5"
PRICE = {"input": 0.10, "output": 0.50}   # USD / 100만 토큰 (비용 표시용)

Say = Callable[[str], None]          # 진행 메시지를 받을 곳 (기본 print)
OnStep = Callable[[str], None]       # 모델을 부르기 직전에 단계 이름(translate·ced·cetc·fix)을 받을 곳


class TranslateError(RuntimeError):
    """번역을 이어 갈 수 없을 때. 메시지는 사람에게 그대로 보여 준다."""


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


def _count_script(segs, key) -> tuple[int, int]:
    """원문의 (한자 수, 영어 단어 수)를 센다."""
    text = " ".join(s[key] for s in segs)
    return len(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]", text)), len(re.findall(r"[A-Za-z]+", text))


def detect_language(segs, key, say: Say = _print):
    """원문 글자를 직접 보고 언어 판단: 한자 수 vs 영어 단어 수 (한자는 한 글자가 거의 한 단어라서 단어끼리 비교).
    한자가 영어 단어보다 많으면 중국어, 아니면 영어 (영어 영상에 중국어 이름 몇 개, 중국어 영상에 영어 이름 몇 개는 괜찮음)."""
    han, latin = _count_script(segs, key)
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
    han, latin = _count_script(segs, key)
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


def last_json_array(text):
    """응답에서 마지막으로 읽을 수 있는 JSON 배열. 빈 배열 []만 있으면 [], 없으면 None."""
    for a in reversed(re.findall(r"\[\s*\{.*?\}\s*\]", text, re.S)):
        try:
            return json.loads(a)
        except json.JSONDecodeError:
            continue
    return [] if re.search(r"\[\s*\]", text) else None


def has_english_word(text):
    """수정 응답에 영어 단어(3글자 이상)가 섞이면 설명문이 섞인 것으로 보고 버림."""
    return re.search(r"[A-Za-z]{3,}", text) is not None


# ── 모델 호출 ─────────────────────────────────────────────────────────────
class Claude:
    """Claude API 를 추론(thinking) 없이 한 번씩 부른다. 부를 때마다 토큰을 더해 비용을 셈."""

    def __init__(self, model: str = MODEL, say: Say = _print):
        import anthropic
        if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
            raise TranslateError("API 키가 없어요. 환경변수(도커는 .env)에 ANTHROPIC_API_KEY 를 넣어 주세요.")
        self.client = anthropic.Anthropic(max_retries=6)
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
        else:
            raise TranslateError("모델이 응답을 3번 연속 거절했어요")
        text = "".join(b.text for b in r.content if b.type == "text").strip()
        return {"text": text, "stop_reason": r.stop_reason}

    def cost(self):
        return (self.tokens_in * PRICE["input"] + self.tokens_out * PRICE["output"]) / 1e6


# ── ① 번역단 ──────────────────────────────────────────────────────────────
def translate(llm, segs, key, prompts: Path, log, on_step: OnStep = _no_step):
    lines = "\n".join(f"[{s['segment_id']}] | {s.get('speaker_id', 'SPEAKER')} | {s.get('target_ko_syllables') or '-'} | {s[key]}"
                      for s in segs)
    prompt = fill(read_prompt(prompts, "step1_translate.txt"), transcript=lines)
    on_step("translate")
    r = llm(prompt, max_tokens=16000)
    log["calls"].append({"step": "translate", "prompt": prompt, **r})
    if r["stop_reason"] == "max_tokens":
        raise TranslateError("번역 응답이 너무 길어서 잘렸어요. 구간을 짧게 나눠 다시 해 주세요.")
    data = last_json_array(r["text"])
    if not data:
        raise TranslateError("번역 응답에서 최종 번역(JSON 배열)을 찾지 못했어요")
    try:
        by_id = {str(d["segment_id"]): d["translation_ko"] for d in data}
        suspect = {str(d["segment_id"]): d["asr_suspect"] for d in data if d.get("asr_suspect")}
    except (KeyError, TypeError, AttributeError) as e:   # 답의 줄에 칸이 빠졌으면 읽을 수 있는 말로 멈춘다
        raise TranslateError(f"번역 응답의 JSON 줄에 segment_id·translation_ko 칸이 없어요 ({e!r})") from e
    # 검사단에 넘길 맥락 분석 = 번역 응답의 1번 섹션
    m = re.search(r"^[#*\s]*2[.)]\s", r["text"], re.M)
    context = (r["text"][:m.start()] if m else r["text"][:4000]).strip()
    return by_id, suspect, context


# ── ②③④ 검사단 ──────────────────────────────────────────────────────────
def check_and_fix(llm, segs, by_id, context, key, prompts: Path, log, on_step: OnStep = _no_step):
    src = {str(s["segment_id"]): s[key] for s in segs}
    script = "\n".join(f"[{s['segment_id']}] | {s[key]} | {by_id.get(str(s['segment_id']), '')}" for s in segs)

    # ② CED: 오류가 있는 줄 고르기
    p = fill(read_prompt(prompts, "step2_find_errors.txt"), context=context, script=script)
    on_step("ced")
    r = llm(p, max_tokens=4000)
    log["calls"].append({"step": "ced", "prompt": p, **r})
    err = last_json_array(r["text"])
    if err is None:
        raise TranslateError("검사(CED) 응답에서 JSON 배열을 찾지 못했어요")
    err = [e for e in err if str(e.get("segment_id")) in by_id]
    log["ced"], log["cetc"], log["before_fix"] = err, [], {}
    if not err:
        return []

    # ③ CETC: 고른 줄의 오류 유형 분류 (NOT = 오류 아님)
    labels = json.loads((prompts / "step3_error_types.json").read_text(encoding="utf-8"))
    reported = "\n".join(f"[{e['segment_id']}] | {src[str(e['segment_id'])]} | {by_id[str(e['segment_id'])]} | {e.get('error', '')}" for e in err)
    p = fill(read_prompt(prompts, "step3_confirm_error_type.txt"), context=context, script=script, reported=reported,
             label_descriptions="\n".join(f"- {k}: {v['description']}" for k, v in labels.items()),
             label_list=", ".join(labels))
    on_step("cetc")
    r = llm(p, max_tokens=4000)
    log["calls"].append({"step": "cetc", "prompt": p, **r})
    typed = last_json_array(r["text"]) or []
    log["cetc_all"] = typed
    ced_ids = {str(e["segment_id"]) for e in err}
    found = [c for c in typed if str(c.get("segment_id")) in ced_ids and c.get("label") in labels and c["label"] != "NOT"]
    log["cetc"] = found
    if not found:
        return []

    # ④ 수정: 두 검사자가 모두 오류라고 한 줄만
    reported = "\n".join(f"[{c['segment_id']}] | {src[str(c['segment_id'])]} | {by_id[str(c['segment_id'])]} | {c['label']}: {c.get('reason', '')}" for c in found)
    p = fill(read_prompt(prompts, "step4_fix.txt"), context=context, script=script, reported=reported)
    on_step("fix")
    r = llm(p, max_tokens=4000)
    log["calls"].append({"step": "fix", "prompt": p, **r})
    found_ids = {str(c["segment_id"]) for c in found}
    for d in last_json_array(r["text"]) or []:
        sid = str(d.get("segment_id"))
        new = (d.get("translation_ko") or "").strip()
        if sid in found_ids and new and new != by_id[sid] and not has_english_word(new):
            log["before_fix"][sid] = by_id[sid]
            by_id[sid] = new
    return found


# ── 실행 ──────────────────────────────────────────────────────────────────
def run(llm, segs, lang: str | None = None, say: Say = _print, on_step: OnStep = _no_step):
    """줄 목록(전사 결과)을 번역하고 검수한다. lang 은 앞단(전사)이 알려 준 언어("en", "zh-CN", "English" 등)로,
    주면 그대로 따르고 없을 때만 원문 글자로 정한다.

    돌려주는 것: (줄마다 translation_ko 를 붙인 새 목록, 기록). 검사단이 고친 줄에는 cetc·translation_before_revision,
    전사 오류가 의심되는 이름이 있는 줄에는 asr_suspect 가 붙는다. 기록에는 모델에 보낸 프롬프트·응답 전문이 있다."""
    key = find_source_key(segs)
    code = choose_language(segs, key, lang, say)
    prompts = PROMPTS_ROOT / LANGS[code]
    log = {"lang": code, "source_key": key, "calls": []}
    by_id, suspect, context = translate(llm, segs, key, prompts, log, on_step)
    found = {str(c["segment_id"]): c for c in check_and_fix(llm, segs, by_id, context, key, prompts, log, on_step)}
    out = []
    for s in segs:
        sid = str(s["segment_id"])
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