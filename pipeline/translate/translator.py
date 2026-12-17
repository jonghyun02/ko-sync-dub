"""번역단 + 검사단: 대본을 번역하고, 독립 검사자 둘이 모두 오류라고 본 줄만 고칩니다(긴 대본은 구간을 나눠 처리).


<처리 순서 정리>
  ① 번역단  prompts/<언어>/step1_translate.txt           대본 전체를 한 번에 번역 (맥락 분석 → 단서 → 현상 탐지 → 점검 → 번역)
  ② CED     prompts/<언어>/step2_find_errors.txt         독립 검사자 1: 치명적 오류가 있는 줄을 고름 (없으면 여기서 끝)
  ③ CETC    prompts/<언어>/step3_confirm_error_type.txt  독립 검사자 2: ②가 고른 줄의 오류 유형 분류. NOT(오류 아님)이면 안 고침
  ④ 수정    prompts/<언어>/step4_fix.txt                 ②와 ③이 모두 오류라고 한 줄만 고침


<모델과 원문 언어 정리>
모델: Claude Haiku 5.5, 추론(thinking) 끔. 짧은 영상은 한 번에(호출 2~4번), 긴 대본은 구간을 나눠 번역·검수합니다.
구간 나누기: MAX_CHUNK_SEGS 문장 또는 MAX_CHUNK_CHARS 글자를 넘으면 나누고, 뒤 구간에는 첫 구간의 맥락 분석을 넘깁니다.
          그래도 응답이 max_tokens 에 걸리면 그 구간을 절반으로 나눠 다시 묻습니다(한 문장이 될 때까지).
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
TRANSLATE_MAX_TOKENS = 16000              # 번역단 한 번 호출의 최대 출력 토큰
CHECK_MAX_TOKENS = 8000                   # 검사단(CED·CETC·수정) 한 번 호출의 최대 출력 토큰
MAX_CHUNK_SEGS = 50                       # 한 번에 번역할 최대 문장 수 (넘으면 구간을 나눔)
MAX_CHUNK_CHARS = 6000                    # 한 번에 번역할 원문 최대 글자 수 (넘으면 구간을 나눔)
PREV_CONTEXT_CHARS = 2000                 # 뒤 구간에 넘길 앞 구간 맥락 분석의 최대 글자 수
JSON_RETRY_MAX = 3                        # JSON 파싱 실패 시 단계당 최대 시도 횟수(최초 1회 + 재시도 2회)
JSON_RETRY_DELAY = 1.5                    # JSON 파싱 재시도 기본 대기(초, 시도 횟수에 비례)
_JSON_RETRY_REMINDER = (
    "\n\n[FORMAT REMINDER] End your response with a strictly valid JSON array inside a "
    "```json ... ``` code block containing every required key. "
    "Escape any double quotes inside strings (\\\") and do not leave trailing commas."
)

Say = Callable[[str], None]          # 진행 메시지를 받을 곳 (기본 print)
OnStep = Callable[[str], None]       # 모델을 부르기 직전에 단계 이름(translate·ced·cetc·fix)을 받을 곳
OnChunk = Callable[[int, int], None] # 구간을 시작할 때 (지금 구간 번호(1부터), 전체 구간 수)를 받을 곳


class TranslateError(RuntimeError):
    """번역을 이어 갈 수 없을 때. 메시지는 사람에게 그대로 보여 줍니다."""


class _TruncatedError(TranslateError):
    """응답이 max_tokens 에 걸려 잘렸을 때. 구간이 두 문장 이상이면 절반으로 나눠 다시 묻습니다."""


class _JsonFormatError(TranslateError):
    """응답에서 유효한 JSON 배열을 찾지 못했거나 필수 칸·줄이 빠졌을 때."""


def _print(msg: str) -> None:
    print(msg, flush=True)


def _no_step(step: str) -> None:
    pass


def _no_chunk(idx: int, total: int) -> None:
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


def _strip_trailing_commas(s: str) -> str:
    """JSON 문자열 리터럴 바깥의 후행 쉼표(, } 또는 , ])만 안전하게 제거합니다."""
    return re.sub(
        r'("(?:\\.|[^"\\])*")|,\s*([}\]])',
        lambda m: m.group(1) if m.group(1) is not None else m.group(2),
        s,
    )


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
            try:
                val = json.loads(_strip_trailing_commas(body))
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
    # 3. 엄격 파싱이 실패했을 때만 본문의 후행 쉼표 배열(`[ { ... , } , ]`)을 한 번 더 복구 시도
    if best_val is None:
        for m in re.finditer(r"\[\s*\{", text):
            idx = m.start()
            cleaned = _strip_trailing_commas(text[idx:])
            try:
                val, rel_end = dec.raw_decode(cleaned, 0)
            except json.JSONDecodeError:
                continue
            if isinstance(val, list) and _matches_json_array(val, required_keys, allow_empty=allow_empty, strict_keys=strict_keys):
                end = idx + rel_end
                if end > best_end:
                    best_end, best_val = end, val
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


# ── 구간 나누기 ───────────────────────────────────────────────────────────
def split_chunks(segs, key: str, max_segs: int = MAX_CHUNK_SEGS, max_chars: int = MAX_CHUNK_CHARS) -> list[list[dict]]:
    """긴 대본을 응답이 max_tokens 에 걸리지 않게 문장 수·글자 수 기준으로 나눕니다(원래 순서 유지)."""
    if not segs:
        return []
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    chars = 0
    for s in segs:
        n = len(s[key])
        if cur and (len(cur) >= max_segs or chars + n > max_chars):
            chunks.append(cur)
            cur, chars = [], 0
        cur.append(s)
        chars += n
    if cur:
        chunks.append(cur)
    return chunks


def _call_json_array(
    llm,
    step: str,
    step_label: str,
    prompt: str,
    max_tokens: int,
    log,
    on_step: OnStep,
    say: Say,
    *,
    required_keys: tuple[str, ...],
    allow_empty: bool = True,
    strict_keys: bool = False,
    truncated_msg: str,
    missing_msg: str,
):
    """LLM 호출 후 JSON 배열을 추출합니다. max_tokens 잘림은 즉시 _TruncatedError, JSON 파싱 실패는 자동 재시도."""
    for attempt in range(JSON_RETRY_MAX):
        req_prompt = prompt if attempt == 0 else (prompt + _JSON_RETRY_REMINDER)
        on_step(step)
        r = llm(req_prompt, max_tokens=max_tokens)
        log["calls"].append({"step": step, "prompt": req_prompt, **r})
        if r.get("stop_reason") == "max_tokens":
            raise _TruncatedError(truncated_msg)
        data = last_json_array(
            r["text"],
            required_keys=required_keys,
            allow_empty=allow_empty,
            strict_keys=strict_keys,
        )
        if data is not None:
            return data, r
        tail = _one_line(r["text"][-240:])
        if attempt + 1 < JSON_RETRY_MAX:
            say(f"  [{step_label} JSON 재시도 {attempt + 1}/{JSON_RETRY_MAX - 1}] {missing_msg} "
                f"(stop={r.get('stop_reason')}, len={len(r['text'])}) — 다시 요청해요")
            if JSON_RETRY_DELAY > 0:
                time.sleep(JSON_RETRY_DELAY * (attempt + 1))
        else:
            say(f"  [{step_label} JSON 최종 실패] {missing_msg} "
                f"(stop={r.get('stop_reason')}, len={len(r['text'])}, 끝부분={tail!r})")
    raise _JsonFormatError(missing_msg)


# ── ① 번역단 ──────────────────────────────────────────────────────────────
def translate(llm, segs, key, prompts: Path, log, on_step: OnStep = _no_step, prev_context: str = "",
              say: Say = _print):
    lines = "\n".join(
        f"[{_norm_sid(s['segment_id'])}] | {_one_line(s.get('speaker_id', 'SPEAKER'))} | {s.get('target_ko_syllables') or '-'} | {_one_line(s[key])}"
        for s in segs
    )
    prompt = fill(read_prompt(prompts, "step1_translate.txt"), transcript=lines)
    if prev_context:   # 뒤 구간: 앞 구간에서 정한 이름·용어·말투를 이어 가게 맥락 분석을 원문 앞에 끼웁니다
        ctx_block = ("\n\n# Context from earlier part of the same video "
                     "(keep names, terms, and speech levels consistent with this)\n"
                     + prev_context[:PREV_CONTEXT_CHARS] + "\n")
        marker = "\n# Transcript "
        prompt = prompt.replace(marker, ctx_block + marker, 1) if marker in prompt else prompt + ctx_block
    wanted = {_norm_sid(s["segment_id"]) for s in segs}
    for attempt in range(JSON_RETRY_MAX):
        req_prompt = prompt if attempt == 0 else (prompt + _JSON_RETRY_REMINDER)
        on_step("translate")
        r = llm(req_prompt, max_tokens=TRANSLATE_MAX_TOKENS)
        log["calls"].append({"step": "translate", "prompt": req_prompt, **r})
        if r.get("stop_reason") == "max_tokens":
            raise _TruncatedError("번역 응답이 너무 길어서 잘렸어요. 구간을 짧게 나눠 다시 해 주세요.")
        try:
            data = last_json_array(r["text"], required_keys=("segment_id", "translation_ko"), allow_empty=False)
            if not data:
                raise _JsonFormatError("번역 응답에서 최종 번역(JSON 배열)을 찾지 못했어요")
            try:
                by_id: dict[str, str] = {}
                suspect: dict[str, str] = {}
                for d in data:
                    sid = _norm_sid(d["segment_id"])
                    val = d["translation_ko"]
                    if not sid or not isinstance(val, str) or not val.strip():
                        raise _JsonFormatError(f"{sid or '?'}번 줄 번역이 비어 있거나 문자열이 아니에요")
                    by_id[sid] = val.strip()
                    if d.get("asr_suspect"):
                        suspect[sid] = d["asr_suspect"]
            except (KeyError, TypeError, AttributeError) as e:   # 답의 줄에 칸이 빠졌으면 읽을 수 있는 말로 멈춥니다
                raise _JsonFormatError(f"번역 응답의 JSON 줄에 segment_id·translation_ko 칸이 없어요 ({e!r})") from e
            # 검사단 호출 전에 빠진 줄을 먼저 확인해 불필요한 API 호출을 막습니다
            for sid in wanted:
                if sid not in by_id:
                    raise _JsonFormatError(f"{sid}번 줄 번역이 응답에 없어요")
            break
        except _JsonFormatError as err:
            tail = _one_line(r["text"][-240:])
            if attempt + 1 < JSON_RETRY_MAX:
                say(f"  [번역 JSON 재시도 {attempt + 1}/{JSON_RETRY_MAX - 1}] {err} "
                    f"(stop={r.get('stop_reason')}, len={len(r['text'])}) — 다시 요청해요")
                if JSON_RETRY_DELAY > 0:
                    time.sleep(JSON_RETRY_DELAY * (attempt + 1))
            else:
                say(f"  [번역 JSON 최종 실패] {err} "
                    f"(stop={r.get('stop_reason')}, len={len(r['text'])}, 끝부분={tail!r})")
                raise
    # 이 구간 밖의 줄 번호가 답에 섞여 오면 버립니다(앞 구간에서 이미 검수·수정한 줄을 덮어쓰지 않게)
    by_id = {k: v for k, v in by_id.items() if k in wanted}
    suspect = {k: v for k, v in suspect.items() if k in wanted}
    # 검사단에 넘길 맥락 분석 = 번역 응답의 1번 섹션(1번 안의 번호 목록 '2. ...' 에 잘리지 않게 2번 섹션 제목을 먼저 찾음)
    m = re.search(r"^[#*\s]*2[.)]\s*\*{0,2}\s*(?:Local\s+context|Step\s*2|국지|문맥)", r["text"], re.M | re.I)
    if not m:
        m = re.search(r"^[#*\s]*2[.)]\s", r["text"], re.M)
    context = (r["text"][:m.start()] if m else r["text"][:4000]).strip()
    return by_id, suspect, context


def _translate_adaptive(llm, segs, key, prompts: Path, log, on_step: OnStep, say: Say,
                        prev_context: str = "", *, _json_split_left: int = 1):
    """번역 응답이 max_tokens 에 걸리거나(반복 분할) JSON 파싱이 재시도 뒤에도 실패하면(최대 1회 분할) 구간을 절반으로 나눠 다시 묻습니다."""
    try:
        return translate(llm, segs, key, prompts, log, on_step, prev_context=prev_context, say=say)
    except _TruncatedError:
        if len(segs) <= 1:
            raise
        mid = len(segs) // 2
        say(f"  [자동 분할] {len(segs)}문장 번역 응답이 길어 {mid}문장 + {len(segs) - mid}문장으로 나눠 다시 물어요")
        b1, s1, c1 = _translate_adaptive(llm, segs[:mid], key, prompts, log, on_step, say, prev_context,
                                         _json_split_left=_json_split_left)
        b2, s2, c2 = _translate_adaptive(llm, segs[mid:], key, prompts, log, on_step, say, prev_context or c1,
                                         _json_split_left=_json_split_left)
        return {**b1, **b2}, {**s1, **s2}, (c1 or c2)
    except _JsonFormatError:
        if _json_split_left <= 0 or len(segs) <= 10:
            raise
        mid = len(segs) // 2
        say(f"  [자동 분할] {len(segs)}문장 번역 JSON 파싱이 재시도 뒤에도 실패해 {mid}문장 + {len(segs) - mid}문장으로 나눠 다시 물어요")
        b1, s1, c1 = _translate_adaptive(llm, segs[:mid], key, prompts, log, on_step, say, prev_context,
                                         _json_split_left=_json_split_left - 1)
        b2, s2, c2 = _translate_adaptive(llm, segs[mid:], key, prompts, log, on_step, say, prev_context or c1,
                                         _json_split_left=_json_split_left - 1)
        return {**b1, **b2}, {**s1, **s2}, (c1 or c2)


# ── ②③④ 검사단 ──────────────────────────────────────────────────────────
def check_and_fix(llm, segs, by_id, context, key, prompts: Path, log, on_step: OnStep = _no_step,
                  say: Say = _print):
    """기록(ced·cetc_all·cetc·rejected_fixes·missing_fixes)은 끝까지 마쳤을 때만 log 에 더합니다.
    도중에 응답이 잘려 절반으로 나눠 다시 물을 때 같은 줄이 두 번 쌓이지 않게 하려는 것입니다."""
    for k in ("ced", "cetc", "cetc_all", "rejected_fixes", "missing_fixes"):
        log.setdefault(k, [])
    log.setdefault("before_fix", {})
    done: dict[str, list] = {"ced": [], "cetc_all": [], "cetc": []}

    def finish(result):
        for k, v in done.items():
            log[k].extend(v)
        return result

    src = {_norm_sid(s["segment_id"]): _one_line(s[key]) for s in segs}
    script = "\n".join(
        f"[{_norm_sid(s['segment_id'])}] | {_one_line(s[key])} | {_one_line(by_id.get(_norm_sid(s['segment_id']), ''))}"
        for s in segs
    )

    # ② CED: 오류가 있는 줄 고르기
    p = fill(read_prompt(prompts, "step2_find_errors.txt"), context=context, script=script)
    err, _ = _call_json_array(
        llm, "ced", "검사(CED)", p, CHECK_MAX_TOKENS, log, on_step, say,
        required_keys=("segment_id",), strict_keys=False,
        truncated_msg="검사(CED) 응답이 너무 길어서 잘렸어요. 구간을 짧게 나눠 다시 해 주세요.",
        missing_msg="검사(CED) 응답에서 JSON 배열을 찾지 못했어요",
    )
    err = [
        {**e, "segment_id": _norm_sid(e.get("segment_id"))}
        for e in err
        if _norm_sid(e.get("segment_id")) in by_id and _norm_sid(e.get("segment_id")) in src
    ]
    done["ced"] = err
    if not err:
        return finish([])

    # ③ CETC: 고른 줄의 오류 유형 분류 (NOT = 오류 아님)
    labels = json.loads((prompts / "step3_error_types.json").read_text(encoding="utf-8"))
    reported = "\n".join(
        f"[{e['segment_id']}] | {src[e['segment_id']]} | {_one_line(by_id[e['segment_id']])} | {_one_line(e.get('error', ''))}"
        for e in err
    )
    p = fill(read_prompt(prompts, "step3_confirm_error_type.txt"), context=context, script=script, reported=reported,
             label_descriptions="\n".join(f"- {k}: {v['description']}" for k, v in labels.items()),
             label_list=", ".join(labels))
    typed, _ = _call_json_array(
        llm, "cetc", "검사(CETC)", p, CHECK_MAX_TOKENS, log, on_step, say,
        required_keys=("segment_id", "label"), strict_keys=False,
        truncated_msg="검사(CETC) 응답이 너무 길어서 잘렸어요. 구간을 짧게 나눠 다시 해 주세요.",
        missing_msg="검사(CETC) 응답에서 JSON 배열을 찾지 못했어요",
    )
    done["cetc_all"] = typed
    ced_ids = {e["segment_id"] for e in err}
    found = [
        {**c, "segment_id": _norm_sid(c.get("segment_id"))}
        for c in typed
        if _norm_sid(c.get("segment_id")) in ced_ids
        and isinstance(c.get("label"), str)
        and c["label"] in labels
        and c["label"] != "NOT"
    ]
    done["cetc"] = found
    if not found:
        return finish([])

    # ④ 수정: 두 검사자가 모두 오류라고 한 줄만
    reported = "\n".join(
        f"[{c['segment_id']}] | {src[c['segment_id']]} | {_one_line(by_id[c['segment_id']])} | {c['label']}: {_one_line(c.get('reason', ''))}"
        for c in found
    )
    p = fill(read_prompt(prompts, "step4_fix.txt"), context=context, script=script, reported=reported)
    fixed, _ = _call_json_array(
        llm, "fix", "수정", p, CHECK_MAX_TOKENS, log, on_step, say,
        required_keys=("segment_id", "translation_ko"), strict_keys=False,
        truncated_msg="수정 응답이 너무 길어서 잘렸어요. 구간을 짧게 나눠 다시 해 주세요.",
        missing_msg="수정 응답에서 JSON 배열을 찾지 못했어요",
    )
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
    log["rejected_fixes"].extend(rejected)
    log["missing_fixes"].extend(sorted(found_ids - seen_fixed))
    return finish(found)


def _check_and_fix_adaptive(llm, segs, by_id, context, key, prompts: Path, log, on_step: OnStep, say: Say):
    """검사·수정 응답이 max_tokens 에 걸리면 구간을 절반으로 나눠 다시 검사합니다."""
    try:
        return check_and_fix(llm, segs, by_id, context, key, prompts, log, on_step, say=say)
    except _TruncatedError:
        if len(segs) <= 1:
            raise
        mid = len(segs) // 2
        say(f"  [검사 자동 분할] {len(segs)}문장 검사 응답이 길어 {mid}문장 + {len(segs) - mid}문장으로 나눠 다시 검사해요")
        f1 = _check_and_fix_adaptive(llm, segs[:mid], by_id, context, key, prompts, log, on_step, say)
        f2 = _check_and_fix_adaptive(llm, segs[mid:], by_id, context, key, prompts, log, on_step, say)
        return [*f1, *f2]


# ── 실행 ──────────────────────────────────────────────────────────────────
def run(llm, segs, lang: str | None = None, say: Say = _print, on_step: OnStep = _no_step, *,
        max_chunk_segs: int = MAX_CHUNK_SEGS, max_chunk_chars: int = MAX_CHUNK_CHARS, on_chunk: OnChunk = _no_chunk):
    """줄 목록(전사 결과)을 번역하고 검수합니다. lang 은 앞단(전사)이 알려 준 언어("en", "zh-CN", "English" 등)로,
    주면 그대로 따르고 없을 때만 원문 글자로 정합니다.

    긴 대본은 구간을 나눠(뒤 구간은 첫 구간의 맥락 분석을 이어 받음) 번역·검수하고, 그래도 응답이 max_tokens 에
    걸리면 절반으로 나눠 다시 묻습니다. 기록의 context 는 첫 구간의 맥락 분석입니다(1차 보정이 읽음).

    돌려주는 것: (줄마다 translation_ko 를 붙인 새 목록, 기록). 검사단이 고친 줄에는 cetc·translation_before_revision,
    전사 오류가 의심되는 이름이 있는 줄에는 asr_suspect 가 붙습니다. 기록에는 모델에 보낸 프롬프트·응답 전문이 있습니다."""
    key = find_source_key(segs)
    code = choose_language(segs, key, lang, say)
    prompts = PROMPTS_ROOT / LANGS[code]
    chunks = split_chunks(segs, key, max_chunk_segs, max_chunk_chars)
    log: dict = {"lang": code, "source_key": key, "chunks": len(chunks), "calls": [],
                 "ced": [], "cetc": [], "cetc_all": [], "before_fix": {}, "rejected_fixes": [], "missing_fixes": []}
    if len(chunks) > 1:
        say(f"  긴 대본({len(segs)}문장)이라 {len(chunks)}개 구간으로 나눠 번역·검수해요")
    by_id: dict[str, str] = {}
    suspect: dict[str, str] = {}
    found: dict[str, dict] = {}
    first_context = ""
    for idx, chunk in enumerate(chunks, 1):
        on_chunk(idx, len(chunks))
        if len(chunks) > 1:
            say(f"  [구간 {idx}/{len(chunks)}] {len(chunk)}문장 번역·검수 중")
        c_by_id, c_suspect, ctx = _translate_adaptive(llm, chunk, key, prompts, log, on_step, say, first_context)
        first_context = first_context or ctx
        for c in _check_and_fix_adaptive(llm, chunk, c_by_id, ctx or first_context, key, prompts, log, on_step, say):
            found[_norm_sid(c["segment_id"])] = c
        by_id.update(c_by_id)
        suspect.update(c_suspect)
    if first_context:
        log["context"] = first_context
    for k in ("rejected_fixes", "missing_fixes"):   # 비었으면 예전처럼 기록에 남기지 않음
        if not log[k]:
            del log[k]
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