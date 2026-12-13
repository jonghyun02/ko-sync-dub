"""중국어 → 한국어 더빙 번역 (최종판: 번역단 + 검사단)

입력: 2_transcribe_chinese.ipynb 가 만든 전사 JSON (segment_id, speaker_id, source_zh, target_ko_syllables, ...)
출력: 입력 JSON의 각 줄에 translation_ko(최종 번역)를 덧붙인 JSON

구조 (모델 호출 2~4번)
  ① 번역단  prompts/chinese/step1_translate.txt           대본 전체를 한 번에 번역 (맥락 분석 → 단서 → 현상 탐지 → 점검 → 번역)
  ② CED     prompts/chinese/step2_find_errors.txt         독립 검사자 1: 치명적 오류가 있는 줄을 고름 (없으면 여기서 끝)
  ③ CETC    prompts/chinese/step3_confirm_error_type.txt  독립 검사자 2: ②가 고른 줄의 오류 유형 분류. NOT(오류 아님)이면 안 고침
  ④ 수정    prompts/chinese/step4_fix.txt                 ②와 ③이 모두 오류라고 한 줄만 고침

모델: Claude Haiku 5.5, 추론(thinking) 끔.

사용
  pip install anthropic
  .env 파일에 ANTHROPIC_API_KEY=... 한 줄 (.env.example 참고)
  python 4_translate_chinese_to_korean.py my_video_transcript.json
  → my_video_transcript_ko.json (번역 결과), my_video_transcript_ko.log.json (모든 프롬프트·응답·검사 기록)
"""
import argparse
import json
import os
import re
from pathlib import Path

LANG = "chinese"                  # 원문 언어 (prompts/chinese/ 사용)
SOURCE_KEY = "source_zh"          # 전사 JSON에서 원문이 들어 있는 칸 이름
HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "prompts" / LANG
MODEL = "claude-haiku-5-5"
PRICE = {"input": 0.10, "output": 0.50}   # USD / 100만 토큰 (비용 표시용)


# ── 도구 ──────────────────────────────────────────────────────────────────
def read_prompt(name):
    """프롬프트 파일을 읽음. '//'로 시작하는 줄(설명)은 빼고 모델에 보냄."""
    raw = (PROMPTS / name).read_text(encoding="utf-8")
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


def load_api_key():
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    env = HERE / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("ANTHROPIC_API_KEY="):
                os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
                return
    raise SystemExit("API 키가 없어요. 이 폴더의 .env 파일에 ANTHROPIC_API_KEY=... 한 줄을 넣어 주세요.")


# ── 모델 호출 ─────────────────────────────────────────────────────────────
class Claude:
    def __init__(self):
        import anthropic
        load_api_key()
        self.client = anthropic.Anthropic(max_retries=6)
        self.tokens_in = self.tokens_out = 0

    def __call__(self, prompt, max_tokens):
        kw = dict(model=MODEL, max_tokens=max_tokens, thinking={"type": "disabled"},
                  messages=[{"role": "user", "content": prompt}])
        for attempt in range(3):   # 안전 필터가 가끔 번역 요청을 잘못 거절함 → 최대 3번까지 다시 요청
            r = self.client.messages.create(**kw)
            self.tokens_in += r.usage.input_tokens
            self.tokens_out += r.usage.output_tokens
            if r.stop_reason != "refusal":
                break
            print(f"  [거절 {attempt + 1}/3] 다시 요청해요", flush=True)
        else:
            raise RuntimeError("모델이 응답을 3번 연속 거절했어요")
        text = "".join(b.text for b in r.content if b.type == "text").strip()
        return {"text": text, "stop_reason": r.stop_reason}

    def cost(self):
        return (self.tokens_in * PRICE["input"] + self.tokens_out * PRICE["output"]) / 1e6


# ── ① 번역단 ──────────────────────────────────────────────────────────────
def translate(llm, segs, log):
    lines = "\n".join(f"[{s['segment_id']}] | {s.get('speaker_id', 'SPEAKER')} | {s.get('target_ko_syllables') or '-'} | {s[SOURCE_KEY]}"
                      for s in segs)
    prompt = fill(read_prompt("step1_translate.txt"), transcript=lines)
    r = llm(prompt, max_tokens=16000)
    log["calls"].append({"step": "translate", "prompt": prompt, **r})
    if r["stop_reason"] == "max_tokens":
        raise RuntimeError("응답이 너무 길어서 잘렸어요. 영상을 나눠서 전사해 주세요.")
    data = last_json_array(r["text"])
    if not data:
        raise ValueError("번역 응답에서 최종 번역(JSON 배열)을 찾지 못했어요")
    by_id = {str(d["segment_id"]): d["translation_ko"] for d in data}
    suspect = {str(d["segment_id"]): d["asr_suspect"] for d in data if d.get("asr_suspect")}
    # 검사단에 넘길 맥락 분석 = 번역 응답의 1번 섹션
    m = re.search(r"^[#*\s]*2[.)]\s", r["text"], re.M)
    context = (r["text"][:m.start()] if m else r["text"][:4000]).strip()
    return by_id, suspect, context


# ── ②③④ 검사단 ──────────────────────────────────────────────────────────
def check_and_fix(llm, segs, by_id, context, log):
    src = {str(s["segment_id"]): s[SOURCE_KEY] for s in segs}
    script = "\n".join(f"[{s['segment_id']}] | {s[SOURCE_KEY]} | {by_id.get(str(s['segment_id']), '')}" for s in segs)

    # ② CED: 오류가 있는 줄 고르기
    p = fill(read_prompt("step2_find_errors.txt"), context=context, script=script)
    r = llm(p, max_tokens=4000)
    log["calls"].append({"step": "ced", "prompt": p, **r})
    err = last_json_array(r["text"])
    if err is None:
        raise ValueError("CED 응답에서 JSON 배열을 찾지 못했어요")
    err = [e for e in err if str(e.get("segment_id")) in by_id]
    log["ced"], log["cetc"], log["before_fix"] = err, [], {}
    if not err:
        return []

    # ③ CETC: 고른 줄의 오류 유형 분류 (NOT = 오류 아님)
    labels = json.loads((PROMPTS / "step3_error_types.json").read_text(encoding="utf-8"))
    reported = "\n".join(f"[{e['segment_id']}] | {src[str(e['segment_id'])]} | {by_id[str(e['segment_id'])]} | {e.get('error', '')}" for e in err)
    p = fill(read_prompt("step3_confirm_error_type.txt"), context=context, script=script, reported=reported,
             label_descriptions="\n".join(f"- {k}: {v['description']}" for k, v in labels.items()),
             label_list=", ".join(labels))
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
    p = fill(read_prompt("step4_fix.txt"), context=context, script=script, reported=reported)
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
def run(llm, segs):
    log = {"calls": []}
    by_id, suspect, context = translate(llm, segs, log)
    found = {str(c["segment_id"]): c for c in check_and_fix(llm, segs, by_id, context, log)}
    out = []
    for s in segs:
        sid = str(s["segment_id"])
        if sid not in by_id:
            raise ValueError(f"{sid}번 줄 번역이 응답에 없어요")
        row = {**s, "translation_ko": by_id[sid]}
        if sid in found:
            row["cetc"] = {"label": found[sid]["label"], "reason": found[sid].get("reason", "")}
        if sid in log["before_fix"]:
            row["translation_before_revision"] = log["before_fix"][sid]
        if sid in suspect:
            row["asr_suspect"] = suspect[sid]   # 전사 오류가 의심되는 이름 (표시만 하고 고치지 않음)
        out.append(row)
    return out, log


def main():
    ap = argparse.ArgumentParser(description="중국어 → 한국어 더빙 번역 (번역단 + 검사단)")
    ap.add_argument("input", help="전사 JSON 파일 (2_transcribe_chinese.ipynb 결과)")
    ap.add_argument("-o", "--output", help="결과 JSON 파일 (기본: <입력이름>_ko.json)")
    args = ap.parse_args()

    inp = Path(args.input)
    out_path = Path(args.output) if args.output else inp.with_name(inp.stem + "_ko.json")
    segs = json.loads(inp.read_text(encoding="utf-8"))
    print(f"{inp.name}: {len(segs)}줄 번역 시작", flush=True)

    llm = Claude()
    out, log = run(llm, segs)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    out_path.with_suffix(".log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"완료: {out_path}")
    print(f"검사단이 오류로 본 줄 {len(log.get('ced', []))}개 → 확인된 줄 {len(log.get('cetc', []))}개 → 고친 줄 {len(log.get('before_fix', {}))}개")
    print(f"비용 약 ${llm.cost():.4f}")


if __name__ == "__main__":
    main()
