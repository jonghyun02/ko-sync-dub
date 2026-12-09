"""목소리 점검 고리: 합성한 한국어 목소리를 듣고(재받아쓰기) 재고, 문제 있는 줄만 고쳐 다시 만든다.

평가자–최적화자(evaluator–optimizer) 고리. 판정은 규칙(코드)이 하고, LLM 은 '줄이기'에만 쓴다.
  재기    길이: 후처리가 최대 1.25배까지만 빠르게 하므로, 그래도 그 줄 자리(allowed_duration_sec)를 넘으면 long
          발음: Whisper 로 다시 받아써서 대사와 글자 오류율(CER)이 크면 garbled(웅얼거림·반복·끊김)
  고치기  garbled → 같은 대사로 다시 합성(VoxCPM 은 매번 다른 표본을 뽑는다)
          long    → LLM 이 뜻을 지키며 목표 음절로 줄이고 다시 합성. 줄인 대사는 대본에도 반영(되돌리기 가능)
  멈춤    모두 ok 이거나 MAX_ROUNDS 를 다 쓰면 끝. 끝까지 못 고친 줄은 결과에 남겨 대화창에 알린다.
"""

from __future__ import annotations

import math
import re
import shutil
import time
from pathlib import Path
from typing import Callable

LONG_RATIO = 1.25          # stage5 가 쓰는 최대 배속
LONG_SLACK_S = 0.2         # 이만큼은 넘쳐도 봐준다(다음 줄과의 틈)
CER_BAD = 0.35             # 이보다 크면 못 알아듣는 소리로 본다
MIN_CHARS_FOR_CER = 4      # 너무 짧은 줄은 CER 이 들쭉날쭉해서 보지 않는다
MAX_ROUNDS = 2

_KEEP = re.compile(r"[^0-9a-z가-힣]")
_LATIN_DIGIT = re.compile(r"[0-9A-Za-z]")

SHORTEN_SYSTEM = """당신은 한국어 더빙 대사를 다듬는 작가입니다. 성우가 정해진 시간 안에 말할 수 있도록 대사를 줄입니다.
규칙
1. 원문(en)의 핵심 뜻을 지키고, 지금 대사(ko)의 말투(존댓말·반말)와 용어를 그대로 씁니다.
2. 각 줄의 음절 수(공백·문장부호 제외 한글 글자 수)를 max_syllables 이하로 씁니다.
3. 덜 중요한 꾸밈말, 반복, 군말부터 뺍니다. 숫자·고유명사는 지킵니다.
4. 앞뒤 줄(context)과 자연스럽게 이어지게 씁니다."""

SHORTEN_SCHEMA = {
    "type": "object",
    "properties": {"lines": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "integer"}, "ko": {"type": "string"}},
        "required": ["id", "ko"], "additionalProperties": False}}},
    "required": ["lines"], "additionalProperties": False,
}


def normalize(text: str) -> str:
    return _KEEP.sub("", (text or "").lower())


def cer(ref: str, hyp: str) -> float:
    """글자 오류율 = 편집 거리 / 정답 글자 수(공백·문장부호 빼고)."""
    r, h = normalize(ref), normalize(hyp)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1] / len(r)


def syllables(text: str) -> int:
    return len(re.findall(r"[가-힣]", text or ""))


def judge(seg: dict, heard: str | None) -> dict:
    """한 줄을 잰다. heard 는 다시 받아쓴 글(없으면 발음은 안 봄)."""
    raw = float(seg.get("raw_tts_duration_sec") or 0.0)
    allowed = float(seg.get("allowed_duration_sec") or seg.get("orig_duration_sec") or 0.0)
    fit = raw / LONG_RATIO                       # 최대로 빠르게 했을 때 길이
    over = round(fit - allowed, 2) if allowed else 0.0
    out = {"n": seg["segment_id"], "raw_s": round(raw, 2), "allowed_s": round(allowed, 2), "over_s": over}
    ko = seg.get("translated_ko", "")
    # 영어 낱말·숫자가 든 줄은 Whisper 가 한글로 받아써(GPU → 지피유) CER 이 부풀므로 발음은 보지 않는다
    if heard is not None and len(normalize(ko)) >= MIN_CHARS_FOR_CER and not _LATIN_DIGIT.search(ko):
        out["cer"] = round(cer(ko, heard), 3)
        out["heard"] = heard[:120]
    if out.get("cer", 0.0) > CER_BAD:
        out["verdict"] = "garbled"
    elif allowed and over > LONG_SLACK_S:
        out["verdict"] = "long"
    else:
        out["verdict"] = "ok"
    return out


def _worse(a: dict, b: dict) -> bool:
    """a 가 b 보다 나쁜 테이크인지(발음 오류율, 그다음 넘친 길이)."""
    return (a.get("cer", 0.0), a["over_s"]) > (b.get("cer", 0.0), b["over_s"])


def target_syllables(seg: dict) -> int:
    """늘 쓰던 말 빠르기로 그 자리에 들어갈 음절 수(지금 음절 × 들어갈 길이/지금 길이, 조금 여유)."""
    raw = float(seg.get("raw_tts_duration_sec") or 0.0)
    allowed = float(seg.get("allowed_duration_sec") or 0.0)
    now = syllables(seg.get("translated_ko", ""))
    if raw <= 0 or allowed <= 0 or now <= 0:
        return max(1, now - 2)
    return max(2, min(now - 1, math.floor(now * allowed * LONG_RATIO / raw * 0.92)))


def _user_kept(seg: dict) -> bool:
    """사용자가 이 길이를 골랐는가: 대화로 직접 고쳤거나(edited_in_chat), 점검이 줄인 것을 되돌렸다(qa_keep)."""
    return bool(seg.get("edited_in_chat") or seg.get("qa_keep"))


def run(manifest: list[dict], *, transcribe: Callable[[list[dict]], dict[int, str]] | None,
        synthesize: Callable[[list[dict]], None], shorten: Callable[[list[dict], list[dict]], dict[int, str]],
        on_progress: Callable[[float, str], None] = lambda f, d: None, max_rounds: int = MAX_ROUNDS) -> dict:
    """manifest(tts 결과, 줄마다 raw_tts_duration_sec 등)를 고쳐 쓰고 보고서를 돌려준다.

    transcribe(segs) -> {줄 번호: 들은 글}   (None 이면 발음은 안 보고 길이만 본다. 도중에 실패해도 길이만으로 계속)
    synthesize(segs)                         그 줄들만 다시 합성(seg 의 raw_tts_* 를 고침)
    shorten(segs, manifest) -> {줄 번호: 새 대사}
    대화로 사용자가 직접 고친 줄(edited_in_chat)과 점검이 줄인 것을 되돌린 줄(qa_keep)은 줄이지 않는다.
    같은 대사로 다시 합성한 테이크가 앞 테이크보다 나쁘면 앞 테이크를 되살린다.
    """
    t0 = time.time()
    by_id = {s["segment_id"]: s for s in manifest}
    history: list[dict] = []
    shortened: dict[int, dict] = {}
    resynth: dict[int, int] = {}
    takes: dict[int, tuple[dict, dict, str | None]] = {}   # 줄 번호 → (가장 좋은 판정, 그때 seg 값, 소리 사본)
    errors: list[str] = []
    todo = list(manifest)
    first: list[dict] = []
    latest: dict[int, dict] = {}   # 줄마다 마지막으로 잰 결과(앞 회차에 고쳐진 줄은 다시 재지 않는다)
    for rnd in range(max_rounds + 1):
        on_progress(rnd / (max_rounds + 1), f"점검 {rnd + 1}회차: {len(todo)}줄 듣는 중")
        heard: dict[int, str] = {}
        if transcribe:
            try:
                heard = transcribe(todo)
            except Exception as e:  # noqa: BLE001  못 들으면 이후로는 길이만 본다
                errors.append(f"다시 받아쓰기 실패(이후 길이만 봄): {e}"[:200])
                transcribe = None
        checks = [judge(s, heard.get(s["segment_id"]) if transcribe else None) for s in todo]
        if rnd == 0:
            first = checks
        for ck in checks:  # 같은 대사로 다시 합성한 줄: 앞 테이크가 더 좋았으면 그것을 남긴다
            prev = takes.get(ck["n"])
            if prev and by_id[ck["n"]].get("translated_ko") == prev[1].get("translated_ko") and _worse(ck, prev[0]):
                _restore_take(by_id[ck["n"]], prev)
                ck = dict(prev[0], restored=True)
            latest[ck["n"]] = ck
        bad = [latest[c["n"]] for c in checks if latest[c["n"]]["verdict"] != "ok"]
        history.append({"round": rnd, "checked": len(checks), "bad": [{"n": c["n"], "verdict": c["verdict"]} for c in bad]})
        # 사용자가 직접 고친 긴 줄은 줄이지도, 다시 합성하지도 않는다(다시 합성해도 길이는 거의 같음)
        bad = [c for c in bad if not (c["verdict"] == "long" and _user_kept(by_id[c["n"]]))]
        if not bad or rnd == max_rounds:
            break
        long_ids = [c["n"] for c in bad if c["verdict"] == "long"]
        this_round: dict[int, str] = {}
        if long_ids:
            on_progress((rnd + 0.4) / (max_rounds + 1), f"긴 줄 {len(long_ids)}개 줄이는 중")
            try:
                new = shorten([by_id[i] for i in long_ids], manifest)
            except Exception as e:  # noqa: BLE001  줄이기 실패는 점검 실패가 아니다(그 줄은 그대로 둠)
                new = {}
                history[-1]["shorten_error"] = str(e)[:200]
            for i, ko in new.items():
                seg = by_id.get(i)
                ko = (ko or "").strip()
                if seg is None or i not in long_ids or not ko or ko == seg.get("translated_ko"):
                    continue
                if syllables(ko) >= syllables(seg["translated_ko"]):
                    continue  # 줄지 않은 답은 버린다
                this_round[i] = seg["translated_ko"]
                shortened.setdefault(i, {"id": i, "before": seg["translated_ko"]})["after"] = ko
                seg["translated_ko"] = ko
                seg["actual_ko_syllables"] = syllables(ko)
        again = [by_id[c["n"]] for c in bad]
        for sg in again:
            resynth[sg["segment_id"]] = resynth.get(sg["segment_id"], 0) + 1
            if sg["segment_id"] not in this_round:  # 같은 대사로 다시 합성: 지금 테이크를 보관
                _keep_take(takes, latest[sg["segment_id"]], sg, rnd)
        on_progress((rnd + 0.7) / (max_rounds + 1), f"{len(again)}줄 다시 합성하는 중")
        t_synth = time.time()
        try:
            synthesize(again)
        except Exception as e:  # noqa: BLE001  다시 합성이 실패하면 고리를 멈추고, 소리가 안 바뀐 줄의 대사는 되돌린다
            errors.append(f"다시 합성 실패: {e}"[:200])
            for i, before in this_round.items():
                if not _rewritten_since(by_id[i], t_synth):
                    by_id[i]["translated_ko"] = before
                    by_id[i]["actual_ko_syllables"] = syllables(before)
                    entry = shortened.get(i)
                    if entry and entry["before"] == before:
                        shortened.pop(i)
                    elif entry:
                        entry["after"] = before
            break
        todo = again
    for prev in takes.values():  # 테이크 사본 정리
        if prev[2]:
            Path(prev[2]).unlink(missing_ok=True)
    remaining = [c for c in latest.values() if c["verdict"] != "ok"]
    for sg in manifest:
        ck = latest.get(sg["segment_id"])
        if ck:
            sg["qa"] = {k: ck[k] for k in ("verdict", "cer", "over_s", "restored") if k in ck}
    first_bad = [c for c in first if c["verdict"] != "ok"]
    return {
        "checked": len(manifest), "first_bad": len(first_bad), "rounds": len(history) - 1,
        "fixed": sorted({c["n"] for c in first_bad} - {c["n"] for c in remaining}),
        "remaining": [{"n": c["n"], "verdict": c["verdict"], **({"cer": c["cer"]} if "cer" in c else {}),
                       "over_s": c["over_s"],
                       **({"user_edit": True} if _user_kept(by_id[c["n"]]) else {})} for c in remaining],
        "shortened": list(shortened.values()), "resynth": resynth, "history": history, "errors": errors,
        "asr": bool(transcribe), "duration_s": round(time.time() - t0, 1),
    }


def _keep_take(takes: dict, check: dict, seg: dict, rnd: int) -> None:
    """다시 합성하기 전 테이크를 보관한다(가장 좋은 것만). 소리 파일이 있으면 사본을 둔다."""
    n = seg["segment_id"]
    prev = takes.get(n)
    if prev and not _worse(prev[0], check):
        return
    copy_path = None
    src = seg.get("raw_tts_path")
    if src and Path(src).is_file():
        copy_path = f"{src}.take{rnd}.wav"
        shutil.copyfile(src, copy_path)
    if prev and prev[2]:
        Path(prev[2]).unlink(missing_ok=True)
    fields = {k: seg.get(k) for k in ("translated_ko", "raw_tts_duration_sec", "duration_ratio", "ref_mode",
                                      "ref_wav_used", "seg_snr_db")}
    takes[n] = (check, fields, copy_path)


def _restore_take(seg: dict, take: tuple[dict, dict, str | None]) -> None:
    _check, fields, copy_path = take
    if copy_path and Path(copy_path).is_file() and seg.get("raw_tts_path"):
        shutil.copyfile(copy_path, seg["raw_tts_path"])
    seg.update({k: v for k, v in fields.items() if v is not None})


def _rewritten_since(seg: dict, t: float) -> bool:
    p = seg.get("raw_tts_path")
    try:
        return bool(p) and Path(p).stat().st_mtime >= t - 1
    except OSError:
        return False


def summary_text(rep: dict | None) -> str:
    """대화창 알림에 붙일 한 줄."""
    if not rep or rep.get("skipped"):
        return ""
    if not rep.get("first_bad"):
        return f"목소리 점검: {rep['checked']}줄 모두 괜찮았어요."
    parts = [f"목소리 점검: {rep['first_bad']}줄에 문제가 있어 {len(rep['fixed'])}줄을 고쳤어요"]
    if rep.get("shortened"):
        parts.append(f"(그중 {len(rep['shortened'])}줄은 대사를 줄였어요: "
                     + ", ".join(f"{x['id']}번" for x in rep["shortened"][:6]) + ")")
    text = " ".join(parts) + "."
    if rep.get("remaining"):
        names = {"long": "김", "garbled": "발음 흐림"}
        text += " 못 고친 줄: " + ", ".join(f"{x['n']}번({names.get(x['verdict'], x['verdict'])})"
                                        for x in rep["remaining"][:6]) + "."
    return text


# ---------------------------------------------------------------- 진짜 부품(실행기가 씀)

def make_llm_shortener(title: str = "") -> Callable[[list[dict], list[dict]], dict[int, str]]:
    import json

    import llm

    def shorten(segs: list[dict], manifest: list[dict]) -> dict[int, str]:
        idx = {s["segment_id"]: k for k, s in enumerate(manifest)}
        lines = []
        for s in segs:
            k = idx[s["segment_id"]]
            ctx = [manifest[j].get("translated_ko", "") for j in (k - 1, k + 1) if 0 <= j < len(manifest)]
            lines.append({"id": s["segment_id"], "en": s.get("source_en", ""), "ko": s.get("translated_ko", ""),
                          "syllables": syllables(s.get("translated_ko", "")), "max_syllables": target_syllables(s),
                          "context": ctx})
        user = (f"영상 제목: {title}\n" if title else "") + json.dumps({"lines": lines}, ensure_ascii=False, indent=1)
        data, _meta = llm.structured(SHORTEN_SYSTEM, user, SHORTEN_SCHEMA, purpose="tts_qa_shorten")
        return {int(x["id"]): str(x["ko"]) for x in data.get("lines") or [] if "id" in x}

    return shorten


def make_whisper_transcriber(device: str, model_name: str):
    """(transcribe, close). 한국어로 다시 받아쓴다. 모델은 점검이 끝나면 내린다."""
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel

    if device == "cuda":  # dubpipe 받아쓰기 단계와 같이, pip 로 깐 CUDA DLL(cublas 등) 폴더를 먼저 등록한다
        from pipeline.utils import register_windows_cuda_dll_dirs

        register_windows_cuda_dll_dirs()
    compute = "int8_float16" if device == "cuda" else "int8"
    model = WhisperModel(model_name, device=device, compute_type=compute)

    def transcribe(segs: list[dict]) -> dict[int, str]:
        import librosa

        out = {}
        for s in segs:
            y, sr = sf.read(s["raw_tts_path"], dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != 16000:
                y = librosa.resample(y, orig_sr=sr, target_sr=16000)
            parts, _ = model.transcribe(np.asarray(y, dtype=np.float32), language="ko", beam_size=3,
                                        vad_filter=False, condition_on_previous_text=False)
            out[s["segment_id"]] = " ".join(p.text.strip() for p in parts).strip()
        return out

    def close() -> None:
        nonlocal model
        del model

    return transcribe, close


def save_shortened_to_script(work: Path, st: dict, shortened: list[dict]) -> None:
    """줄인 대사를 대본(manifest_translate)에도 넣는다. 바꾸기 전 대본은 대화창 되돌리기로 돌릴 수 있게 남긴다."""
    if not shortened:
        return
    import copy

    import chat_agent
    from jsonio import read_json, write_json_atomic

    path = work / "manifest_translate.json"
    script = (read_json(path) or {}).get("segments") or []
    chat_agent._save_snapshot(work, copy.deepcopy(script), st)
    new = {x["id"]: x["after"] for x in shortened}
    for s in script:
        if s["segment_id"] in new:
            s["translated_ko"] = new[s["segment_id"]]
            s["actual_ko_syllables"] = syllables(new[s["segment_id"]])
            s["edited_by_qa"] = True
    write_json_atomic(path, {"segments": script})
