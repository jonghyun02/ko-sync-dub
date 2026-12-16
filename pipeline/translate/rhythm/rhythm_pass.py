"""1차 번역 보정 (리듬 맞추기): 1차 번역을 원화자의 '말한 시간'과 '쉬는 자리'에 맞게 고쳐 씁니다.

1차 번역(translator.run) 바로 뒤에 한 번 부릅니다. 근거·값의 출처는 같은 폴더 README.md.


<처리 순서 정리>
  ① 재기 (API 없음): 분리된 목소리(vocals.wav)와 낱말 시각(whisperx.json)으로 줄마다
     쉼 → 말한 시간 T → 원화자 빠르기 → 한국어 목표 음절 수를 잽니다.
  ② 고쳐 쓰기 (Claude 1번): 너무 긴 줄('줄이기')과 중간에 쉬는 줄('쉼 맞추기')만 후보 2개(short, fit)를 받습니다.
  ③ 고르기 (로컬): 뜻 점수(COMET-QE)가 1차보다 많이 떨어지지 않고, 1차보다 길지 않고, 말투가 같은 후보 중
     목표에 가장 가까운 것. 1차보다 나아지지 않으면 1차 그대로.
  ④ TTS 용 글: 쉼 표시(/)를 쉼표로 바꿉니다 (한국어로 끊으면 어색한 자리는 띄어쓰기만).


<부르는 방법 정리>
코드에서:
    from pipeline.translate.rhythm import run_rhythm
    rows2, log2 = run_rhythm(llm, rows, "work/s2_asr/whisperx.json", "vocals.wav", context=context_from_log(log))
CLI:
    python -m pipeline.translate.rhythm.rhythm_pass --rows 1차.json --words whisperx.json --vocals vocals.wav \
        --out 보정.json [--log 1차_log.json] [--mock]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable

import numpy as np

from pipeline.translate.translator import (
    _norm_sid,
    _one_line,
    fill as _fill_template,
    last_json_array as _last_json_array,
)
from pipeline.utils import configure_windows_console

PROMPT = Path(__file__).with_name("prompt.txt")

# ── 값 (출처 표시: [논문] [실험] [설정] → README.md 3절) ─────────────────────────
KO_ART, KO_SD = 5.99, 0.96            # [논문] 한국어 조음 속도 평균·표준편차 (이나라 외 2017)
KO_MIN, KO_MAX = round(KO_ART - 2 * KO_SD, 2), round(KO_ART + 2 * KO_SD, 2)   # 4.07 ~ 7.91 (±2SD)
FOLLOW = 0.5                          # [논문·추정] 원화자 빠르기를 따라가는 정도 (Brannon 외 2023 에서 추정)
PAUSE = 0.10                          # [논문] 이 길이 이상 조용하면 쉼 (이나라 외 2017; 유도영·신지영 2019)
KEEP = 0.25                           # [논문] 이 길이 이상 쉼은 살림(/ 표시) (Öktem 외 2019; Bain 외 2023)
DISFL = 2.0                           # [논문] 이 길이 넘는 쉼은 비유창 표시만 (유도영·신지영 2019)
SIL_DB = 35                           # [설정] 줄에서 가장 큰 소리보다 35dB 작으면 '조용'
HOP = 0.01                            # [설정] 10ms 프레임
MIN_T = 1.0                           # [논문] 말한 시간 1초 미만 줄은 손대지 않음 (김정선 2017: 짧은 발화는 원래 느림)
AVG_MIN_T = 0.5                       # [설정] 평균 빠르기 계산에서 뺄 아주 짧은 줄 (전사 오류·감탄사)
FAST, SLOW = 1.15, 0.85               # [설정] 빠름/느림 경계 (배율)
OVER, OVER_SYL = 1.1, 2               # [설정] 목표보다 10% 넘게, 2음절 이상 길면 '줄이기'
QE_DROP = 0.10                        # [설정] 뜻 점수가 1차보다 이만큼 넘게 떨어진 후보는 버림
QE_MODEL = "Unbabel/wmt20-comet-qe-da"   # [논문] 정답 없이 뜻 점수 (Rei 외 2020)
SPEED_EN = {"빠름": "fast", "보통": "normal", "느림": "slow"}

# [실험] 줄 맨 앞 기능어 바로 뒤 쉼은 머뭇거림으로 보고 / 를 붙이지 않음 (4편 영상에서 관찰). 대명사·동사는 넣지 않음.
FUNC_EN = {"a", "an", "the", "and", "but", "so", "or", "because", "then", "well", "um", "uh", "oh", "like",
           "in", "on", "at", "of", "to", "for", "with", "from", "by", "as", "if", "when", "while"}
FUNC_ZH = {"那", "那个", "这个", "就", "就是", "然后", "所以", "但是", "可是", "而且", "因为", "嗯", "呃", "啊", "哦"}

Say = Callable[[str], None]


class RhythmError(RuntimeError):
    """1차 번역 보정을 계속할 수 없을 때 (읽을 수 있는 말로 멈춤)."""


# ── 음절 세기 ────────────────────────────────────────────────────────────────
def ko_syl(t: str | None) -> int:
    return len(re.findall("[가-힣]", t or ""))


def zh_syl(t: str) -> int:
    return len(re.findall(r"[一-鿿]", t))


_CMU: dict | None = None


def en_syl(t: str) -> int:
    """영어 음절: CMU 발음 사전(cmudict)이 있으면 그것으로, 없는 낱말은 syllables 추정, 둘 다 없으면 모음 묶음 수."""
    global _CMU
    if _CMU is None:
        try:
            import cmudict
            _CMU = cmudict.dict()
        except ImportError:
            _CMU = {}
    try:
        import syllables
        guess = syllables.estimate
    except ImportError:
        guess = lambda w: len(re.findall(r"[aeiouy]+", w.lower().rstrip("e")))   # noqa: E731
    n = 0
    for w in re.findall(r"[A-Za-z']+", t):
        p = _CMU.get(w.lower())
        n += sum(ch[-1].isdigit() for ch in p[0]) if p else max(1, guess(w))
    return n


# ── ① 재기 ──────────────────────────────────────────────────────────────────
def _read(p) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8")) if isinstance(p, (str, Path)) else p


def load_words(words) -> list[dict]:
    """낱말 시각 → [{start, end, text, words:[{w, start, end}]}] (초). 팀 whisperx.json({start,end,word}, 초)과
    01_asr.json({w,start_ms,end_ms}, 밀리초) 둘 다 받습니다. 시각이 없는 낱말은 뺍니다."""
    segs = _read(words)
    segs = segs.get("segments", segs) if isinstance(segs, dict) else segs
    out = []
    for s in segs:
        ms = "start_ms" in s
        sec = (lambda v: None if v is None else v / 1000) if ms else (lambda v: v)
        ws = []
        for x in s.get("words") or []:
            a, b = sec(x.get("start_ms" if ms else "start")), sec(x.get("end_ms" if ms else "end"))
            if a is not None and b is not None:
                ws.append({"w": (x.get("w") or x.get("word") or "").strip(), "start": a, "end": b})
        st, en = sec(s.get("start_ms" if ms else "start")), sec(s.get("end_ms" if ms else "end"))
        out.append({"start": st, "end": en, "text": (s.get("text") or "").strip(), "words": ws})
    return [s for s in out if s["text"]]


def _is_zh(rows: list[dict], key: str) -> bool:
    text = " ".join(str(r.get(key) or "") for r in rows)
    han = len(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]", text))
    latin = len(re.findall(r"[A-Za-z]+", text))
    return han > latin


def _row_ko(row: dict) -> str:
    raw = row.get("translation_ko")
    if raw is None:
        raw = row.get("translated_ko")
    return str(raw or "")


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        for _ in range(40):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.05)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _match(row: dict, segs: list[dict], key: str) -> dict | None:
    """1차 줄 ↔ 낱말 시각 줄: 원문이 같은 줄 중 시작 시각이 가장 가까운 것, 없으면 2초 이내·겹치는 줄."""
    txt = str(row.get(key) or "").strip()
    same = [s for s in segs if s["text"] == txt]
    pool = same if same else segs
    near = [s for s in pool if s["start"] is not None]
    if not near:
        return None
    best = min(near, key=lambda s: abs(s["start"] - row["start_sec"]))
    if not same:
        b_end = best["end"] if best["end"] is not None else best["start"]
        overlaps = min(b_end, row["end_sec"]) > max(best["start"], row["start_sec"])
        if not overlaps and abs(best["start"] - row["start_sec"]) > 2.0:
            return None
    return best


def _hesitation(w, k, zh) -> bool:
    """k 번째 낱말 뒤의 쉼이 '줄 맨 앞 기능어 바로 뒤' 쉼인가 (앞 1~2 낱말이 전부 기능어)."""
    if k > 1:
        return False
    toks = [re.sub(r"[^\w一-鿿]", "", x["w"]).lower() for x in w[:k + 1]]
    if zh:
        return "".join(toks) in FUNC_ZH or all(t in FUNC_ZH for t in toks)
    return all(t in FUNC_EN for t in toks)


_NOISE_FLOOR_DB = -60.0


def _silent_runs(db, a, b, min_len):
    """[a, b] 초 안에서 조용한 프레임이 min_len 초 이상 이어진 구간들."""
    i0 = max(0, int(round(a / HOP)))
    i1 = max(i0, min(int(round(b / HOP)), len(db)))
    seg = db[i0:i1]
    if len(seg) == 0:
        return []
    ref = float(np.percentile(seg, 95))
    if ref <= _NOISE_FLOOR_DB:
        return [(round(a, 2), round(b, 2))] if round(b - a, 2) >= min_len else []
    quiet = seg < max(ref - SIL_DB, _NOISE_FLOOR_DB)
    runs, start = [], None
    for k, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = k
        elif not q and start is not None:
            if round((k - start) * HOP, 4) >= min_len:
                runs.append((round(a + start * HOP, 2), round(a + k * HOP, 2)))
            start = None
    return runs


def measure(rows: list[dict], words, vocals_wav, key: str) -> dict:
    """줄마다 쉼·말한 시간·빠르기·목표 음절·할 일(줄이기/쉼 맞추기/그대로)을 잽니다. API 없음."""
    if not rows:
        return {"lang": "en", "speaker_avg_sps": 0.0, "lines": []}
    import librosa

    segs = load_words(words)
    y, sr = librosa.load(str(vocals_wav), sr=16000, mono=True)
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=int(HOP * sr))[0]
    db = librosa.amplitude_to_db(rms + 1e-10)
    zh = _is_zh(rows, key)
    syl = zh_syl if zh else en_syl
    lines = []
    for r in rows:
        m_ = _match(r, segs, key)
        w = m_["words"] if m_ else []
        a = w[0]["start"] if w else r["start_sec"]
        b = w[-1]["end"] if w else r["end_sec"]
        a, b = max(a, r["start_sec"]), min(b, r["end_sec"])   # 줄 시간 밖으로 나간 낱말 시각은 자름
        if b <= a:
            a, b = r["start_sec"], r["end_sec"]
            w = []
        runs = _silent_runs(db, a, b, PAUSE)
        T = round(max(0.1, (b - a) - sum(e - s for s, e in runs)), 2)
        marks, hes = {}, []
        for s, e in runs:                     # 살릴 쉼: 쉼 가운데와 가장 가까운 낱말 경계 뒤에 /
            if round(e - s, 2) >= KEEP and len(w) > 1:
                mid = (s + e) / 2
                if mid < w[0]["end"] or mid > w[-1]["start"]:
                    continue
                k = min(range(len(w) - 1), key=lambda i: abs((w[i]["end"] + w[i + 1]["start"]) / 2 - mid))
                if _hesitation(w, k, zh):
                    hes.append(" ".join(x["w"] for x in w[:k + 1]) + f" / ({round(e - s, 2)}s)")
                    continue
                marks[k] = round(e - s, 2)
        pieces, st_i = [], 0
        for k in sorted(marks) + [len(w) - 1]:
            if not w or k < st_i:
                continue
            pa, pb = max(a, w[st_i]["start"]), min(b, w[k]["end"])
            inner = sum(max(0, min(e, pb) - max(s, pa)) for s, e in runs if min(e, pb) > max(s, pa))
            pieces.append({"text": " ".join(x["w"] for x in w[st_i:k + 1]), "T": round(max(0.05, (pb - pa) - inner), 2)})
            st_i = k + 1
        lines.append({"segment_id": r["segment_id"], "text": r[key],
                      "src_marked": " ".join(x["w"] + (" /" if i in marks else "") for i, x in enumerate(w)) if w else r[key],
                      "span": round(max(0.0, b - a), 2), "pauses": [[s, e, round(e - s, 2)] for s, e in runs],
                      "keep_pauses": len(marks), "hesitation": hes,
                      "disfluent": any(e - s > DISFL for s, e in runs),
                      "T": T, "src_syl": syl(r[key]), "pieces": pieces if marks else [], "words_found": bool(w)})
    base = [x for x in lines if x["T"] >= AVG_MIN_T] or lines
    total_t = sum(x["T"] for x in base)
    avg = (sum(x["src_syl"] for x in base) / total_t) if total_t > 0 else 0.0
    for x, r in zip(lines, rows):
        m = ((x["src_syl"] / x["T"]) / avg) if avg > 0 else 1.0
        rate = min(max(KO_ART * (1 + FOLLOW * (m - 1)), KO_MIN), KO_MAX)
        ko_1st = _row_ko(r)
        cur, tgt = ko_syl(ko_1st), max(1, round(rate * x["T"]))
        for pc in x["pieces"]:
            pc["target"] = max(1, round(rate * pc["T"]))
        shorten = cur > tgt * OVER and cur - tgt >= OVER_SYL and x["T"] >= MIN_T
        x.update({"m": round(m, 2), "speed": "빠름" if m > FAST else "느림" if m < SLOW else "보통",
                  "ko_rate": round(rate, 2), "target": tgt, "ko_1st": ko_1st, "cur": cur,
                  "action": "줄이기" if shorten else ("쉼 맞추기" if x["pieces"] and x["T"] >= MIN_T else "그대로")})
    return {"lang": "zh" if zh else "en", "speaker_avg_sps": round(avg, 2), "lines": lines}


SLOT_TOL = 0.6   # [설정] slot 파일 낱말이 번역 줄 시간 밖으로 이만큼(초)까지 벗어나도 그 줄 것으로 봄 (0.3~0.5초 어긋남 확인)


def _slot_words(slot) -> tuple[list[dict], dict]:
    """slot 파일 낱말 목록(구간 번호·쉼 표시 포함)과 구간별 slot 값. 쉼 자리는 파일의 pauses 목록을 그대로 따릅니다."""
    words, segs = [], {}
    for si, s in enumerate(_read(slot).get("segments") or []):
        sl = s.get("slot") or {}
        ws = [w for w in (s.get("words") or []) if w.get("start_ms") is not None and w.get("end_ms") is not None]
        segs[si] = {"speech": (sl.get("speech_ms") or 0) / 1000, "target": sl.get("syl_target"), "max": sl.get("syl_max")}
        pz, k0 = list(sl.get("pauses") or []), 0
        marked = {}
        for p in pz:                      # pauses 의 (멈추기 직전 낱말, 길이) 를 낱말 틈에 차례로 맞춤
            for k in range(k0, len(ws) - 1):
                if ws[k]["w"] == p.get("after_word"):
                    marked[k] = (p.get("pause_ms") or 0) / 1000; k0 = k + 1
                    break
        for k, w in enumerate(ws):
            words.append({"w": str(w.get("w") or ""), "start": w["start_ms"] / 1000, "end": w["end_ms"] / 1000, "seg": si,
                          "pause_after": k in marked, "pause_sec": marked.get(k, 0.0)})
    return words, segs


def measure_slot(rows: list[dict], slot, key: str, vocals_wav=None) -> dict:
    """measure 와 같은 모양으로, 목표 음절·쉼·할 일을 01_asr_slot.json 의 값(syl_target·syl_max·speech_ms·pauses)으로 정합니다.
    API·오디오 없음. 계산식 숫자는 코드에 두지 않고 파일 값을 읽습니다.

    번역 줄이 slot 구간과 1:1 이면 그 구간의 syl_target·syl_max 가 그대로 들어갑니다. 나뉜 자리가 다르면 낱말을 가장 가까운
    번역 줄에 붙이고, 구간 값을 그 줄이 차지하는 말한 시간 비율만큼 나눠 더합니다. 말한 시간 = 낱말 길이 + 쉼(pauses)이 아닌 틈.
    낱말이 없는 줄은 줄 시간 × 파일 전체 평균 비율(음절/말한 시간)로 정합니다.
    쉼표(/) 자리 = 파일 pauses 중 KEEP 초 이상이고 머뭇거림이 아닌 곳. vocals_wav 를 주면 그중 목소리도 실제로
    멈춘 곳(KEEP 초 이상 조용한 구간이 그 틈 ±0.2초 안에 있음)만 남깁니다 (낱말 시각만으로 찍힌 쉼을 거름).
    줄이기 = 1차 음절이 최대(syl_max)보다 많을 때. slot 값에는 화자 빠르기 조정이 없어서 빠르기는 '보통'으로 둡니다."""
    if not rows:
        return {"lang": "en", "speaker_avg_sps": None, "ruler": "slot", "lines": []}
    allw, segs = _slot_words(slot)
    db = None
    if vocals_wav is not None:
        import librosa

        y, sr = librosa.load(str(vocals_wav), sr=16000, mono=True)
        db = librosa.amplitude_to_db(librosa.feature.rms(y=y, frame_length=400, hop_length=int(HOP * sr))[0] + 1e-10)
    sp = sum(v["speech"] for v in segs.values() if v["target"] is not None) or 1
    avg_t = sum(v["target"] or 0 for v in segs.values()) / sp
    avg_m = sum(v["max"] or 0 for v in segs.values()) / sp
    zh = _is_zh(rows, key)
    def near(x):   # 낱말 가운데 시각에서 가장 가까운 번역 줄 (줄 안이면 거리 0). 전사 시각이 조금 어긋나도 붙게
        mid = (x["start"] + x["end"]) / 2
        d, i = min((max(r["start_sec"] - mid, mid - r["end_sec"], 0), i) for i, r in enumerate(rows))
        return i if d <= SLOT_TOL else None
    def speech(ws):   # 낱말 길이 + 같은 구간 안의 쉼이 아닌 틈
        t = sum(x["end"] - x["start"] for x in ws)
        t += sum(ws[i + 1]["start"] - ws[i]["end"] for i in range(len(ws) - 1)
                 if not ws[i]["pause_after"] and ws[i]["seg"] == ws[i + 1]["seg"])
        return t
    owner = [near(x) for x in allw]
    lines = []
    for ri, r in enumerate(rows):
        w = [x for x, o in zip(allw, owner) if o == ri]
        marks, hes = {}, []               # 살릴 쉼: 파일 pauses 중 KEEP 초 이상, 줄 맨 앞 기능어 뒤 머뭇거림은 빼기
        runs = _silent_runs(db, w[0]["start"], w[-1]["end"], KEEP) if (db is not None and w) else None
        for i in range(len(w) - 1):
            if runs is not None and not any(e > w[i]["end"] - 0.2 and s < w[i + 1]["start"] + 0.2 for s, e in runs):
                continue                  # 목소리가 실제로 멈추지 않은 쉼
            if w[i]["pause_after"] and w[i]["pause_sec"] >= KEEP:
                if _hesitation(w, i, zh):
                    hes.append(" ".join(x["w"] for x in w[:i + 1]) + f" / ({round(w[i]['pause_sec'], 2)}s)")
                else:
                    marks[i] = round(w[i]["pause_sec"], 2)
        span = max(0.0, (w[-1]["end"] - w[0]["start"]) if w else r["end_sec"] - r["start_sec"])
        if w:
            T = speech(w)
            tg = mx = 0.0
            for si in {x["seg"] for x in w}:
                v = segs[si]
                if v["target"] is None or v["speech"] <= 0:
                    continue
                share = speech([x for x in w if x["seg"] == si]) / v["speech"]
                tg += share * v["target"]; mx += share * (v["max"] or 0)
        else:
            T = span
            tg, mx = avg_t * T, avg_m * T
        T = round(max(0.1, T), 2)
        tgt, mx = max(1, round(tg)), max(1, round(mx))
        pieces, st_i = [], 0
        for k in (sorted(marks) + [len(w) - 1]) if marks else []:
            pT = speech(w[st_i:k + 1])
            pieces.append({"text": " ".join(x["w"] for x in w[st_i:k + 1]), "T": round(max(0.05, pT), 2),
                           "target": max(1, round(tgt * max(0.05, pT) / T))})
            st_i = k + 1
        ko_1st = _row_ko(r)
        cur = ko_syl(ko_1st)
        lines.append({"segment_id": r["segment_id"], "text": r[key],
                      "src_marked": " ".join(x["w"] + (" /" if i in marks else "") for i, x in enumerate(w)) if w else r[key],
                      "span": round(span, 2), "pauses": [], "keep_pauses": len(marks), "hesitation": hes,
                      "disfluent": any(x["pause_sec"] > DISFL for x in w), "T": T,
                      "src_syl": (zh_syl if zh else en_syl)(r[key]), "pieces": pieces, "words_found": bool(w),
                      "m": None, "speed": "보통", "ko_rate": round(avg_t, 2), "target": tgt, "syl_max": mx,
                      "ko_1st": ko_1st, "cur": cur,
                      "action": "줄이기" if cur > mx and T >= MIN_T else ("쉼 맞추기" if pieces and T >= MIN_T else "그대로")})
    return {"lang": "zh" if zh else "en", "speaker_avg_sps": None, "ruler": "slot", "lines": lines}


def measure_mix(rows: list[dict], words, vocals_wav, slot, key: str) -> dict:
    """길이(말한 시간·목표·최대·줄이기)는 slot 파일 값(measure_slot), 쉼표 자리(/·머뭇거림 빼기)는 소리 분석(measure).
    조각 목표 = 줄 목표를 쉼 조각들의 말한 시간 비율로 나눔 (조각 목표 합 ≈ 줄 목표)."""
    yl, tg = measure(rows, words, vocals_wav, key), measure_slot(rows, slot, key)
    for y, t in zip(yl["lines"], tg["lines"]):
        pcs = [dict(pc) for pc in y["pieces"]]
        tot = sum(pc["T"] for pc in pcs) or 1
        for pc in pcs:
            pc["target"] = max(1, round(t["target"] * pc["T"] / tot))
        t.update({"src_marked": y["src_marked"], "pieces": pcs, "keep_pauses": y["keep_pauses"],
                  "hesitation": y["hesitation"], "pauses": y["pauses"],
                  "words_found": y["words_found"], "disfluent": y["disfluent"],
                  "action": "줄이기" if t["cur"] > t["syl_max"] and t["T"] >= MIN_T
                  else ("쉼 맞추기" if pcs and t["T"] >= MIN_T else "그대로")})
    tg["ruler"] = "slot_length+audio_pauses"
    return tg


# ── ② 고쳐 쓰기 프롬프트 ─────────────────────────────────────────────────────
def build_prompt(lines: list[dict], context: str) -> str:
    todo = [x for x in lines if x["action"] != "그대로"]
    script = "\n".join(f"[{_norm_sid(x['segment_id'])}] | {_one_line(x['text'])} | {_one_line(x['ko_1st'])}" for x in lines)
    src = lambda x: " / ".join(f"{_one_line(pc['text'])} [≈{pc['target']}]" for pc in x["pieces"]) if x["pieces"] else _one_line(x["src_marked"])  # noqa: E731
    lst = "\n".join(
        f"[{_norm_sid(x['segment_id'])}] | {SPEED_EN[x['speed']]} | {src(x)} | {_one_line(x['ko_1st'])} ({x['cur']}) | {x['target']}"
        for x in todo
    )
    p = "\n".join(l for l in PROMPT.read_text(encoding="utf-8").splitlines() if not l.startswith("//"))
    return _fill_template(p, context=context, script=script, lines=lst)


def last_json_array(text: str, required_keys: tuple[str, ...] | list[str] | None = None):
    return _last_json_array(text, required_keys=required_keys)


def context_from_log(log: dict) -> str:
    """translator.run 기록에서 번역단의 맥락 분석(응답의 1번 섹션)을 꺼냅니다 (translator.translate 와 같은 방법)."""
    if "context" in log:
        return log["context"]
    for c in log.get("calls", []):
        if c.get("step") == "translate":
            m = (re.search(r"^[#*\s]*2[.)]\s*\*{0,2}\s*(?:Local\s+context|Step\s*2|국지|문맥)", c["text"], re.M | re.I)
                 or re.search(r"^[#*\s]*2[.)]\s", c["text"], re.M))
            return (c["text"][:m.start()] if m else c["text"][:4000]).strip()
    return ""


# ── ③ 고르기 ─────────────────────────────────────────────────────────────────
def clean(t: str) -> str:
    return re.sub(r"\s*/\s*", " ", t).strip()


_END = re.compile(r"[\s.!?。！？…~\"'”’)\]]*$")


def src_breaks(src_marked: str) -> int:
    """원문이 문장 안에서 끊기는 횟수: 쉼 표시(/)와 문장 안 쉼표류(, ; : — 、 ，；). 같은 자리의 "me, /" 는 한 번."""
    s = _END.sub("", str(src_marked or ""))
    return len(re.findall(r"[,;:，、；—]\s*/|[,;:，、；—]|/", s))


def ko_commas(t: str) -> int:
    """한국어 문장 안 쉼표 수 (맨 끝 쉼표는 문장 안 끊김이 아니라서 뺌)."""
    return len(re.findall(r"[,，]", re.sub(r"[,，\s]+$", "", _END.sub("", str(t or "")))))


def _has_bieup_batchim(ch: str) -> bool:
    return "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 == 17


def level(t: str) -> str:
    """마지막 문장 끝의 말투: 합쇼 / 해요 / 반말."""
    s = re.sub(r"[^가-힣]+$", "", clean(t))
    if re.search(r"(니다|습니까|십시오|습죠|읍시다)$", s):
        return "합쇼"
    if len(s) >= 3 and s.endswith(("니까", "시다")) and _has_bieup_batchim(s[-3]):
        return "합쇼"
    if re.search(r"(요|죠)$", s):
        return "해요"
    return "반말"


def _score(x: dict, text: str, syl_: int) -> float:
    """작을수록 좋음. 줄이기 줄은 목표와의 차이, 쉼 맞추기 줄은 목표를 넘친 만큼 + 쉼 조각 길이 차이(±2음절은 봐줌)."""
    tot = abs(syl_ - x["target"]) if x["action"] == "줄이기" else max(0, syl_ - x["target"])
    pcs = x["pieces"]
    if not pcs:
        return tot
    parts = [ko_syl(s) for s in text.split("/")]
    if len(parts) != len(pcs) or min(parts) <= 1:      # 쉼 표시 없음·개수 다름·한 글자 조각("나 /")
        return tot + 3 * len(pcs)
    return tot + 0.5 * sum(max(0, abs(q - pc["target"]) - 2) for q, pc in zip(parts, pcs))


_COUNTERS_ALL = r"(?:시간|퍼센트|달러|킬로|미터|마일|호|년|살|세|명|시|분|초|개|번|층|월|일|원|도|위|등|대|권|장|편|회|주|배|병|잔|마리)"
_COUNTERS_SINO_TIGHT = r"(?:시간|퍼센트|달러|킬로|미터|마일|호|년|살|초|층|위|등|배|권|개|번|시)"
_COUNTERS_IL = r"(?:퍼센트|달러|킬로|미터|마일|호|년|초|분|층|위|등|월|회|원|배)"
_COUNTERS_I_SPACED = r"(?:퍼센트|달러|킬로|미터|마일|년|초|위|등|월|회)"
_COUNTERS_I_TIGHT = r"(?:퍼센트|달러|킬로|미터|마일|호|년|초|층|위|등|배)"
_COUNTERS_NATIVE_SPACED = r"(?:시간|퍼센트|달러|킬로|미터|마일|살|명|시|개|번|대|권|장|편|주|배|병|잔|마리)"
_COUNTERS_NATIVE_TIGHT = r"(?:시간|퍼센트|달러|킬로|미터|마일|살|명|시|개|번|권|배|병|잔|마리)"
_COUNTERS_HAN_SPACED = r"(?:시간|퍼센트|달러|킬로|미터|마일|살|명|시|개|대|권|장|주|배|병|잔|마리)"
_COUNTERS_HAN_TIGHT = r"(?:시간|퍼센트|달러|킬로|미터|마일|살|명|시|개|권|배|병|잔|마리)"
_PARTICLE_END = (
    r"(?=$|[^가-힣]|(?:은|는|이|가|을|를|의|에|에서|으로|로|과|와|도|만|부터|까지|마다|쯤|정도|"
    r"이야|야|입니다|이에요|예요|이고|이나|나|씩|째|짜리(?:야|가|는|를|로|도|만|예요|이에요|입니다)?)(?![가-힣]))"
)
_NUM = re.compile(
    r"(?<![가-힣])(?!만일(?![가-힣])|천만에(?![가-힣])|네\s?편" + _PARTICLE_END
    + r"|한\s?시(?:가|라도)(?![가-힣])|두\s+번\s+다시(?![가-힣]))(?:"
    r"[영일이삼사오육칠팔구십백천만억조]+점[영일이삼사오육칠팔구]+\s?" + _COUNTERS_ALL
    + r"|(?=[영일이삼사오육칠팔구십백천만억조]*[십백천만억조])[영일이삼사오육칠팔구십백천만억조]{2,}\s?" + _COUNTERS_ALL
    + r"|[일이삼사오육칠팔구십백천]+[만억조]\s?" + _COUNTERS_ALL
    + r"|(?:[일이삼사오육칠팔구]*[십백천][일이삼사오육칠팔구]*|[삼사육칠팔구])만"
    + r"|[일이삼사오육칠팔구십백천]+억"
    + r"|(?:[일이삼사오육칠팔구]*[십백천][일이삼사오육칠팔구]*|[이삼사오육칠팔구])조"
    + r"|[삼사오육칠팔구십백천만억조]\s+" + _COUNTERS_ALL
    + r"|[삼사오육칠팔구십백천만억조]" + _COUNTERS_SINO_TIGHT
    + r"|일\s?" + _COUNTERS_IL
    + r"|이\s+" + _COUNTERS_I_SPACED
    + r"|이" + _COUNTERS_I_TIGHT
    + r"|(?:스물|스무|서른|마흔|쉰|예순|일흔|여든|아흔)(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉)?\s?" + _COUNTERS_ALL
    + r"|(?:열(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉)?|다섯|여섯|일곱|여덟|아홉)\s?" + _COUNTERS_ALL
    + r"|(?:두|세|네)\s+" + _COUNTERS_NATIVE_SPACED
    + r"|(?:두|세|네)" + _COUNTERS_NATIVE_TIGHT
    + r"|한\s+" + _COUNTERS_HAN_SPACED
    + r"|한" + _COUNTERS_HAN_TIGHT
    + r")" + _PARTICLE_END
)

_SPEECH_LEVEL_WORDS = frozenset({"반말", "존댓말", "높임말", "경어"})
_LEXICAL_HEAD_RE = re.compile(r"(?:1-3[.)]|Lexical\s+cohesion|Names?\s+and\s+terms?)", re.I)
_FORMALITY_HEAD_RE = re.compile(r"(?:1-4[.)]|Formality|Speech[-\s]levels?)", re.I)


def key_terms(context: str) -> list[str]:
    """1차 번역가가 맥락 분석 1-3(이름·용어 목록)에 적어 둔 한국어 고유명사/핵심어 표기를 꺼냅니다."""
    all_lines = context.splitlines()
    start_idx = next((i for i, ln in enumerate(all_lines) if _LEXICAL_HEAD_RE.search(ln)), None)
    if start_idx is not None:
        end_idx = next(
            (i for i in range(start_idx + 1, len(all_lines)) if _FORMALITY_HEAD_RE.search(all_lines[i])),
            len(all_lines),
        )
        scan = all_lines[start_idx:end_idx]
    else:
        scan = all_lines

    terms: list[str] = []
    for line in scan:
        if re.search(r"\bcommon\s+word\b|일반어", line, re.I):
            continue
        m = re.search(r"(?:→|Korean:)\s*([^\n]+)", line)
        if not m:
            continue
        raw = re.split(r"(?:\(|\[|;|—|–|,|\s-\s|:)", m.group(1), maxsplit=1)[0]
        for t in raw.split("/"):
            t = re.sub(r"\s+", " ", re.sub(r"[^가-힣\s]", "", t)).strip()
            if len(t.replace(" ", "")) >= 2 and not t.endswith("체") and t not in _SPEECH_LEVEL_WORDS:
                terms.append(t)
    return list(dict.fromkeys(terms))


def must_keep(ko_1st: str, terms: list[str]) -> list[str]:
    """1차 줄에 있는 핵심어 (이름·용어 목록의 표기 + 숫자 표현). 후보에서 하나라도 빠지면 탈락시킵니다.
    [실험] 아폴로 4편에서 보정 후보가 "아폴로 십일 호" 를 통째로 지웠는데 뜻 점수(COMET-QE)는 이를 못 거름."""
    flat = re.sub(r"\s", "", ko_1st)
    found = [t for t in terms if re.sub(r"\s", "", t) in flat]
    found += [m.group(0) for m in _NUM.finditer(ko_1st)]
    return list(dict.fromkeys(found))


def choose(x: dict, cands: dict[str, str], qe: dict[str, float], must: Sequence[str] = ()) -> tuple[str, str, dict]:
    """(최종 글, 쉼 표시 글, 기록). 조건: 뜻 점수 ≥ 1차-QE_DROP, 1차보다 길지 않음(쉼 맞추기는 +1), 말투 같음,
    1차의 핵심어(이름·용어·숫자, must)를 모두 지킴.
    쉼표는 원문이 끊기는 횟수(1차 쉼표가 더 많으면 그 수)보다 많아지지 않게 합니다: 넘치면 쉼 표시만 버림."""
    rec = {"qe_1st": qe["1차"], "cands": {}, "must_keep": list(must)}
    nslash, lv = x["src_marked"].count(" /"), level(x["ko_1st"])
    allow = max(src_breaks(x["src_marked"]), ko_commas(x["ko_1st"]))
    for k, t in cands.items():
        if t.count("/") != nslash:          # 쉼 표시 수가 원문과 다르면 표시만 버리고 문장은 씀
            t = clean(t)
        elif ko_commas(for_tts(t)) > allow:  # 이미 있던 쉼표 + 새 쉼표로 원문보다 더 자주 끊기면 표시만 버림
            t = clean(t)
        flat = re.sub(r"\s", "", clean(t))
        lost = [m for m in must if re.sub(r"\s", "", m) not in flat]
        c = {"text": t, "syl": ko_syl(clean(t)), "qe": qe[k], "level_ok": level(t) == lv, "lost": lost}
        c["score"] = round(_score(x, t, c["syl"]), 2)
        if x["pieces"] and t.count("/") == len(x["pieces"]) - 1 and min(ko_syl(s) for s in t.split("/")) <= 1:
            c["text"] = clean(t)            # 이상한 끊김("나 / 는")은 표시만 지움
        rec["cands"][k] = c
    limit = x["cur"] + (1 if x["action"] == "쉼 맞추기" else 0)
    ok = [(k, c) for k, c in rec["cands"].items() if c["qe"] >= qe["1차"] - QE_DROP and c["syl"] <= limit and c["level_ok"]
          and not c["lost"]]
    if not ok:
        rec["chosen"] = "1차 그대로 (후보 탈락: 뜻 점수·길이·말투·핵심어)"
        return x["ko_1st"], "", rec
    k, c = min(ok, key=lambda kc: kc[1]["score"])
    if c["score"] >= _score(x, x["ko_1st"], x["cur"]):
        rec["chosen"] = "1차 그대로 (후보가 더 낫지 않음)"
        return x["ko_1st"], "", rec
    rec["chosen"] = k
    return for_tts(c["text"]), c["text"], rec


# ── ④ TTS 용 글 ──────────────────────────────────────────────────────────────
_AUX_HEAD = re.compile(
    r"^(?:나면|나서|나니|"
    r"있(?:어|고|는|었|지|을|네|죠|나|습|다)|"
    r"싶(?:어|고|은|었|지|네|죠|다)|"
    r"주(?:세|세요|실|시|고|니|면|셨|었|지|ㄹ|마)|줘|줄게|줄래|"
    r"보(?:세|세요|실|시|고|니|면|았|지)|봐|볼게|볼래|"
    r"버리|버려|버렸|"
    r"놓(?:아|고|으|았|지)|놔|"
    r"두(?:어|고|으|았|지)|둬)"
)


def for_tts(t: str) -> str:
    """쉼 표시(/) 자리를 쉼표로. 이미 문장부호가 있으면 / 만 지움.
    팀 dubsel 은 쉼표·연결어미로 끝나는 어절에서 덩어리를 우선 자르고, 덩어리 사이를 원문 쉼 시각에 둡니다.
    [실험] 한국어로 끊으면 어색한 자리는 쉼표 없이 띄어쓰기만:
      관형격 '-의' 뒤, 목적격 '-을/-를' 뒤("말을, 건네며" ✗), 보조용언 앞("하고 / 나면" ✗)."""
    t = re.sub(r"^\s*/\s*|\s*/\s*$", "", str(t or "").strip())
    t = re.sub(r"([,.!?…~])\s*/\s*", r"\1 ", t)
    parts = [p for p in re.split(r"\s*/\s*", t) if p]
    if not parts:
        return ""
    out = parts[0]
    for nxt in parts[1:]:
        left = re.sub(r"[^가-힣]+$", "", out)
        no_comma = left.endswith(("의", "을", "를")) or bool(_AUX_HEAD.match(nxt))
        out = out + (" " if no_comma else ", ") + nxt
    return out.strip()


# ── 전체 ─────────────────────────────────────────────────────────────────────
_QE_CACHE: dict[str, Any] = {}


def _qe_scores(items: list[tuple[str, str]]) -> list[float]:
    if not items:
        return []
    qe = _QE_CACHE.get(QE_MODEL)
    if qe is None:
        try:
            from comet import download_model, load_from_checkpoint
        except ImportError as e:
            raise RhythmError("뜻 검사용 unbabel-comet 이 없어요: pip install unbabel-comet (처음 한 번 모델을 받음)") from e
        qe = load_from_checkpoint(download_model(QE_MODEL))
        _QE_CACHE[QE_MODEL] = qe
    return [float(v) for v in qe.predict([{"src": s, "mt": clean(t)} for s, t in items], batch_size=16, gpus=0).scores]


def run_rhythm(llm, rows: list[dict], words, vocals_wav, context: str = "", say: Say = print,
               mock: bool = False, response: str | None = None, slot=None,
               slot_pauses: str = "slot") -> tuple[list[dict], dict]:
    """1차 번역 줄 목록(translator.run 의 결과) → 보정 줄 목록, 기록.

    llm: translator.Claude 처럼 llm(prompt, max_tokens=...) → {"text", "stop_reason"} 인 것.
    words: 낱말 시각 (work/s2_asr/whisperx.json 경로나 그 내용). vocals_wav: 분리된 목소리.
    돌려주는 줄: translation_ko 는 TTS 에 넘길 최종 글(쉼표 포함), translation_ko_1st 는 1차, translation_ko_pauses 는
    쉼 표시(/) 글(바뀐 줄만), rhythm 은 이 줄의 빠르기·목표·선택 결과.
    mock=True 면 API·뜻 검사 없이 흐름만 확인합니다(결과를 쓰지 말 것).
    response 를 주면 Claude 를 부르지 않고 그 답(예전 기록의 response)으로 다시 고릅니다 (고르기 규칙만 바꿨을 때, 비용 0).
    slot 에 01_asr_slot.json (경로나 내용)을 주면 목표 음절·줄이기 판단을 그 파일 값(syl_target·syl_max)으로 합니다. 없으면 measure 그대로.
    slot_pauses: "slot"(기본)이면 쉼표 자리도 파일의 pauses(KEEP 초 이상, 머뭇거림 제외), "audio" 면 소리 분석(measure_mix)."""
    from pipeline.translate.translator import find_source_key   # 원문 칸 이름 찾기는 1차와 같게

    params = {k: globals()[k] for k in ("KO_ART", "KO_MIN", "KO_MAX", "FOLLOW", "PAUSE", "KEEP",
                                        "DISFL", "SIL_DB", "MIN_T", "FAST", "SLOW", "QE_DROP")}
    if not rows:
        return [], {"params": params, "measure": {"lang": "en", "speaker_avg_sps": 0.0, "lines": []}, "mock": mock, "changed": 0}
    key = find_source_key(rows)
    if slot is None:
        tg = measure(rows, words, vocals_wav, key)
    elif slot_pauses == "audio":
        tg = measure_mix(rows, words, vocals_wav, slot, key)
    else:
        tg = measure_slot(rows, slot, key, vocals_wav)
    lines = tg["lines"]
    todo = [x for x in lines if x["action"] != "그대로"]
    miss = sum(not x["words_found"] for x in lines)
    avg_desc = f"원화자 평균 {tg['speaker_avg_sps']}음절/초" if tg.get("speaker_avg_sps") is not None else "slot 기준"
    say(f"[1차 보정] 원문 {tg['lang']}, {avg_desc} | 줄 {len(lines)}개 중 "
        f"줄이기 {sum(x['action'] == '줄이기' for x in lines)}, 쉼 맞추기 {sum(x['action'] == '쉼 맞추기' for x in lines)}"
        + (f" | 낱말 시각 없는 줄 {miss}개" if miss else ""))
    log: dict[str, Any] = {"params": params, "measure": tg, "mock": mock}
    by_id = {_norm_sid(x["segment_id"]): x for x in lines}
    final = {sid: (x["ko_1st"], "", {"chosen": "대상 아님"}) for sid, x in by_id.items()}
    if todo:
        prompt = build_prompt(lines, context)
        terms = key_terms(context)
        if response is not None:
            text = response
            cands = last_json_array(text, required_keys=("segment_id",))
            if cands is None:
                raise RhythmError("재사용한 보정 응답(response)에서 JSON 배열을 못 찾았어요")
        elif mock:
            cands = [{"segment_id": x["segment_id"], "short": x["ko_1st"][:-4], "fit": x["ko_1st"][:-2]} for x in todo]
            text = json.dumps(cands, ensure_ascii=False)
        else:
            r = llm(prompt, max_tokens=8000)
            text = r["text"]
            if r.get("stop_reason") == "max_tokens":
                raise RhythmError("보정 응답이 너무 길어서 잘렸어요")
            cands = last_json_array(text, required_keys=("segment_id",))
            if cands is None:
                raise RhythmError("보정 응답에서 JSON 배열을 못 찾았어요")
        log.update(prompt=prompt, response=text)
        got = {_norm_sid(c.get("segment_id")): c for c in cands if isinstance(c, dict) and _norm_sid(c.get("segment_id"))}
        items, keys = [], []
        for x in todo:
            sid = _norm_sid(x["segment_id"])
            ko_1st = str(x.get("ko_1st") or "").strip()
            if not ko_1st:
                continue
            c = got.get(sid, {})
            for k, raw_t in (("1차", ko_1st), ("short", c.get("short")), ("fit", c.get("fit"))):
                if isinstance(raw_t, str) and raw_t.strip():
                    t_clean = raw_t.strip()
                    items.append((x["text"], t_clean))
                    keys.append((sid, k, t_clean))
        has_candidate = any(k != "1차" for _, k, _ in keys)
        if has_candidate:
            scores = [0.0] * len(items) if mock else _qe_scores(items)
            per: dict[str, dict] = {}
            for (sid, k, t), v in zip(keys, scores):
                per.setdefault(sid, {"cands": {}, "qe": {}})
                per[sid]["qe"][k] = round(v, 4)
                if k != "1차":
                    per[sid]["cands"][k] = t
            for sid, p in per.items():
                if "1차" not in p["qe"]:
                    continue
                final[sid] = choose(by_id[sid], p["cands"], p["qe"], must_keep(by_id[sid]["ko_1st"], terms))
    out = []
    for r in rows:
        sid = _norm_sid(r["segment_id"])
        x = by_id[sid]
        ko_1st = _row_ko(r)
        text, marked, rec = final[sid]
        row_out = {**r, "translation_ko": text, "translation_ko_1st": ko_1st, "translation_ko_pauses": marked,
                   "rhythm": {"speed": x["speed"], "spoken_sec": x["T"], "target": x["target"], "cur": x["cur"],
                              "action": x["action"], "src_marked": x["src_marked"], **rec}}
        if "translated_ko" in r:
            row_out["translated_ko"] = text
        out.append(row_out)
    log["changed"] = sum(o["translation_ko"] != o["translation_ko_1st"] for o in out)
    say(f"[1차 보정] 바뀐 줄 {log['changed']}개")
    return out, log


def main() -> int:
    configure_windows_console()
    ap = argparse.ArgumentParser(description="1차 번역 보정 (리듬 맞추기)")
    ap.add_argument("--rows", type=Path, required=True, help="1차 번역 결과 줄 목록 json (translation_ko 또는 translated_ko)")
    ap.add_argument("--words", type=Path, required=True, help="낱말 시각 (work/s2_asr/whisperx.json)")
    ap.add_argument("--vocals", type=Path, required=True, help="분리된 목소리 wav")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log", type=Path, help="1차 번역 기록 json (맥락 분석을 꺼냄)")
    ap.add_argument("--slot", type=Path, default=None, help="음절 칸 정보 json (01_asr_slot.json)")
    ap.add_argument("--slot-pauses", choices=("audio", "slot"), default="slot", help="slot 사용 시 쉼 자리 기준")
    ap.add_argument("--response-log", type=Path, default=None, help="이전 보정 기록 json(response 재사용, API 호출 없음)")
    ap.add_argument("--mock", action="store_true", help="API·뜻 검사 없이 흐름만 확인")
    a = ap.parse_args()
    raw_doc = _read(a.rows)
    wrapped = isinstance(raw_doc, dict) and isinstance(raw_doc.get("segments"), list)
    raw_rows = raw_doc["segments"] if wrapped else raw_doc
    rows = [{**r, "translation_ko": _row_ko(r)} for r in raw_rows]
    context = context_from_log(_read(a.log)) if a.log else ""
    reuse_resp = None
    if a.response_log:
        resp_doc = _read(a.response_log)
        reuse_resp = resp_doc.get("response") if isinstance(resp_doc, dict) else str(resp_doc)
    llm = None
    if not a.mock and reuse_resp is None:
        from pipeline.translate.translator import Claude
        llm = Claude()
    out, log = run_rhythm(
        llm, rows, a.words, a.vocals, context=context, mock=a.mock,
        response=reuse_resp, slot=a.slot, slot_pauses=a.slot_pauses,
    )
    if llm is not None:
        log["cost_usd"] = round(llm.cost(), 5)
        print(f"[1차 보정] 비용 약 ${llm.cost():.4f}")
    out_payload = {**raw_doc, "segments": out} if wrapped else out
    _write_json_atomic(a.out, out_payload)
    _write_json_atomic(a.out.with_name(a.out.stem + "_log.json"), log)
    for o in out:
        print(f"[{o['segment_id']}] {o['rhythm']['action']} → {o['rhythm']['chosen']} | {o['translation_ko']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
