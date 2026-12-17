"""dubsel 연결: main 의 전사·번역 결과 ↔ dubsel 계약 파일(pipeline/dubsel/CONTRACT.md).

번역(manifest_translate.json)과 목소리(tts.py) 사이에서 dubsel 이 줄을 원본 쉼 자리에 맞춰 덩어리로 나누고,
덩어리마다 시작 시점·목표 길이를 정합니다. dubsel 코드(pipeline/dubsel/)는 고치지 않고 파일로만 주고받습니다.


<실행 방법 정리>
    python -X utf8 -m pipeline.dubsel_bridge prepare --work <work>                 # → work/s3b_dubsel/ 에 01·refs·04
    python -X utf8 -m pipeline.dubsel_bridge run --work <work> [--mock] [--python <dubsel 파이썬>]
    python -X utf8 -m pipeline.dubsel_bridge apply --work <work> [--allow-mock]      # 05 덩어리 → manifest_translate.json


<명령이 하는 일 정리>
- prepare: 줄 번호 n → seg_id s000n, 초 → ms, 낱말 시각은 s2_asr/whisperx.json. 번역문의 숫자는 한글로 풀어 쓰고,
  그래도 04 에 못 쓰는 글자(영문 등)가 남은 줄은 04_translation_failed.json 으로 뺍니다(그 줄은 원래 번역 그대로 합성).
- apply: 05 의 덩어리 하나 = TTS 한 줄(start_ms → start_sec, start_ms + target_ms → end_sec, target_ms → 허용 길이).
  dubsel 이 건너뛴 줄·번역 실패로 뺀 줄은 원래 줄 그대로. 원래 대본은 manifest_translate_seg.json 에 남깁니다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipeline.config import KOREAN_SPS
from pipeline.utils import configure_windows_console

REPO = Path(__file__).resolve().parents[1]
DUBSEL_SERVICE = REPO / "pipeline" / "dubsel" / "dubsel_service"
RUN_DUBSEL = DUBSEL_SERVICE / "integration" / "run_dubsel.py"

CLIP_DIR = "s3b_dubsel"
SEG_BACKUP = "manifest_translate_seg.json"  # dubsel 을 넣기 전 원래(줄 단위) 대본
META_FILE = "bridge_meta.json"
SPEAKER = "SPEAKER_00"  # main 의 전사는 화자를 나누지 않습니다
_PRESERVE_KEYS = ("volume", "align_to_slot", "cetc", "asr_suspect")

# 04 의 text_ko 허용 글자(pipeline/dubsel/dubsel_service/integration/contracts/check.py 의 K04-e·f 와 같은 규칙)
KO_RE = re.compile(r'^[가-힣\s.,?!…~·"\'()\-]+$')
HANGUL_RE = re.compile(r"[가-힣]")


def log(msg: str) -> None:
    print(f"[dubsel] {msg}", flush=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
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


def seg_id(n: int) -> str:
    return f"s{int(n):04d}"


def ms(sec: Any) -> int:
    return max(0, int(round(float(sec) * 1000)))


# ---------------------------------------------------------------- 숫자 → 한글

_DIGITS = "영일이삼사오육칠팔구"
_SMALL = [(1000, "천"), (100, "백"), (10, "십")]
_BIG = [(10 ** 12, "조"), (10 ** 8, "억"), (10 ** 4, "만")]


def _under_10000(n: int) -> str:
    out = ""
    for unit, name in _SMALL:
        d, n = divmod(n, unit)
        if d:
            out += ("" if d == 1 else _DIGITS[d]) + name
    return out + (_DIGITS[n] if n else "")


def int_to_ko(n: int) -> str:
    """한자어 수 읽기: 11 → 십일, 1969 → 천구백육십구, 10000 → 만, -5 → 마이너스 오."""
    if n < 0:
        return "마이너스 " + int_to_ko(-n)
    if n == 0:
        return "영"
    if n >= 10 ** 16:
        return _read_digits(str(n))
    out = ""
    for unit, name in _BIG:
        d, n = divmod(n, unit)
        if d:
            out += ("" if d == 1 and name == "만" else _under_10000(d)) + name
    return out + _under_10000(n)


_NUM_RE = re.compile(r"(?:(?<![\d가-힣A-Za-z])-)?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)*(?:\s*%)?")
_ACRONYM_UPPER_ONLY = {
    "RAM": "램", "LED": "엘이디", "PC": "피씨", "OS": "오에스",
    "VR": "브이알", "AR": "에이알", "XR": "엑스알", "UI": "유아이", "UX": "유엑스",
    "UN": "유엔", "EU": "이유", "UK": "영국", "IT": "아이티", "HD": "에이치디",
}
_ACRONYM_CI = {
    "AI": "에이아이", "LLM": "엘엘엠", "GPU": "지피유", "CPU": "씨피유", "VRAM": "브이램",
    "API": "에이피아이", "SDK": "에스디케이", "URL": "유알엘", "USB": "유에스비",
    "HDMI": "에이치디엠아이", "OLED": "올레드", "CEO": "씨이오", "CTO": "씨티오", "CFO": "씨에프오",
    "NASA": "나사", "USA": "미국", "SNS": "에스엔에스", "TTS": "티티에스",
    "ASR": "에이에스알", "FPS": "에프피에스", "UHD": "유에이치디",
}
_ACRONYM_UPPER_RE = re.compile(
    r"(?<![A-Za-z])(" + "|".join(sorted(_ACRONYM_UPPER_ONLY, key=len, reverse=True)) + r")(?![A-Za-z])",
)
_ACRONYM_CI_RE = re.compile(
    r"(?<![A-Za-z])(" + "|".join(sorted(_ACRONYM_CI, key=len, reverse=True)) + r")(?![A-Za-z])",
    re.IGNORECASE,
)


def _read_digits(s: str) -> str:
    return "".join(_DIGITS[int(c)] for c in s)


def numbers_to_ko(text: str) -> str:
    def rep(m: re.Match) -> str:
        tok = m.group(0)
        has_pct = tok.endswith("%")
        if has_pct:
            tok = tok[:-1].rstrip()
        neg = tok.startswith("-")
        if neg:
            tok = tok[1:]
        parts = tok.split(".")
        whole = parts[0].replace(",", "")
        if len(whole) > 1 and whole.startswith("0"):
            out = _read_digits(whole)
        elif len(whole) <= 16:
            out = int_to_ko(int(whole))
        else:
            out = _read_digits(whole)
        if neg:
            out = "마이너스 " + out
        for frac in parts[1:]:
            out += "점" + _read_digits(frac)
        if has_pct:
            out += " 퍼센트"
        return out

    out = _NUM_RE.sub(rep, text)
    return re.sub(r"\s*%", " 퍼센트", out)


_PUNCT = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "—": "-", "–": "-", ":": " ", ";": ",", "/": " "})


def clean_ko(text: str) -> tuple[str, str | None]:
    """번역문을 04 규칙에 맞춥니다. (고친 글, 못 맞춘 까닭 또는 None)."""
    raw = _ACRONYM_UPPER_RE.sub(lambda m: _ACRONYM_UPPER_ONLY[m.group(1)], str(text or ""))
    raw = _ACRONYM_CI_RE.sub(lambda m: _ACRONYM_CI[m.group(1).upper()], raw)
    t = numbers_to_ko(raw).translate(_PUNCT)
    t = " ".join(t.split())  # 줄바꿈·탭 제거
    if not HANGUL_RE.search(t):
        return t, "한글 음절 없음"
    if not KO_RE.match(t):
        bad = sorted({c for c in t if not KO_RE.match(c)})
        return t, "04 에 못 쓰는 글자: " + "".join(bad)[:20]
    return t, None


# ---------------------------------------------------------------- prepare: main → 01·refs·04

def _words(detail: dict, seg_start_ms: int, seg_end_ms: int) -> list[dict]:
    """WhisperX 정렬 낱말 → 01 의 words. 시각을 세그먼트 범위로 클램핑하고,
    미정렬 낱말 연속 구간은 양쪽 앵커 사이를 글자 수 비례로 보간해 단조 비감소(I2)·정수 시각(I1)을 보장합니다."""
    seg_end_ms = max(seg_start_ms, seg_end_ms)
    parsed: list[tuple[str, int | None, int | None]] = []
    for w in detail.get("words") or []:
        text = str(w.get("word") or "").strip()
        if not text:
            continue
        s, e = w.get("start"), w.get("end")
        if (
            not isinstance(s, bool)
            and not isinstance(e, bool)
            and isinstance(s, (int, float))
            and isinstance(e, (int, float))
            and math.isfinite(s)
            and math.isfinite(e)
            and e >= s
        ):
            parsed.append((text, max(seg_start_ms, min(seg_end_ms, ms(s))), max(seg_start_ms, min(seg_end_ms, ms(e)))))
        else:
            parsed.append((text, None, None))

    # 1차: 정렬된 앵커들의 시작 시각을 단조 비감소로 정리
    prev_anchor = seg_start_ms
    aligned: list[tuple[str, int | None, int | None]] = []
    for text, s_ms, e_ms in parsed:
        if s_ms is not None and e_ms is not None:
            s_ms = max(prev_anchor, min(seg_end_ms, s_ms))
            e_ms = max(s_ms, min(seg_end_ms, e_ms))
            prev_anchor = s_ms
            aligned.append((text, s_ms, e_ms))
        else:
            aligned.append((text, None, None))

    # 2차: 미정렬 연속 구간을 양쪽 앵커 사이에서 글자 수 비례 보간
    out: list[dict] = []
    n = len(aligned)
    i = 0
    prev_start = seg_start_ms
    while i < n:
        text, s_ms, e_ms = aligned[i]
        if s_ms is not None and e_ms is not None:
            s_ms = max(prev_start, min(seg_end_ms, s_ms))
            e_ms = max(s_ms, min(seg_end_ms, e_ms))
            prev_start = s_ms
            out.append({"w": text, "start_ms": s_ms, "end_ms": e_ms})
            i += 1
            continue
        j = i
        while j + 1 < n and aligned[j + 1][1] is None:
            j += 1
        left = out[-1]["end_ms"] if out else seg_start_ms
        left = max(prev_start, min(seg_end_ms, left))
        right = aligned[j + 1][1] if (j + 1 < n and aligned[j + 1][1] is not None) else seg_end_ms
        right = max(left, min(seg_end_ms, right))
        span = right - left
        weights = [max(1, len(aligned[k][0])) for k in range(i, j + 1)]
        total_w = sum(weights)
        cum = 0
        for idx_in_run, k in enumerate(range(i, j + 1)):
            w_text = aligned[k][0]
            w_s = left + int(round(span * cum / total_w))
            cum += weights[idx_in_run]
            w_e = right if k == j else (left + int(round(span * cum / total_w)))
            w_s = max(prev_start, min(right, w_s))
            w_e = max(w_s, min(right, w_e))
            prev_start = w_s
            out.append({"w": w_text, "start_ms": w_s, "end_ms": w_e})
        i = j + 1
    return out


def _source_manifest(work: Path) -> list[dict]:
    """줄 단위 번역 대본. manifest_translate.json 이 이미 dubsel apply 된 덩어리 대본일 때만 백업에서 읽습니다.
    stage_translate 로 새로 번역한 뒤라면 오래된 백업 대신 새 manifest_translate.json 을 씁니다."""
    cur_p = work / "manifest_translate.json"
    cur = read_json(cur_p)["segments"]
    if any("dubsel" in r for r in cur):
        backup = work / SEG_BACKUP
        if not backup.is_file():
            raise FileNotFoundError(
                f"manifest_translate.json 은 이미 dubsel 적용본이지만 원본 백업({SEG_BACKUP})이 없습니다."
            )
        return read_json(backup)["segments"]
    return cur


def _vocals(work: Path) -> Path:
    res = work / "s1_preprocess" / "roformer" / "result.json"
    if res.is_file():
        v = Path(read_json(res).get("vocals") or "")
        if v.is_file():
            return v.resolve()
    raise FileNotFoundError(f"분리한 목소리를 못 찾음: {res} (--vocals 로 알려 주세요)")


def _rows_sha256(rows: list[dict]) -> str:
    raw = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _wav_meta(path: Path) -> tuple[int, int, int | None]:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        sr = int(info.samplerate)
        ch = int(info.channels)
        dur_ms = int(round(info.frames * 1000 / sr)) if sr > 0 else None
        return sr, ch, dur_ms
    except Exception:  # noqa: BLE001
        pass
    try:
        import wave

        with wave.open(str(path), "rb") as wf:
            sr = int(wf.getframerate())
            ch = int(wf.getnchannels())
            dur_ms = int(round(wf.getnframes() * 1000 / sr)) if sr > 0 else None
            return sr, ch, dur_ms
    except Exception:  # noqa: BLE001  (01 의 sample_rate 는 기록용, dubsel 은 16 kHz 로 바꿔 읽습니다)
        return 16000, 1, None


def _audio_info(path: Path) -> tuple[int, int | None]:
    sr, _, dur_ms = _wav_meta(path)
    return sr, dur_ms


def _stage_vocals(src: Path, dst: Path) -> int:
    """vocals 파일을 clip 폴더 안으로 스테이징합니다. 16 kHz 모노가 아니면 ffmpeg 로 변환해 K01-c 계약과 용량을 맞춥니다."""
    sr, ch, _ = _wav_meta(src)
    if sr == 16000 and ch == 1:
        _stage_file(src, dst)
        return 16000
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_r = src.resolve()
    marker = dst.with_name(f".{dst.name}.meta.json")
    try:
        s_st = src_r.stat()
        if dst.is_file() and marker.is_file():
            m = read_json(marker)
            if (
                isinstance(m, dict)
                and m.get("src") == str(src_r)
                and m.get("size") == s_st.st_size
                and m.get("mtime_ns") == s_st.st_mtime_ns
                and _wav_meta(dst)[:2] == (16000, 1)
            ):
                return 16000
    except (OSError, json.JSONDecodeError, AttributeError):
        pass
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp.wav")
    try:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src_r),
             "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(tmp)],
            check=True,
        )
        for _ in range(40):
            try:
                os.replace(tmp, dst)
                break
            except PermissionError:
                time.sleep(0.05)
        else:
            os.replace(tmp, dst)
        try:
            s_st = src_r.stat()
            write_json(marker, {"src": str(src_r), "size": s_st.st_size, "mtime_ns": s_st.st_mtime_ns})
        except OSError:
            pass
        return 16000
    except (FileNotFoundError, subprocess.CalledProcessError, OSError):
        tmp.unlink(missing_ok=True)
        _stage_file(src_r, dst)
        return sr


def _stage_file(src: Path, dst: Path) -> None:
    """src 파일을 clip 폴더 안 dst 로 안전하게 복사해 상대 경로 계약을 맞춥니다."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_r = src.resolve()
    if dst.is_file():
        try:
            if dst.resolve() == src_r:
                return
            s_st, d_st = src_r.stat(), dst.stat()
            if s_st.st_size == d_st.st_size and s_st.st_mtime_ns == d_st.st_mtime_ns:
                return
        except OSError:
            pass
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(src_r, tmp)
        for _ in range(40):
            try:
                os.replace(tmp, dst)
                return
            except PermissionError:
                time.sleep(0.05)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def prepare(work: Path, vocals: Path | None = None, model: str | None = None) -> Path:
    clip = work / CLIP_DIR
    (clip / "dubsel" / "05_script_final.json").unlink(missing_ok=True)
    (clip / "dubsel" / "03_analysis.json").unlink(missing_ok=True)
    clip_id = work.resolve().parent.name or "clip"
    asr = read_json(work / "s2_asr" / "asr.json")
    detail = [d for d in read_json(work / "s2_asr" / "whisperx.json").get("segments") or []
              if str(d.get("text") or "").strip()]  # transcribe.build_manifest 와 같이 빈 문장은 뺀 순서 = 줄 번호
    rows = _source_manifest(work)
    if len(detail) != len(asr.get("segments") or []):
        log(f"주의: 낱말 정렬 문장 {len(detail)}개 ≠ 대본 줄 {len(asr.get('segments') or [])}개 → 낱말 시각 없이 넘김")
        detail = []
    # 화자 분리 판의 whisperx.json 은 줄마다 segment_id 를 적습니다. 있으면 번호로 짝짓고 글이 같은지까지 확인합니다
    detail_by_id: dict[int, dict] | None = None
    has_id = [d.get("segment_id") is not None for d in detail]
    if detail and any(has_id):
        # 번호·글을 asr.json 과 실제로 dubsel 에 넘길 대본(rows) 양쪽에 맞춰 봅니다. 일부만 번호가 있으면 위치로 짝짓지 않습니다
        ids = [int(d["segment_id"]) for d in detail if d.get("segment_id") is not None]
        detail_by_id = {int(d["segment_id"]): d for d in detail if d.get("segment_id") is not None}
        asr_text = {int(a["segment_id"]): str(a.get("source_en") or "").strip() for a in asr.get("segments") or []}
        bad = [k for k, d in detail_by_id.items() if asr_text.get(k) != str(d.get("text") or "").strip()]
        bad += [int(r["segment_id"]) for r in rows
                if str((detail_by_id.get(int(r["segment_id"])) or {}).get("text") or "").strip()
                != str(r.get("source_en") or "").strip()
                or ((detail_by_id.get(int(r["segment_id"])) or {}).get("speaker") is not None
                    and str(detail_by_id[int(r["segment_id"])]["speaker"]) != str(r.get("speaker_id") or SPEAKER))]
        row_ids = [int(r["segment_id"]) for r in rows]
        if (not all(has_id) or len(ids) != len(set(ids)) or bad or set(detail_by_id) != set(asr_text)
                or len(row_ids) != len(set(row_ids)) or set(row_ids) != set(asr_text)):
            log(f"주의: whisperx.json·asr.json·번역 대본의 줄이 맞지 않습니다(예: {sorted(set(bad))[:5]}) → 낱말 시각 없이 넘김")
            detail, detail_by_id = [], None
    vocals = (vocals or _vocals(work)).resolve()
    sr, vocals_dur_ms = _audio_info(vocals)

    segs, items, failed = [], [], []
    prev_end = 0
    for r in rows:
        sid, n = seg_id(r["segment_id"]), int(r["segment_id"])
        start, end = ms(r["start_sec"]), ms(r["end_sec"])
        if vocals_dur_ms is not None:
            start = min(start, vocals_dur_ms)
            end = min(end, vocals_dur_ms)
        start = max(prev_end, start)
        end = max(start, end)
        prev_end = end
        if detail_by_id is not None:
            # dubsel 다시 돌리기 전 대본(번역 단계)은 받아쓰기 줄 번호를 그대로 씁니다
            d = detail_by_id.get(n, {})
        else:
            d = detail[n - 1] if 0 < n <= len(detail) else {}
        segs.append({"seg_id": sid, "speaker_id": r.get("speaker_id") or SPEAKER, "start_ms": start,
                     "end_ms": end, "text": str(r.get("source_en") or ""), "words": _words(d, start, end)})
        ko_raw = r.get("translated_ko") or r.get("translation_ko") or ""
        text, why = clean_ko(ko_raw)
        if why:
            failed.append({"seg_id": sid, "reason": why})
        else:
            items.append({"seg_id": sid, "text_ko": text, "style": None, "listener": None})
    ko = {i["seg_id"]: i["text_ko"] for i in items}
    order = [s["seg_id"] for s in segs]
    idx_by_sid = {sid: idx for idx, sid in enumerate(order)}
    for i in items:  # 앞뒤 두 줄 번역을 맥락으로(예시 클립과 같은 형식)
        k = idx_by_sid[i["seg_id"]]
        i["ctx_prev"] = [ko[x] for x in order[max(0, k - 2):k] if x in ko]
        i["ctx_next"] = [ko[x] for x in order[k + 1:k + 3] if x in ko]

    vocals_rel = f"audio/{vocals.name}"
    staged_sr = _stage_vocals(vocals, clip / vocals_rel)
    write_json(clip / "01_asr.json", {"schema": "pstts.asr.v1", "clip_id": clip_id, "sample_rate": staged_sr,
                                      "vocals_path": vocals_rel, "segments": segs})
    raw_ref = str(asr.get("ref_wav") or "").strip()
    ref_str = None
    if raw_ref:
        ref_src = Path(raw_ref)
        if ref_src.is_file():
            ref_str = f"refs/{ref_src.name}"
            _stage_file(ref_src, clip / ref_str)
    ref_row = next((r for r in rows if r["segment_id"] == asr.get("ref_segment")), None)
    speakers = list(dict.fromkeys(s["speaker_id"] for s in segs)) or [SPEAKER]
    ref_items = []
    spk_info = asr.get("speakers") if isinstance(asr.get("speakers"), dict) else {}
    for spk in speakers:
        info = spk_info.get(spk) or {}
        if info.get("ref_wav") and Path(info["ref_wav"]).is_file():
            # 화자 분리 판: 화자마다 그 사람 혼자 말한 구간으로 만든 참고 목소리
            spk_ref = f"refs/{Path(info['ref_wav']).name}"
            _stage_file(Path(info["ref_wav"]), clip / spk_ref)
            wins = [[ms(a), ms(b)] for a, b in info.get("windows") or []]
            ref_items.append({
                "speaker_id": spk, "ref_wav": spk_ref,
                "ref_text": str(info.get("ref_text") or "").strip(),  # 참고 구간 안 낱말만(없으면 빈 글)
                "ref_ms": int(round(float(info.get("ref_sec") or 0) * 1000)), "clips": wins, "flags": [],
            })
            continue
        if spk_info:
            # 화자 분리 판인데 이 화자의 참고 목소리가 없음: 다른 화자의 전체 참고 목소리를 이 화자 것으로 적지 않습니다
            ref_items.append({"speaker_id": spk, "ref_wav": None, "ref_text": "", "ref_ms": 0, "clips": [],
                              "flags": ["no_speaker_ref"]})
            continue
        spk_row = ref_row if ref_row and (ref_row.get("speaker_id") or SPEAKER) == spk else next(
            (r for r in rows if (r.get("speaker_id") or SPEAKER) == spk), ref_row)
        s_ms = ms(spk_row["start_sec"]) if spk_row else 0
        e_ms = max(s_ms, ms(spk_row["end_sec"])) if spk_row else 0
        ref_items.append({
            "speaker_id": spk, "ref_wav": ref_str, "ref_text": str((spk_row or {}).get("source_en") or ""),
            "ref_ms": max(0, e_ms - s_ms) if spk_row else 0,
            "clips": [[s_ms, e_ms]] if spk_row else [], "flags": [],
        })
    write_json(clip / "refs.json", {
        "schema": "pstts.refs.v1", "clip_id": clip_id, "sample_rate": 48000,  # refs.v1 스키마가 48000 으로 고정(dubsel 은 speaker_map 만 읽음)
        "items": ref_items,
        "speaker_map": {spk: spk for spk in speakers}})
    log_p = work / "s3_translate" / "log.json"
    log_model = None
    if log_p.is_file():
        try:
            log_model = read_json(log_p).get("model")
        except (OSError, json.JSONDecodeError, AttributeError):
            log_model = None
    model = model or log_model or "claude"
    write_json(clip / "a_return" / "04_translation.json", {
        "schema": "pstts.translation.v1", "clip_id": clip_id,
        "engine": {"name": "ko-sync-dub pipeline/translate", "model": model, "version": "main", "uses_llm": True},
        "items": items})
    write_json(clip / "a_return" / "04_translation_failed.json",
               {"schema": "pstts.translation_failed.v1", "clip_id": clip_id, "items": failed})
    write_json(clip / META_FILE, {"manifest_sha256": _rows_sha256(rows), "n_segments": len(rows)})
    log(f"준비: 줄 {len(segs)}개 → 04 {len(items)}개, 실패로 뺀 줄 {len(failed)}개 → {clip}")
    for f in failed:
        log(f"  {f['seg_id']} 뺌: {f['reason']}")
    return clip


# ---------------------------------------------------------------- run: dubsel 실행

def dotenv_value(name: str, path: Path = REPO / ".env") -> str | None:
    """저장소 맨 위 .env 에서 값 하나를 읽습니다(값은 출력하지 않습니다)."""
    try:
        for raw in path.read_bytes().decode("utf-8-sig", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            k, sep, v = line.partition("=")
            if not sep or k.strip() != name:
                continue
            v = v.strip()
            if not v:
                continue
            if v[0] in ("'", '"') and len(v) >= 2:
                q = v[0]
                end = v.find(q, 1)
                val = v[1:end] if end != -1 else v[1:]
            else:
                val = v.split("#", 1)[0].strip()
            if val:
                return val
    except OSError:
        pass
    return None


def run(work: Path, python: str | None = None, mock: bool = False, timeout: float = 1800.0) -> int:
    py = python or os.environ.get("DUBSEL_PY") or sys.executable
    clip_dir = (work / CLIP_DIR).resolve()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cmd = [
        py, "-X", "utf8", str(RUN_DUBSEL),
        "--clip-dir", str(clip_dir),
        "--fixed-time", now_utc,
    ] + (["--mock"] if mock else [])
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", RUNS_DIR=str((clip_dir / "runs").resolve()))
    for drop_key in ("VIRTUAL_ENV", "ANTHROPIC_API_KEY", "LANGSMITH_API_KEY"):
        env.pop(drop_key, None)
    # dubsel 의 CometKiwi/LLM 이 맨 위 .env 키를 안정적으로 쓰도록 환경변수로 주입합니다.
    for key in ("HF_TOKEN", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        if not env.get(key) and (val := dotenv_value(key)):
            env[key] = val
    log("실행: " + " ".join(cmd))
    try:
        return subprocess.run(cmd, cwd=str(DUBSEL_SERVICE), env=env, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        log(f"dubsel 시간 초과 ({int(timeout)}초)")
        return 124


# ---------------------------------------------------------------- apply: 05 → 덩어리 대본

def apply(work: Path, allow_mock: bool = False) -> list[dict]:
    sc = read_json(work / CLIP_DIR / "dubsel" / "05_script_final.json")
    if sc.get("mock") is not False and not allow_mock:
        raise RuntimeError("05 가 --mock(배관 시험) 결과라 넣지 않음. 그래도 넣으려면 --allow-mock")
    cur = read_json(work / "manifest_translate.json")["segments"]
    already_applied = any("dubsel" in r for r in cur)
    if already_applied:
        rows = _source_manifest(work)
    else:
        rows = cur
    meta_p = work / CLIP_DIR / META_FILE
    if not meta_p.is_file():
        raise RuntimeError(
            f"prepare 메타데이터({META_FILE})가 없습니다. prepare/run 을 다시 실행한 뒤 apply 하세요."
        )
    try:
        meta_doc = read_json(meta_p)
    except (OSError, json.JSONDecodeError) as e:
        raise RuntimeError(f"prepare 메타데이터({META_FILE})를 읽지 못했습니다: {e}") from e
    want_sha = meta_doc.get("manifest_sha256") if isinstance(meta_doc, dict) else None
    got_sha = _rows_sha256(rows)
    if not want_sha or got_sha != want_sha:
        raise RuntimeError(
            "manifest_translate.json 이 prepare 시점과 다릅니다. prepare/run 을 다시 실행한 뒤 apply 하세요."
        )
    if not already_applied:
        write_json(work / SEG_BACKUP, {"segments": cur})
    by_sid = {seg_id(r["segment_id"]): r for r in rows}
    done = {s["seg_id"]: s for s in sc.get("segments") or []}

    out: list[dict] = []
    for sid, r in by_sid.items():
        s = done.get(sid)
        if not s or not s.get("chunks"):  # 건너뛴 줄·번역 실패로 뺀 줄: 원래 줄 그대로
            out.append({**r, "dubsel": {"segment_id": r["segment_id"], "seg_id": sid, "chunk": None}})
            continue
        extra = {k: r[k] for k in _PRESERVE_KEYS if k in r}
        for c in s["chunks"]:
            start = int(c["start_ms"]) / 1000
            dur = int(c["target_ms"]) / 1000
            out.append({
                "speaker_id": r.get("speaker_id") or SPEAKER,
                "start_sec": round(start, 3),
                "end_sec": round(start + dur, 3),
                "orig_duration_sec": round(dur, 3),
                "allowed_duration_sec": round(dur, 3),
                "target_ko_syllables": max(1, int(round(dur * KOREAN_SPS))),
                "source_en": r.get("source_en", ""),
                "translated_ko": c["text"],
                **extra,
                "dubsel": {"segment_id": r["segment_id"], "seg_id": sid, "chunk": int(c["idx"]),
                           "n_chunks": len(s["chunks"]), "pause_after_ms": c.get("pause_after_ms"),
                           "rho": c.get("rho"), "rho_tts": c.get("rho_tts"), "status": s.get("status"),
                           "text_ko": s.get("text_ko")},
            })
    out.sort(key=lambda x: (float(x["start_sec"]), x["dubsel"]["segment_id"], x["dubsel"]["chunk"] or 0))
    for i, row in enumerate(out, 1):
        row["segment_id"] = i  # tts.py 는 정수 줄 번호로 결과를 묶습니다
    write_json(work / "manifest_translate.json", {"segments": out})
    n_chunk = sum(1 for r in out if r["dubsel"]["chunk"] is not None)
    log(f"적용: 줄 {len(rows)}개 → TTS {len(out)}줄(덩어리 {n_chunk}, 원래 줄 그대로 {len(out) - n_chunk})"
        + (" — mock 결과" if sc.get("mock") else ""))
    return out


def main() -> int:
    configure_windows_console()
    ap = argparse.ArgumentParser(description="dubsel 연결(main ↔ dubsel 계약 파일)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "run", "apply", "all"):
        p = sub.add_parser(name)
        p.add_argument("--work", type=Path, required=True, help="작업의 work 폴더(manifest_translate.json 이 있는 곳)")
        if name in ("prepare", "all"):
            p.add_argument("--vocals", type=Path, default=None, help="분리한 목소리(기본: s1_preprocess/roformer/result.json)")
        if name in ("run", "all"):
            p.add_argument("--python", default=None, help="dubsel 환경 파이썬(기본: DUBSEL_PY, 없으면 지금 파이썬)")
            p.add_argument("--mock", action="store_true", help="LLM·CometKiwi 없이 배관만 시험")
        if name in ("apply", "all"):
            p.add_argument("--allow-mock", action="store_true", help="--mock 결과도 대본에 넣음(시험용)")
    a = ap.parse_args()
    try:
        if a.cmd in ("prepare", "all"):
            prepare(a.work, a.vocals)
        if a.cmd in ("run", "all"):
            rc = run(a.work, a.python, a.mock)
            if rc != 0:
                log(f"dubsel 실패(exit {rc}): {a.work / CLIP_DIR} 의 contract_report_*.json·dubsel/*.log 확인")
                return rc
        if a.cmd in ("apply", "all"):
            apply(a.work, a.allow_mock)
    except RuntimeError as e:
        log(f"오류: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
