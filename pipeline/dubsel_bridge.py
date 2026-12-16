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
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from pipeline.config import KOREAN_SPS

REPO = Path(__file__).resolve().parents[1]
DUBSEL_SERVICE = REPO / "pipeline" / "dubsel" / "dubsel_service"
RUN_DUBSEL = DUBSEL_SERVICE / "integration" / "run_dubsel.py"

CLIP_DIR = "s3b_dubsel"
SEG_BACKUP = "manifest_translate_seg.json"  # dubsel 을 넣기 전 원래(줄 단위) 대본
SPEAKER = "SPEAKER_00"  # main 의 전사는 화자를 나누지 않습니다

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
    """한자어 수 읽기: 11 → 십일, 1969 → 천구백육십구, 10000 → 만."""
    if n == 0:
        return "영"
    out = ""
    for unit, name in _BIG:
        d, n = divmod(n, unit)
        if d:
            out += ("" if d == 1 and name == "만" else _under_10000(d)) + name
    return out + _under_10000(n)


_NUM_RE = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(\s*%)?")


def numbers_to_ko(text: str) -> str:
    def rep(m: re.Match) -> str:
        whole = m.group(1).replace(",", "")
        out = int_to_ko(int(whole)) if len(whole) <= 16 else "".join(_DIGITS[int(c)] for c in whole)
        if m.group(2):
            out += "점" + "".join(_DIGITS[int(c)] for c in m.group(2))
        if m.group(3):
            out += " 퍼센트"
        return out

    return _NUM_RE.sub(rep, text)


_PUNCT = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "—": "-", "–": "-", ":": " ", ";": ",", "/": " "})


def clean_ko(text: str) -> tuple[str, str | None]:
    """번역문을 04 규칙에 맞춥니다. (고친 글, 못 맞춘 까닭 또는 None)."""
    t = numbers_to_ko(str(text or "")).translate(_PUNCT)
    t = " ".join(t.split())  # 줄바꿈·탭 제거
    if not HANGUL_RE.search(t):
        return t, "한글 음절 없음"
    if not KO_RE.match(t):
        bad = sorted({c for c in t if not KO_RE.match(c)})
        return t, "04 에 못 쓰는 글자: " + "".join(bad)[:20]
    return t, None


# ---------------------------------------------------------------- prepare: main → 01·refs·04

def _words(detail: dict, seg_start_ms: int, seg_end_ms: int) -> list[dict]:
    """WhisperX 정렬 낱말 → 01 의 words. 시각을 세그먼트 범위로 클램핑하고 단조 비감소(I2)·정수 시각(I1)을 보장합니다."""
    out: list[dict] = []
    seg_end_ms = max(seg_start_ms, seg_end_ms)
    prev_start = seg_start_ms
    cursor = seg_start_ms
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
            s_ms = max(prev_start, min(seg_end_ms, ms(s)))
            e_ms = max(s_ms, min(seg_end_ms, ms(e)))
            cursor = max(cursor, e_ms)
        else:
            s_ms = max(prev_start, min(cursor, seg_end_ms))
            e_ms = s_ms
        prev_start = s_ms
        out.append({"w": text, "start_ms": s_ms, "end_ms": e_ms})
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


def _sample_rate(path: Path) -> int:
    try:
        import soundfile as sf

        return int(sf.info(str(path)).samplerate)
    except Exception:  # noqa: BLE001  (01 의 sample_rate 는 기록용, dubsel 은 16 kHz 로 바꿔 읽습니다)
        return 16000


def prepare(work: Path, vocals: Path | None = None, model: str | None = None) -> Path:
    clip = work / CLIP_DIR
    (clip / "dubsel" / "05_script_final.json").unlink(missing_ok=True)
    clip_id = work.resolve().parent.name or "clip"
    asr = read_json(work / "s2_asr" / "asr.json")
    detail = [d for d in read_json(work / "s2_asr" / "whisperx.json").get("segments") or []
              if str(d.get("text") or "").strip()]  # transcribe.build_manifest 와 같이 빈 문장은 뺀 순서 = 줄 번호
    rows = _source_manifest(work)
    if len(detail) != len(asr.get("segments") or []):
        log(f"주의: 낱말 정렬 문장 {len(detail)}개 ≠ 대본 줄 {len(asr.get('segments') or [])}개 → 낱말 시각 없이 넘김")
        detail = []
    vocals = (vocals or _vocals(work)).resolve()

    segs, items, failed = [], [], []
    for r in rows:
        sid, n = seg_id(r["segment_id"]), int(r["segment_id"])
        start, end = ms(r["start_sec"]), ms(r["end_sec"])
        end = max(end, start)
        d = detail[n - 1] if 0 < n <= len(detail) else {}
        segs.append({"seg_id": sid, "speaker_id": r.get("speaker_id") or SPEAKER, "start_ms": start,
                     "end_ms": end, "text": str(r.get("source_en") or ""), "words": _words(d, start, end)})
        text, why = clean_ko(r.get("translated_ko") or "")
        if why:
            failed.append({"seg_id": sid, "reason": why})
        else:
            items.append({"seg_id": sid, "text_ko": text, "style": None, "listener": None})
    ko = {i["seg_id"]: i["text_ko"] for i in items}
    order = [s["seg_id"] for s in segs]
    for i in items:  # 앞뒤 두 줄 번역을 맥락으로(예시 클립과 같은 형식)
        k = order.index(i["seg_id"])
        i["ctx_prev"] = [ko[x] for x in order[max(0, k - 2):k] if x in ko]
        i["ctx_next"] = [ko[x] for x in order[k + 1:k + 3] if x in ko]

    write_json(clip / "01_asr.json", {"schema": "pstts.asr.v1", "clip_id": clip_id, "sample_rate": _sample_rate(vocals),
                                      "vocals_path": str(vocals), "segments": segs})
    raw_ref = str(asr.get("ref_wav") or "").strip()
    ref_str = str(Path(raw_ref)) if raw_ref else None
    ref_row = next((r for r in rows if r["segment_id"] == asr.get("ref_segment")), None)
    speakers = list(dict.fromkeys(s["speaker_id"] for s in segs)) or [SPEAKER]
    ref_items = []
    for spk in speakers:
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
    model = model or (read_json(log_p).get("model") if log_p.is_file() else None) or "claude"
    write_json(clip / "a_return" / "04_translation.json", {
        "schema": "pstts.translation.v1", "clip_id": clip_id,
        "engine": {"name": "ko-sync-dub pipeline/translate", "model": model, "version": "main", "uses_llm": True},
        "items": items})
    write_json(clip / "a_return" / "04_translation_failed.json",
               {"schema": "pstts.translation_failed.v1", "clip_id": clip_id, "items": failed})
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


def run(work: Path, python: str | None = None, mock: bool = False) -> int:
    py = python or os.environ.get("DUBSEL_PY") or sys.executable
    cmd = [py, "-X", "utf8", str(RUN_DUBSEL), "--clip-dir", str((work / CLIP_DIR).resolve())] + (["--mock"] if mock else [])
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    env.pop("VIRTUAL_ENV", None)
    # dubsel 의 CometKiwi 는 HF_TOKEN 을 dubsel_service/.env 에서만 찾으므로, 맨 위 .env 값을 환경변수로 넘깁니다.
    # (GEMINI_API_KEY 는 dubsel 이 맨 위 .env 까지 올라가 찾습니다.)
    if not env.get("HF_TOKEN") and (tok := dotenv_value("HF_TOKEN")):
        env["HF_TOKEN"] = tok
    log("실행: " + " ".join(cmd))
    return subprocess.run(cmd, cwd=str(DUBSEL_SERVICE), env=env).returncode


# ---------------------------------------------------------------- apply: 05 → 덩어리 대본

def apply(work: Path, allow_mock: bool = False) -> list[dict]:
    sc = read_json(work / CLIP_DIR / "dubsel" / "05_script_final.json")
    if sc.get("mock") is not False and not allow_mock:
        raise SystemExit("05 가 --mock(배관 시험) 결과라 넣지 않음. 그래도 넣으려면 --allow-mock")
    cur = read_json(work / "manifest_translate.json")["segments"]
    if not any("dubsel" in r for r in cur):
        write_json(work / SEG_BACKUP, {"segments": cur})
    rows = _source_manifest(work)
    by_sid = {seg_id(r["segment_id"]): r for r in rows}
    done = {s["seg_id"]: s for s in sc.get("segments") or []}

    out: list[dict] = []
    for sid, r in by_sid.items():
        s = done.get(sid)
        if not s or not s.get("chunks"):  # 건너뛴 줄·번역 실패로 뺀 줄: 원래 줄 그대로
            out.append({**r, "dubsel": {"segment_id": r["segment_id"], "seg_id": sid, "chunk": None}})
            continue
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
    if a.cmd in ("prepare", "all"):
        prepare(a.work, a.vocals)
    if a.cmd in ("run", "all"):
        rc = run(a.work, a.python, a.mock)
        if rc != 0:
            log(f"dubsel 실패(exit {rc}): {a.work / CLIP_DIR} 의 contract_report_*.json·dubsel/*.log 확인")
            return rc
    if a.cmd in ("apply", "all"):
        apply(a.work, a.allow_mock)
    return 0


if __name__ == "__main__":
    sys.exit(main())
