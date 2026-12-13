"""시험용 가짜 MOSS-TTS(pipeline/tts.py 와 같은 인자·결과 파일). GPU·모델 없이 줄마다 무음 wav 를 쓴다.

FAKE_MOSS_FAIL=3,5 이면 그 줄은 failed(빈 소리)로 적는다. FAKE_MOSS_CRASH 면 결과 없이 죽고,
FAKE_MOSS_SLEEP=초 면 모델을 올리는 척 그만큼 기다린다(끄기·동시 실행 시험용).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.utils import moss_source_key  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    for a in (
        "--work", "--vocals", "--ref", "--model", "--codec", "--out",
        "--ref-strategy", "--language", "--temperature", "--top-p", "--top-k", "--repetition-penalty", "--seed",
    ):
        ap.add_argument(a)
    ap.add_argument("--no-duration", action="store_true")
    ap.add_argument("--no-duration-guard", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    time.sleep(float(os.environ.get("FAKE_MOSS_SLEEP") or 0))
    if os.environ.get("FAKE_MOSS_CRASH"):
        print("가짜 합성 도중에 죽음", flush=True)
        return 1
    work = Path(args.work)
    source = moss_source_key(Path(args.vocals), Path(args.ref), args.model, args.codec)
    segs = json.loads((work / "manifest_translate.json").read_text(encoding="utf-8"))["segments"]
    if args.only:
        want = {int(x) for x in args.only.split(",")}
        segs = [s for s in segs if s["segment_id"] in want]
        out, name = Path(args.out), "line_{:04d}.wav"
    else:
        out, name = work / "s4_tts", "seg_{:04d}_raw.wav"
    out.mkdir(parents=True, exist_ok=True)
    fail = {int(x) for x in os.environ.get("FAKE_MOSS_FAIL", "").split(",") if x}
    old = json.loads((out / "result.json").read_text(encoding="utf-8")).get("lines", []) if args.only and (out / "result.json").is_file() else []
    rows = [r for r in old if r["segment_id"] not in {s["segment_id"] for s in segs}]
    for i, s in enumerate(segs):
        sid, dur = s["segment_id"], float(s["allowed_duration_sec"])
        with wave.open(str(out / name.format(sid)), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(b"\0\0" * int(dur * 24000))
        rows.append({"segment_id": sid, "path": str(out / name.format(sid)), "duration_sec": dur, "duration_ratio": 1.0,
                     "ref_mode": "GLOBAL_FALLBACK", "seg_snr_db": 20.0, "text": s.get("translated_ko", ""),
                     "start_sec": s["start_sec"], "end_sec": s["end_sec"], "gen": f"gen_{sid:04d}_fake.pt", "source": source,
                     "failed": sid in fail, "finished_at": time.time()})
        (out / "progress.json").write_text(json.dumps({"phase": "generate", "done": i + 1, "total": len(segs),
                                                       "fraction": (i + 1) / len(segs)}), encoding="utf-8")
    (out / "result.json").write_text(json.dumps({"engine": "fake", "lines": rows}, ensure_ascii=False), encoding="utf-8")
    (out / "progress.json").write_text(json.dumps({"phase": "done", "fraction": 1.0, "finished_at": time.time()}),
                                       encoding="utf-8")
    print(f"가짜 합성 {len(segs)}줄", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
