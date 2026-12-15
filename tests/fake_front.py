"""시험용 가짜 앞단 도구(pipeline/separate.py·transcribe.py 와 같은 인자·결과 파일). GPU·모델 없이 돈다.

--input 이 있으면 분리(입력을 목소리로, 무음을 배경음으로), --audio 가 있으면 받아쓰기(정해 둔 문장 세 개를
진짜 transcribe.build_manifest·pick_ref 로 줄 목록·참고 목소리로 만듦). FAKE_FRONT_FAIL 이면 결과 없이 죽는다.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SENTS = [{"start": 0.5, "end": 2.0, "text": "Hello there."},
         {"start": 2.4, "end": 4.1, "text": "This is a test."},
         {"start": 4.5, "end": 5.6, "text": "Goodbye."}]


def main() -> int:
    ap = argparse.ArgumentParser()
    for a in ("--input", "--out", "--engine", "--model", "--model-dir", "--audio", "--vocals", "--work", "--device"):
        ap.add_argument(a)
    args = ap.parse_args()
    print(f"가짜 앞단: {sys.argv[1:]}", flush=True)
    if os.environ.get("FAKE_FRONT_FAIL"):
        return 1
    if args.input:
        import numpy as np
        import soundfile as sf

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.input, out / "vocals.wav")
        y, sr = sf.read(args.input, dtype="float32")
        sf.write(str(out / "no_vocals.wav"), np.zeros_like(y), sr)
        (out / "result.json").write_text(json.dumps({"engine": "fake roformer", "vocals": str(out / "vocals.wav"),
                                                     "no_vocals": str(out / "no_vocals.wav")}), encoding="utf-8")
        return 0
    from pipeline.transcribe import build_manifest, pick_ref

    work = Path(args.work)
    manifest = build_manifest(SENTS)
    ref = work / "s2_refs" / "ref_SPEAKER_00.wav"
    sid, snr = pick_ref(manifest, Path(args.vocals), ref)
    (work / "s2_asr").mkdir(parents=True, exist_ok=True)
    (work / "s2_asr" / "asr.json").write_text(json.dumps({"engine": "fake whisperx", "segments": manifest,
                                                          "ref_wav": str(ref), "ref_segment": sid,
                                                          "audio": args.audio}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
