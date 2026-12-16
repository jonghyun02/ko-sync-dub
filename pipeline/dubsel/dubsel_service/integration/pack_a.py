"""패키저 A: K01 통과 시 D/handoff_A/ 에 01_asr.json, translate_request.json, README_A.md 를 만듭니다.

사용: PYTHONUTF8=1 <python> integration/pack_a.py --clip-dir D
종료코드: 0 완료 / 1 K01 실패(패키지 안 만듦) / 2 입력 없음
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import _util as U
from dubsel.common.cli_common import open_run

from readmes import README_A


def build_request(asr: dict, source_01_sha256: str | None = None) -> dict:
    segs = asr["segments"]
    items = []
    for i, s in enumerate(segs):
        items.append({
            "seg_id": s["seg_id"], "speaker_id": s["speaker_id"],
            "start_ms": s["start_ms"], "end_ms": s["end_ms"], "dur_ms": s["end_ms"] - s["start_ms"],
            "text_en": s["text"],
            "prev_seg_id": segs[i - 1]["seg_id"] if i > 0 else None,
            "next_seg_id": segs[i + 1]["seg_id"] if i + 1 < len(segs) else None,
        })
    doc = {"schema": "pstts.translate_request.v1", "clip_id": asr["clip_id"], "source_lang": "en",
           "target_lang": "ko", "items": items}
    if source_01_sha256 is not None:
        doc["source_01_sha256"] = source_01_sha256
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="패키저 A: 01 → handoff_A/")
    ap.add_argument("--clip-dir", required=True)
    ap.add_argument("--reject-legacy-01", action="store_true", help="구버전(df2·수기 수정) 01_asr.json 거부")
    ap.add_argument("--fixed-time", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--run-tag", default="")
    args = ap.parse_args(argv)
    D = Path(args.clip_dir)
    with open_run(args, "integration_pack_a"):
        try:
            clip_id, checks, stats, inputs = U.ck.check_k01(
                D / "01_asr.json", D / "media_info.json", D / "refs.json",
                reject_legacy_01=args.reject_legacy_01,
            )
        except (FileNotFoundError, json.JSONDecodeError, OSError) as e:
            print(f"[입력 오류] {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        print("K01:")
        _, rc = U.report_checks("k01", clip_id, checks, stats, inputs, D, args.fixed_time)
        if rc != 0:
            print("K01 실패 → handoff_A 를 만들지 않음")
            return 1
        asr_path = D / "01_asr.json"
        asr = U.ck.load_json(asr_path)
        out = D / "handoff_A"
        out.mkdir(exist_ok=True)
        shutil.copyfile(asr_path, out / "01_asr.json")
        req = build_request(asr, source_01_sha256=U.sha256_file(asr_path))
        errs = U.ck.schema_errors(req, "translate_request")
        if errs:
            print("[오류] translate_request 가 자기 스키마를 위반:", errs[:3], file=sys.stderr)
            return 1
        U.write_json(out / "translate_request.json", req)
        (out / "README_A.md").write_text(README_A, encoding="utf-8")
        print(f"handoff_A 완료: {out} (구간 {len(req['items'])}개)")
        return 0


if __name__ == "__main__":
    sys.exit(main())
