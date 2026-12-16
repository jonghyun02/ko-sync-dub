"""패키저 B: K05 통과를 확인한 뒤 D/handoff_B/ 에 B 가 받는 파일 전부를 만듭니다.

handoff_B/: 05_script_final.json, refs/ + refs.json, audio/bgm_48k.wav, audio/vocals_48k.wav(← audio/enhanced_48k.wav 복사),
            media_info.json, video/source.<확장자>(원본 복사), manifest.json, README_B.md
원본 영상은 --source-video 로 지정하거나 D/<media_info.source_video> 또는 D/source.* 에서 찾습니다. 없으면 멈춥니다.
종료코드: 0 완료 / 1 K05 실패·파일 부족(패키지 안 만듦) / 2 입력 없음
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import _util as U
from dubsel.common.cli_common import open_run

from readmes import README_B


def find_source(D: Path, media: dict, given):
    if given:
        return Path(given)
    cands: list[Path] = []
    safe = U.safe_child(D, media.get("source_video", ""))
    if safe is not None:
        cands.append(safe)
    cands.extend(sorted(D.glob("source.*")))
    return next((c for c in cands if c.is_file()), None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="패키저 B: 05 + 참조 + 배경 → handoff_B/")
    ap.add_argument("--clip-dir", required=True)
    ap.add_argument("--source-video", default=None)
    ap.add_argument("--config", default=str(U.SERVICE_YAML))
    ap.add_argument("--allow-mock", action="store_true",
                    help="배관 시험: K05-b(mock) 를 판정에서 빼고 패키지를 만들며 'B 에게 보내지 말 것' 표식 파일을 넣음")
    ap.add_argument("--fixed-time", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--run-tag", default="")
    args = ap.parse_args(argv)
    D = Path(args.clip_dir)
    dub = D / "dubsel"
    with open_run(args, "integration_pack_b"):
        need = [dub / "05_script_final.json", dub / "03_analysis.json", D / "refs.json", D / "media_info.json"]
        miss = [str(p) for p in need if not p.is_file()]
        if miss:
            print("[입력 오류] 없음:", miss, file=sys.stderr)
            return 2
        from dubsel.common.config import load_config
        try:
            clip_id, checks, stats, inputs = U.ck.check_k05(need[0], need[1], need[2], load_config(Path(args.config)))
        except (FileNotFoundError, json.JSONDecodeError, OSError, ValueError) as e:
            print(f"[입력 오류] {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        print("K05:")
        excl = {"K05-b": "배관 시험(--allow-mock)"} if args.allow_mock else None
        # run_dubsel 의 K05 보고서(contract_report_K05.json)와 내용이 다를 수 있어 파일을 분리합니다
        _, rc = U.report_checks("k05", clip_id, checks, stats, inputs, D, args.fixed_time, excluded=excl,
                                suffix="_PACK_B")
        if rc != 0:
            print("K05 실패 → handoff_B 를 만들지 않음")
            return 1
        try:
            media, refs = U.ck.load_json(need[3]), U.ck.load_json(need[2])
        except (FileNotFoundError, json.JSONDecodeError, OSError) as e:
            print(f"[입력 오류] {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        src = find_source(D, media, args.source_video)
        files = {  # 목적지(handoff_B 기준) → 원본
            "05_script_final.json": need[0], "refs.json": need[2], "media_info.json": need[3],
            "audio/bgm_48k.wav": D / "audio" / "bgm_48k.wav",
            "audio/vocals_48k.wav": D / "audio" / "enhanced_48k.wav",
        }
        if src is not None:
            files[f"video/source{src.suffix}"] = src
        bad_refs: list[str] = []
        for it in refs.get("items", []):
            raw_ref = it.get("ref_wav")
            if raw_ref:
                safe = U.safe_child(D, raw_ref)
                if safe is None:
                    bad_refs.append(str(raw_ref))
                    continue
                rel_key = str(safe.relative_to(D.resolve())).replace("\\", "/")
                files[rel_key] = safe
        if bad_refs:
            print("[멈춤] 허용 범위를 벗어난 ref_wav 경로:", *bad_refs, sep="\n  ")
            return 1
        miss = [f"{k} ← {v}" for k, v in files.items() if not Path(v).is_file()]
        if src is None:
            miss.append("원본 영상(--source-video 또는 D/source.*)")
        if miss:
            print("[멈춤] handoff_B 에 넣을 파일이 없음:", *miss, sep="\n  ")
            return 1
        out = D / "handoff_B"
        out.mkdir(exist_ok=True)
        out_r = out.resolve()
        manifest = {}
        for dst, srcp in files.items():
            t = (out / dst).resolve()
            if t == out_r or not t.is_relative_to(out_r):
                print(f"[멈춤] 허용 범위를 벗어난 목적지 경로: {dst}", file=sys.stderr)
                return 1
            t.parent.mkdir(parents=True, exist_ok=True)
            if Path(srcp).resolve() != t:
                shutil.copyfile(srcp, t)
            manifest[dst] = U.sha256_file(t)
        (out / "README_B.md").write_text(README_B, encoding="utf-8")
        manifest["README_B.md"] = U.sha256_file(out / "README_B.md")
        mock_marker = out / "MOCK_PIPELINE_TEST_DO_NOT_SEND.txt"
        if args.allow_mock and U.ck.load_json(need[0]).get("mock") is True:
            mock_marker.write_text(
                "이 패키지의 05 는 mock(--mock-llm --mock-qe) 로 만든 배관 시험 결과다. 팀원 B 에게 보내지 말 것.\n",
                encoding="utf-8")
            manifest["MOCK_PIPELINE_TEST_DO_NOT_SEND.txt"] = U.sha256_file(mock_marker)
        else:
            mock_marker.unlink(missing_ok=True)
        man = {"schema": "pstts.manifest.v1", "clip_id": clip_id, "files": dict(sorted(manifest.items()))}
        errs = U.ck.schema_errors(man, "manifest")
        if errs:
            print("[오류] manifest 가 자기 스키마를 위반:", errs[:3], file=sys.stderr)
            return 1
        U.write_json(out / "manifest.json", man)
        print(f"handoff_B 완료: {out} (파일 {len(manifest)}개 + manifest.json)")
        return 0


if __name__ == "__main__":
    sys.exit(main())
