"""CLI 등록: mfa-prep, analyze."""
from __future__ import annotations

import argparse
from pathlib import Path

from ..common.cli_common import add_common_args, load_cfg, open_run


def _resolve_wav(args, asr) -> Path:
    """--wav 가 없으면 01 의 vocals_path 를 01 파일 옆에서 찾습니다."""
    if getattr(args, "wav", None):
        return Path(args.wav)
    return Path(args.asr).parent / asr.vocals_path


def _cmd_mfa_prep(args: argparse.Namespace) -> int:
    from ..io import adapters
    from . import mfa_corpus

    cfg = load_cfg(args)
    asr_path = Path(args.asr)
    with open_run(args, "mfa-prep", cfg, inputs=[asr_path] + ([Path(args.wav)] if args.wav else [])) as rc:
        with rc.stage("c1.mfa_prep") as st:
            asr = adapters.load_asr(asr_path, asr_seconds=args.asr_seconds, warn=lambda m: rc.warn(m.split(":")[0], m))
            wav = _resolve_wav(args, asr)
            st.set_items(len(asr.segments))
            cmds = mfa_corpus.prepare(asr, wav, args.out)
            rc.write_output("mfa_commands.txt", "\n".join(cmds) + "\n")
            print(f"MFA 코퍼스 {len(asr.segments)}개 세그먼트 -> {args.out}")
            print("MFA 별도 환경(colab/mfa_align.ipynb)에서 아래 명령을 실행하세요:")
            for c in cmds:
                print("  " + c)
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    from ..io import adapters
    from . import analyze as an

    cfg = load_cfg(args)
    asr_path = Path(args.asr)
    inputs = [asr_path] + ([Path(args.wav)] if args.wav else [])
    with open_run(args, "analyze", cfg, inputs=inputs) as rc:
        with rc.stage("c1.load") as st:
            asr = adapters.load_asr(asr_path, asr_seconds=args.asr_seconds, warn=lambda m: rc.warn(m.split(":")[0], m))
            wav = _resolve_wav(args, asr)
            st.set_items(len(asr.segments))
        with rc.stage("c1.analyze", n_items=len(asr.segments)):
            segs, skipped = an.analyze_clip(asr, wav, cfg, textgrid_dir=args.textgrid_dir)
        with rc.stage("c1.write", n_items=len(segs)):
            data = an.write_analysis(args.out, asr.clip_id, cfg, segs, skipped)
            rc.copy_output(args.out, "03_analysis.json")
            rc.write_output("analysis_summary.json", an.summarize(data))
        print(f"분석 완료: 세그먼트 {len(segs)}개, 건너뜀 {len(skipped)}개 -> {args.out}")
        for s in skipped:
            print(f"  건너뜀 {s['seg_id']}: {s['reason']}")
        if not segs and any(s["reason"].startswith("ERROR:") for s in skipped):
            return 1  # 모든 세그먼트가 오류로 실패(오류 상세는 실행 폴더 errors/)
    return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("mfa-prep", help="MFA 입력 코퍼스(세그먼트 wav + .lab) 생성, 실행할 mfa 명령 출력")
    p.add_argument("--asr", required=True, help="01_asr.json")
    p.add_argument("--wav", default=None, help="vocals.wav (기본: 01 의 vocals_path)")
    p.add_argument("--out", required=True, help="코퍼스 출력 폴더")
    p.add_argument("--asr-seconds", action="store_true", help="01 의 시각이 초 단위 실수일 때 ms 로 변환")
    add_common_args(p)
    p.set_defaults(func=_cmd_mfa_prep)

    p = subparsers.add_parser("analyze", help="C1 영어 시간축 분석: 01 + vocals.wav (+ TextGrid) -> 03")
    p.add_argument("--asr", required=True, help="01_asr.json")
    p.add_argument("--wav", default=None, help="vocals.wav (기본: 01 의 vocals_path)")
    p.add_argument("--textgrid-dir", default=None, help="MFA TextGrid 폴더(<seg_id>.TextGrid). 없으면 word_uniform")
    p.add_argument("--out", required=True, help="03_analysis.json 출력 경로")
    p.add_argument("--asr-seconds", action="store_true", help="01 의 시각이 초 단위 실수일 때 ms 로 변환")
    add_common_args(p)
    p.set_defaults(func=_cmd_analyze)
