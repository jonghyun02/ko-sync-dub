"""CLI 등록: paraphrase 명령."""
from __future__ import annotations

import argparse
from pathlib import Path

from ..common.cli_common import add_common_args, load_cfg, open_run


def _cmd_paraphrase(args: argparse.Namespace) -> int:
    from .llm_port import make_llm
    from .run import run_paraphrase

    cfg = load_cfg(args)
    inputs = [Path(args.analysis), Path(args.translation)] + ([Path(args.calibration)] if args.calibration else [])
    with open_run(args, "paraphrase", cfg, inputs=inputs) as rc:
        llm = make_llm(cfg, mock=args.mock_llm)
        out = run_paraphrase(args.analysis, args.translation, args.calibration, args.out, cfg, llm,
                             mock_g2p=args.mock_g2p)
        n_cand = sum(len(i["candidates"]) for i in out["doc"]["items"])
        print(f"C2 완료: 세그먼트 {out['n_items']}개, 후보 {n_cand}개, 건너뜀 {out['n_skipped']}개 -> {out['out_path']}")
        return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("paraphrase", help="C2 LLM 의역: 세그먼트마다 대체 표현 후보 생성·검증·캐시")
    p.add_argument("--analysis", required=True, help="03_analysis.json")
    p.add_argument("--translation", required=True, help="04_translation.json")
    p.add_argument("--calibration", default=None, help="p0_calibration.json (없으면 임시 계수 + 경고)")
    p.add_argument("--out", required=True, help="출력 work/c2_candidates.json")
    add_common_args(p)
    p.set_defaults(func=_cmd_paraphrase)
