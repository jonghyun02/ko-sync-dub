"""CLI 등록: qe --candidates F --analysis F --out F."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..common.cli_common import add_common_args, load_cfg, open_run


def _cmd_qe(args: argparse.Namespace) -> int:
    from .run import run_qe

    cfg = load_cfg(args)
    cand, ana, out = Path(args.candidates), Path(args.analysis), Path(args.out)
    with open_run(args, "qe", cfg, inputs=[cand, ana]) as rc:
        qe = None
        if args.mock_qe:
            from .mock import MockQE, hash_score
            qe = MockQE(default_fn=hash_score)
        with rc.stage("c4.qe"):
            res = run_qe(cand, ana, out, cfg, qe)
        print(json.dumps(res["_stats"], ensure_ascii=False))
    return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("qe", help="C4 CometKiwi 의미 점수: c2_candidates + 03 -> c4_qe.json")
    p.add_argument("--candidates", required=True, help="work/c2_candidates.json")
    p.add_argument("--analysis", required=True, help="03_analysis.json")
    p.add_argument("--out", required=True, help="work/c4_qe.json (캐시 겸용)")
    add_common_args(p)
    p.set_defaults(func=_cmd_qe)
