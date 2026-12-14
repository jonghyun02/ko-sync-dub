"""c3_style CLI: classify-style --text T [--target LEVEL]."""
from __future__ import annotations

import argparse

from ..common.cli_common import add_common_args, load_cfg, open_run


def _cmd_classify(args: argparse.Namespace) -> int:
    from .classifier import classify, style_gate

    cfg = load_cfg(args)
    with open_run(args, "classify-style", cfg) as rc:
        with rc.stage("c3.classify", n_items=1):
            with rc.item(seg_id=args.seg_id, text=args.text):
                level, per = classify(args.text, cfg=cfg)
                result = {"text": args.text, "level": level, "per_sentence": per}
                print(f"등급: {level}")
                for p in per:
                    print(f"  {p['sentence']!r}: {p['level']} ({p['suffix']}, {p['source']})")
                if args.target:
                    g = style_gate(args.text, args.target, cfg)
                    result["gate"] = {"passed": g.passed, "reason": g.reason, "target": args.target}
                    print(f"게이트(목표 {args.target}): {'통과' if g.passed else '탈락'} {g.reason}")
                    if g.reason.startswith("STYLE_UNKNOWN"):
                        rc.warn("STYLE_UNKNOWN", g.reason)
                rc.write_output("classify_result.json", result)
    return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("classify-style", help="문장의 말투 등급 판정(선택: 목표 등급 게이트)")
    p.add_argument("--text", required=True)
    p.add_argument("--target", default=None, choices=["HASIPSHO", "HAEYO", "HAE", "HAERA"])
    p.add_argument("--seg-id", default=None)
    add_common_args(p)
    p.set_defaults(func=_cmd_classify)
