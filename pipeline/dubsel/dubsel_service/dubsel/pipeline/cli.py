"""CLI 등록: select 명령."""
from __future__ import annotations

import argparse
from pathlib import Path

from ..common.cli_common import add_common_args, load_cfg, open_run


def _cmd_select(args: argparse.Namespace) -> int:
    from .orchestrator import run_pipeline

    cfg = load_cfg(args)
    inputs = [Path(args.analysis), Path(args.translation)]
    for opt in (args.video_meta, args.calibration):
        if opt:
            inputs.append(Path(opt))
    with open_run(args, "select", cfg, inputs=inputs) as rc:
        out = run_pipeline(args.analysis, args.translation, args.video_meta, args.calibration, args.out_dir, cfg,
                           args)
        rc.set_extra("select_outputs", {"script": out["script_path"], **out["debug_paths"]})
        return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("select", help="통합: 03 + 04 (+ 02 + calibration) -> 05_script_final.json + 05_debug.*")
    p.add_argument("--analysis", required=True, help="03_analysis.json")
    p.add_argument("--translation", required=True, help="04_translation.json")
    p.add_argument("--video-meta", default=None, help="02_video_meta.json (없으면 w_lip 기본값 + 경고 W_LIP_DEFAULT)")
    p.add_argument("--calibration", default=None, help="p0_calibration.json (없으면 provisional + mock 표시)")
    p.add_argument("--out-dir", required=True, help="05_script_final.json, 05_debug.* 를 저장할 폴더")
    add_common_args(p)
    p.set_defaults(func=_cmd_select)
