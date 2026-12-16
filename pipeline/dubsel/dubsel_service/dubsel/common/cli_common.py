"""CLI 공통 옵션과 보조 함수. 각 모듈의 cli.py 가 가져다 씁니다."""
from __future__ import annotations

import argparse
from typing import Optional

from .config import Config, load_config
from .runlog import RunContext


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """공통 옵션을 parser 에 추가합니다(이미 있으면 건너뜀)."""
    existing = parser._option_string_actions  # noqa: SLF001
    specs = [
        (("--config",), dict(default=None, help="설정 파일 경로(기본: config/default.yaml)")),
        (("--mock-llm",), dict(action="store_true", help="LLM 대신 Mock 사용")),
        (("--mock-qe",), dict(action="store_true", help="CometKiwi 대신 Mock 사용")),
        (("--mock-g2p",), dict(action="store_true", help="g2pK 대신 Identity 사용")),
        (("--fixed-time",), dict(default=None, help="created_at 고정값(예: 2026-12-06T00:00:00Z)")),
        (("--run-dir",), dict(default=None, help="실행 로그 폴더(기본: 환경변수 RUNS_DIR 또는 ./runs)")),
        (("--log-level",), dict(default="INFO", help="로그 레벨(기본 INFO)")),
        (("--run-tag",), dict(default="", help="실행 폴더 이름 꼬리표")),
    ]
    for flags, kw in specs:
        if flags[0] not in existing:
            parser.add_argument(*flags, **kw)


def load_cfg(args: argparse.Namespace) -> Config:
    return load_config(getattr(args, "config", None))


def open_run(args: argparse.Namespace, name: str, cfg: Optional[Config] = None, inputs=None) -> RunContext:
    """공통 옵션을 반영한 RunContext 를 만듭니다(with 문에서 사용)."""
    return RunContext(name, args, cfg, run_tag=getattr(args, "run_tag", "") or "",
                      runs_dir=getattr(args, "run_dir", None), inputs=inputs,
                      log_level=getattr(args, "log_level", "INFO") or "INFO")
