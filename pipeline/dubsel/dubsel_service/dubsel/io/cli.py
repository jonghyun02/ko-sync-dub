"""io 패키지 CLI: validate --file F."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..common.cli_common import add_common_args, load_cfg, open_run
from ..common.errors import SchemaError
from . import adapters, invariants, schemas


@dataclass
class ValidationReport:
    path: str
    schema: Optional[str] = None
    violations: list[str] = field(default_factory=list)
    model: Any = None

    @property
    def ok(self) -> bool:
        return not self.violations


def validate_file(path, *, asr_seconds: bool = False, cfg=None, check_invariants: bool = True) -> ValidationReport:
    """파일의 schema 문자열로 모델을 골라 스키마 + 불변식을 검사합니다. 위반은 목록으로 돌려줍니다."""
    rep = ValidationReport(path=str(path))
    try:
        data = schemas.load_json_file(path)
    except (SchemaError, OSError) as e:
        rep.violations.append(f"[SCHEMA_INVALID] {e}")
        return rep
    if isinstance(data, dict) and "__jsonl__" in data:
        model, problems = schemas.validate_jsonl(data["__jsonl__"])
        rep.schema = data["__jsonl__"][0].get("schema") if data["__jsonl__"] else None
        rep.violations += problems
        rep.model = model
        return rep
    if asr_seconds and isinstance(data, dict) and data.get("schema") == "pstts.asr.v1":
        warns: list[str] = []
        data = adapters._convert_asr_seconds(data, warns.append)  # noqa: SLF001
    rep.schema = data.get("schema") if isinstance(data, dict) else None
    model, problems = schemas.validate_data(data)
    rep.violations += problems
    rep.model = model
    if model is not None and check_invariants:
        if isinstance(model, schemas.AnalysisFile):
            rep.violations += invariants.check_analysis(model, cfg=cfg)
        elif isinstance(model, schemas.ScriptFinalFile):
            rep.violations += invariants.check_script_final(model, cfg=cfg)
    return rep


def _cmd_validate(args: argparse.Namespace) -> int:
    cfg = load_cfg(args)
    path = Path(args.file)
    with open_run(args, "validate", cfg, inputs=[path]) as rc:
        with rc.stage("io.validate", n_items=1):
            rep = validate_file(path, asr_seconds=args.asr_seconds, cfg=cfg)
            print(f"파일: {path}")
            print(f"schema: {rep.schema}")
            if rep.ok:
                print("결과: 통과")
            else:
                print(f"결과: 위반 {len(rep.violations)}건")
                for v in rep.violations:
                    print(f"  - {v}")
                    rc.warn("VALIDATE_VIOLATION", v)
            rc.write_output("validate_result.json", {"path": str(path), "schema": rep.schema,
                                                     "ok": rep.ok, "violations": rep.violations})
        return 0 if rep.ok else 1


def register(subparsers) -> None:
    p = subparsers.add_parser("validate", help="스키마·불변식 검증 결과 출력")
    p.add_argument("--file", required=True, help="검증할 JSON/JSONL 파일")
    p.add_argument("--asr-seconds", action="store_true",
                   help="01_asr.json 의 시각이 초 단위 실수일 때 ms 정수로 변환해서 검증")
    add_common_args(p)
    p.set_defaults(func=_cmd_validate)
