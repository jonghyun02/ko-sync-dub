"""dubsel CLI 진입점: python -m dubsel.run <명령> [옵션]

하위 패키지의 cli.py 를 자동으로 찾아 register(subparsers) 를 호출합니다.
(주의) `python dubsel/run.py` 로 직접 실행하면 dubsel/io 가 표준 라이브러리 io 를 가립니다. 반드시 -m 으로 실행.
"""
from __future__ import annotations

import argparse
import importlib
import pkgutil
import sys
import traceback

import dubsel
from dubsel.common.cli_common import add_common_args


def discover_and_register(subparsers) -> list[str]:
    """dubsel.<pkg>.cli 모듈을 모두 찾아 register(subparsers) 를 호출. 등록한 패키지 이름을 돌려줍니다."""
    registered = []
    for mod in sorted(pkgutil.iter_modules(dubsel.__path__), key=lambda m: m.name):
        if not mod.ispkg:
            continue
        name = f"dubsel.{mod.name}.cli"
        try:
            m = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name == name:
                continue  # cli.py 가 없는 패키지
            print(f"[경고] {name} 로드 실패(의존 패키지 없음): {e}", file=sys.stderr)
            continue
        except Exception as e:  # 다른 모듈의 오류가 전체 CLI 를 막지 않게 합니다
            print(f"[경고] {name} 로드 실패: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        reg = getattr(m, "register", None)
        if callable(reg):
            reg(subparsers)
            registered.append(mod.name)
    return registered


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m dubsel.run", description="dubsel 파이프라인 CLI")
    sub = parser.add_subparsers(dest="command", metavar="<명령>")
    discover_and_register(sub)
    for p in list(sub.choices.values()):
        add_common_args(p)  # 등록 쪽에서 안 붙였어도 공통 옵션을 보장
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    try:
        rc = args.func(args)
    except NotImplementedError as e:
        print(f"[미구현] {e}", file=sys.stderr)
        return 3
    except Exception as e:
        # RunContext 가 이미 errors/ 에 기록했습니다. 여기서는 사람이 볼 한 줄과 종료 코드만.
        print(f"[오류] {type(e).__name__}: {e}", file=sys.stderr)
        if getattr(args, "log_level", "INFO") == "DEBUG":
            traceback.print_exc()
        return 1
    return int(rc or 0)


if __name__ == "__main__":
    sys.exit(main())
