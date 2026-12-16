"""서버와 worker 가 같이 쓰는 JSON 파일 읽기·쓰기.

Windows 에서는 다른 쪽이 파일을 열어 둔 순간 os.replace 가 PermissionError(WinError 5)를 냅니다.
진행 파일은 1.5초마다 읽히므로 짧게 다시 시도합니다.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path


def replace_file_retry(src: Path, dst: Path, attempts: int = 40, delay: float = 0.05) -> None:
    """Windows 에서 다른 쪽이 파일을 잠깐 열어 둔 동안 os.replace 를 짧게 재시도합니다."""
    for _ in range(max(1, attempts)):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(src, dst)


def write_json_atomic(path: Path, data: dict) -> None:
    # 같은 프로세스의 두 스레드가 같은 파일을 동시에 써도 임시 파일이 겹치지 않게
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
        replace_file_retry(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_json(path: Path) -> dict | None:
    decode_errors = 0
    for _ in range(10):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except FileNotFoundError:
            return None
        except PermissionError:
            time.sleep(0.05)
        except (json.JSONDecodeError, UnicodeDecodeError):
            decode_errors += 1
            if decode_errors >= 2:
                return None
            time.sleep(0.05)
        except OSError:
            return None
    return None
