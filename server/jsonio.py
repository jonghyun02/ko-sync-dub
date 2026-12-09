"""서버와 worker 가 같이 쓰는 JSON 파일 읽기·쓰기.

Windows 에서는 다른 쪽이 파일을 열어 둔 순간 os.replace 가 PermissionError(WinError 5)를 낸다.
진행 파일은 1.5초마다 읽히므로 짧게 다시 시도한다.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path


def write_json_atomic(path: Path, data: dict) -> None:
    # 같은 프로세스의 두 스레드가 같은 파일을 동시에 써도 임시 파일이 겹치지 않게
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    for _ in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, path)


def read_json(path: Path) -> dict | None:
    for _ in range(10):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except FileNotFoundError:
            return None
        except (json.JSONDecodeError, PermissionError):
            time.sleep(0.05)
    return None
