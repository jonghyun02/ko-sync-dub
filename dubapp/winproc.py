"""worker 가 살아 있는지 확인하기(Windows).

프로세스 번호(pid)는 금방 다시 쓰이므로 번호만 믿고 종료하면 엉뚱한 프로세스를 죽일 수 있다.
worker 는 owner.json 에 pid 와 프로세스 생성 시각을 적고, 서버는 둘 다 같을 때만 같은 worker 로 본다.
"""

from __future__ import annotations

import ctypes
import os
import time
from ctypes import wintypes
from pathlib import Path

from jsonio import read_json, write_json_atomic

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.OpenProcess.restype = wintypes.HANDLE
_k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
_k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
_k32.CloseHandle.argtypes = [wintypes.HANDLE]

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
STILL_ACTIVE = 259
OWNER_FILE = "owner.json"


def process_start_time(pid: int) -> int | None:
    """살아 있는 프로세스의 생성 시각(FILETIME 정수). 없거나 끝났으면 None."""
    h = _k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h:
        return None
    try:
        code = wintypes.DWORD()
        if not _k32.GetExitCodeProcess(h, ctypes.byref(code)) or code.value != STILL_ACTIVE:
            return None
        t = [wintypes.FILETIME() for _ in range(4)]
        if not _k32.GetProcessTimes(h, *(ctypes.byref(x) for x in t)):
            return None
        return (t[0].dwHighDateTime << 32) | t[0].dwLowDateTime
    finally:
        _k32.CloseHandle(h)


def write_owner(job_dir: Path, lipsync: bool) -> None:
    pid = os.getpid()
    write_json_atomic(job_dir / OWNER_FILE, {"pid": pid, "start": process_start_time(pid),
                                            "lipsync": lipsync, "since": time.time()})


def clear_owner(job_dir: Path) -> None:
    d = read_json(job_dir / OWNER_FILE)
    if d and d.get("pid") == os.getpid():
        (job_dir / OWNER_FILE).unlink(missing_ok=True)


def live_owner(job_dir: Path) -> dict | None:
    """이 작업 폴더를 쥐고 있는 살아 있는 worker 의 owner 정보. 없으면 None."""
    d = read_json(job_dir / OWNER_FILE)
    if not d or not d.get("pid") or d.get("start") is None:
        return None
    if process_start_time(int(d["pid"])) != d["start"]:
        return None  # 끝났거나, 같은 번호를 다른 프로세스가 받음
    return d
