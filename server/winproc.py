"""worker 와 얼굴 전처리 프로세스 다루기(Windows, 그리고 도커 컨테이너 안의 리눅스).

프로세스 번호(pid)는 금방 다시 쓰이므로 번호만 믿고 종료하면 엉뚱한 프로세스를 죽일 수 있다.
worker 는 owner.json 에 pid 와 프로세스 생성 시각을 적고, 서버는 둘 다 같을 때만 같은 worker 로 본다.
리눅스에서는 /proc/<pid>/stat 의 시작 시각을 같은 뜻으로 쓰고, 프로세스 나무는 프로세스 그룹째 끈다
(그래서 끌 대상은 new_group_kwargs() 로 따로 그룹을 만들어 띄운다).
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

from jsonio import read_json, write_json_atomic

WINDOWS = os.name == "nt"
OWNER_FILE = "owner.json"

if WINDOWS:
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    _k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259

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

else:

    def _boot_id() -> int:
        """이번 부팅의 번호(/proc/sys/kernel/random/boot_id 앞 32비트). 다시 켜면 바뀐다."""
        try:
            with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as f:
                return int(f.read().strip().replace("-", "")[:8], 16)
        except (OSError, ValueError):
            return 0

    _BOOT_ID = _boot_id()

    def process_start_time(pid: int) -> int | None:
        """살아 있는 프로세스의 시작 시각. 없거나 끝났으면 None.

        /proc stat 의 시작 틱은 부팅 뒤부터 세므로, 다시 켠 뒤(도커 VM 재시작) 볼륨에 남은 owner.json 의
        pid·틱과 우연히 겹치지 않게 부팅 번호를 앞에 붙인다(btime 은 시계 보정 때 1초씩 흔들려 쓰지 않음).
        """
        try:
            with open(f"/proc/{int(pid)}/stat", "rb") as f:
                ticks = parse_proc_stat(f.read())
        except (OSError, ValueError):
            return None
        return None if ticks is None else (_BOOT_ID << 40) | ticks


def parse_proc_stat(stat: bytes) -> int | None:
    """/proc/<pid>/stat 내용에서 시작 틱(22번째 칸). 끝났는데 부모가 아직 거두지 않은(좀비) 프로세스면 None."""
    # 2번째 칸(실행 파일 이름)에 공백·괄호가 들어갈 수 있어 마지막 ')' 뒤부터 센다. fields[0] 이 3번째 칸(상태)
    rp = stat.rfind(b")")
    if rp < 0:
        return None
    fields = stat[rp + 2:].split()
    if len(fields) < 20 or fields[0] in (b"Z", b"X", b"x"):
        return None
    return int(fields[19])


def new_group_kwargs() -> dict:
    """하위 프로세스를 따로 프로세스 그룹으로 띄우는 Popen 인자(리눅스). kill_tree 가 그 그룹째 끈다."""
    return {} if WINDOWS else {"start_new_session": True}


def kill_tree(pid: int) -> None:
    """pid 와 그 아래 프로세스를 끈다. 리눅스는 new_group_kwargs() 로 띄운 그룹(그룹 번호 = pid) 전체를 끈다."""
    pid = int(pid)
    if pid <= 1:
        return  # 0 은 자기 그룹, 1 은 PID 1(tini) 그룹을 가리키게 된다
    if WINDOWS:
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, timeout=10)
        except (subprocess.TimeoutExpired, OSError):
            pass
        return
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        # 그룹이 이미 없으면 다 끝난 것. 여기서 pid 하나만 다시 끄지 않는다(그 사이 다른 프로세스가 번호를 받았을 수 있음)
        pass


_DETACHED_PROCESS = 0x00000008
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000
_CREATE_NO_WINDOW = 0x08000000


def spawn_detached(cmd: list[str], log_path: Path, env: dict) -> subprocess.Popen:
    """실행기·서버와 따로 사는 하위 프로세스(얼굴 전처리). 출력은 log_path 에 덧붙인다.
    리눅스(컨테이너)는 새 세션으로 띄워 kill_tree 가 그룹째 끄고, 윈도는 창 없이 작업 개체 밖으로 띄운다."""
    log = open(log_path, "ab")
    try:
        common = dict(stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, close_fds=True)
        if not WINDOWS:
            return subprocess.Popen(cmd, **common, **new_group_kwargs())
        flags = _DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW
        try:
            return subprocess.Popen(cmd, **common, creationflags=flags | _CREATE_BREAKAWAY_FROM_JOB)
        except OSError:  # 부모가 작업 개체 밖으로 나가는 것을 막아 두었으면 그냥 띄운다
            return subprocess.Popen(cmd, **common, creationflags=flags)
    finally:
        log.close()


def gpu_used_mib() -> int | None:
    """그래픽카드에서 지금 쓰는 메모리(MiB). nvidia-smi 가 없거나 실패하면 None."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def write_owner(job_dir: Path, lipsync: bool) -> None:
    pid = os.getpid()
    write_json_atomic(job_dir / OWNER_FILE, {"pid": pid, "start": process_start_time(pid),
                                            "lipsync": lipsync, "since": time.time()})


def clear_owner(job_dir: Path) -> None:
    d = read_json(job_dir / OWNER_FILE)
    if d and d.get("pid") == os.getpid():
        p = job_dir / OWNER_FILE
        for _ in range(5):
            try:
                p.unlink(missing_ok=True)
                return
            except PermissionError:
                time.sleep(0.05)
            except OSError:
                return


def live_owner(job_dir: Path) -> dict | None:
    """이 작업 폴더를 쥐고 있는 살아 있는 worker 의 owner 정보. 없으면 None."""
    d = read_json(job_dir / OWNER_FILE)
    if not d or d.get("start") is None:
        return None
    pid = d.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 1:
        return None
    if process_start_time(pid) != d["start"]:
        return None  # 끝났거나, 같은 번호를 다른 프로세스가 받음
    return d
