"""운영체제마다 다른 부분 시험(윈도와 도커 컨테이너 리눅스 양쪽에서 같은 파일로 돈다).

    python -X utf8 tests/test_platform.py

프로세스 끄기·작업 폴더 잠금·/proc 시작 시각 읽기·도커 컨테이너의 보낸 쪽 검사.
"""

from __future__ import annotations

import ipaddress
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(APP))
import config  # noqa: E402,F401  (server/agents 와 pipeline 을 sys.path 에 넣는다)

import access  # noqa: E402
import winproc  # noqa: E402
from worker import lock_job_dir  # noqa: E402

LINUX = os.name != "nt"
# 손자 프로세스를 하나 띄우고 둘 다 오래 자는 파이썬(그룹째 꺼지는지 본다)
GRANDCHILD = ("import subprocess, sys, time; "
              "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
              "print(c.pid, flush=True); time.sleep(120)")


def wait_dead(pid: int, limit: float = 10.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < limit:
        if winproc.process_start_time(pid) is None:
            return True
        time.sleep(0.1)
    return False


def test_kill_tree_stops_child_and_grandchild() -> None:
    import threading

    p = subprocess.Popen([sys.executable, "-c", GRANDCHILD], stdout=subprocess.PIPE, text=True,
                         **winproc.new_group_kwargs())
    grandchild: int | None = None
    try:
        line_box: list[str] = []

        def _read_pid() -> None:
            if p.stdout:
                line_box.append(p.stdout.readline())

        rt = threading.Thread(target=_read_pid, daemon=True)
        rt.start()
        rt.join(timeout=15.0)
        assert line_box and line_box[0].strip().isdigit(), f"손자 PID 읽기 타임아웃/실패: {line_box}"
        grandchild = int(line_box[0])
        assert winproc.process_start_time(p.pid) is not None
        assert winproc.process_start_time(grandchild) is not None
        winproc.kill_tree(p.pid)
        p.wait(timeout=10)
        assert wait_dead(grandchild), "손자 프로세스가 남음"
    finally:
        if p.poll() is None:
            winproc.kill_tree(p.pid)
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if grandchild is not None and winproc.process_start_time(grandchild) is not None:
            winproc.kill_tree(grandchild)
        if p.stdout:
            p.stdout.close()


def test_kill_tree_ignores_pid_0_and_1() -> None:
    winproc.kill_tree(0)  # 자기 그룹을 끄면 이 시험 프로세스가 죽어서 여기까지 오지 못한다
    winproc.kill_tree(1)


def test_start_time_none_for_finished_process() -> None:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        # 컨테이너 부하 시 프로세스 종료까지 1초를 넘을 수 있으므로 마감 시간까지 폴링(아직 거두지 않은 좀비 포함)
        assert wait_dead(p.pid, limit=5.0), "종료된 프로세스의 process_start_time 이 None 이 되지 않음"
    finally:
        p.wait(timeout=5)
    assert winproc.process_start_time(os.getpid()) is not None


def test_parse_proc_stat_name_with_spaces_and_parens() -> None:
    rest = " ".join(["S"] + [str(i) for i in range(4, 22)] + ["987654"] + ["0"] * 30)
    assert winproc.parse_proc_stat(f"123 (a) (b c) {rest}".encode()) == 987654
    zombie = rest.replace("S", "Z", 1)
    assert winproc.parse_proc_stat(f"123 (python) {zombie}".encode()) is None
    assert winproc.parse_proc_stat(b"123 (cut") is None


def test_lock_job_dir_second_process_blocked() -> None:
    with tempfile.TemporaryDirectory(prefix="dubapp_lock_") as tmp_dir:
        d = Path(tmp_dir)
        held = lock_job_dir(d)
        assert held is not None
        try:
            code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
                    "from worker import lock_job_dir; print(lock_job_dir(Path(sys.argv[2])) is None)")
            r = subprocess.run([sys.executable, "-c", code, str(APP), str(d)], capture_output=True, text=True, timeout=120)
            assert r.stdout.strip() == "True", (r.stdout, r.stderr[-500:])
        finally:
            held.close()
        r = subprocess.run([sys.executable, "-c", code, str(APP), str(d)], capture_output=True, text=True, timeout=120)
        assert r.stdout.strip() == "False", "잠금을 놓은 뒤에도 못 잡음"


ROUTE = """Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT
eth0\t00000000\t010012AC\t0003\t0\t0\t0\t00000000\t0\t0\t0
eth0\t000012AC\t00000000\t0001\t0\t0\t0\t0000FFFF\t0\t0\t0
eth0\t0000A8C0\t010012AC\t0003\t0\t0\t0\t0000FFFF\t0\t0\t0
eth0\t0000000A\t00000000\t0000\t0\t0\t0\t0000FFFF\t0\t0\t0
"""


def test_parse_route_table() -> None:
    assert access.parse_route_table(ROUTE) == [ipaddress.ip_network("172.18.0.0/16")]


def test_docker_client_check() -> None:
    nets = access.parse_route_table(ROUTE)
    ok = access.docker_client_ok
    assert ok("127.0.0.1", False, nets)[0]  # 컨테이너 안(healthcheck, docker exec)은 언제나
    assert not ok("172.18.0.1", False, nets)[0]  # compose 표시 없이 켜면 밖에서 온 것은 거절
    assert ok("172.18.0.1", True, nets)[0]  # 호스트에서 온 요청(도커 게이트웨이)
    assert not ok("192.168.0.23", True, nets)[0]  # 같은 공유기의 다른 기기(리눅스 도커는 원래 주소가 남음)
    assert not ok("garbage", True, nets)[0]


def test_local_gate() -> None:
    ok = access.LocalGate().client_ok
    assert ok("127.0.0.1")[0] and ok("::1")[0] and ok("::ffff:127.0.0.1")[0]  # 이 PC 자신
    assert not ok("100.101.102.103")[0]  # 다른 기기는 받지 않음
    assert not ok("192.168.0.23")[0] and not ok("garbage")[0]


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.1f}s)")
        except Exception:
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} 통과 ({'리눅스' if LINUX else '윈도'})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
