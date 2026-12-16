"""운영체제마다 다른 부분 시험(윈도와 도커 컨테이너 리눅스 양쪽에서 같은 파일로 돈다).

    python -X utf8 tests/test_platform.py

프로세스 끄기·작업 폴더 잠금·/proc 시작 시각 읽기·도커 컨테이너의 보낸 쪽 검사.
"""

from __future__ import annotations

import ipaddress
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(APP))
import config  # noqa: E402,F401  (server/agents 와 pipeline 을 sys.path 에 넣는다)

import remote  # noqa: E402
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
    p = subprocess.Popen([sys.executable, "-c", GRANDCHILD], stdout=subprocess.PIPE, text=True,
                         **winproc.new_group_kwargs())
    grandchild = int(p.stdout.readline())
    assert winproc.process_start_time(p.pid) is not None
    assert winproc.process_start_time(grandchild) is not None
    winproc.kill_tree(p.pid)
    p.wait(timeout=10)
    assert wait_dead(grandchild), "손자 프로세스가 남음"


def test_kill_tree_ignores_pid_0_and_1() -> None:
    winproc.kill_tree(0)  # 자기 그룹을 끄면 이 시험 프로세스가 죽어서 여기까지 오지 못한다
    winproc.kill_tree(1)


def test_start_time_none_for_finished_process() -> None:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    time.sleep(1.0)  # 끝났지만 아직 거두지 않음(리눅스는 좀비 상태)
    assert winproc.process_start_time(p.pid) is None
    p.wait()
    assert winproc.process_start_time(os.getpid()) is not None


def test_parse_proc_stat_name_with_spaces_and_parens() -> None:
    rest = " ".join(["S"] + [str(i) for i in range(4, 22)] + ["987654"] + ["0"] * 30)
    assert winproc.parse_proc_stat(f"123 (a) (b c) {rest}".encode()) == 987654
    zombie = rest.replace("S", "Z", 1)
    assert winproc.parse_proc_stat(f"123 (python) {zombie}".encode()) is None
    assert winproc.parse_proc_stat(b"123 (cut") is None


def test_lock_job_dir_second_process_blocked() -> None:
    d = Path(tempfile.mkdtemp(prefix="dubapp_lock_"))
    held = lock_job_dir(d)
    assert held is not None
    code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
            "from worker import lock_job_dir; print(lock_job_dir(Path(sys.argv[2])) is None)")
    r = subprocess.run([sys.executable, "-c", code, str(APP), str(d)], capture_output=True, text=True, timeout=120)
    assert r.stdout.strip() == "True", (r.stdout, r.stderr[-500:])
    held.close()
    r = subprocess.run([sys.executable, "-c", code, str(APP), str(d)], capture_output=True, text=True, timeout=120)
    assert r.stdout.strip() == "False", "잠금을 놓은 뒤에도 못 잡음"


ROUTE = """Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT
eth0\t00000000\t010012AC\t0003\t0\t0\t0\t00000000\t0\t0\t0
eth0\t000012AC\t00000000\t0001\t0\t0\t0\t0000FFFF\t0\t0\t0
tailscale0\t00004064\t00000000\t0001\t0\t0\t0\t0000C0FF\t0\t0\t0
"""


def test_parse_route_table() -> None:
    # tailscale0(100.64.0.0/10) 경로는 도커 브리지 허용 대역에 들어가면 안 된다
    assert remote.parse_route_table(ROUTE) == [ipaddress.ip_network("172.18.0.0/16")]


def test_docker_client_check() -> None:
    nets = remote.parse_route_table(ROUTE)
    ok = remote.docker_client_ok
    assert ok("127.0.0.1", False, nets)[0]  # 컨테이너 안(healthcheck, docker exec)은 언제나
    assert not ok("172.18.0.1", False, nets)[0]  # compose 표시 없이 켜면 밖에서 온 것은 거절
    assert ok("172.18.0.1", True, nets)[0]  # 호스트에서 온 요청(도커 게이트웨이)
    assert not ok("192.168.0.23", True, nets)[0]  # 같은 공유기의 다른 기기(리눅스 도커는 원래 주소가 남음)
    assert not ok("100.79.23.10", True, [*nets, ipaddress.ip_network("100.64.0.0/10")])[0]  # Tailscale IP 는 도커 게이트에서 항상 거절
    assert not ok("garbage", True, nets)[0]


def test_tailnet_localapi_unix_socket() -> None:
    """유닉스 도메인 소켓 LocalAPI(/localapi/v0/status)로 계정·태그·Host 검사를 수행하는지 검증."""
    if not hasattr(socket, "AF_UNIX"):
        return
    status_payload = {
        "BackendState": "Running",
        "Self": {
            "UserID": 1001,
            "HostName": "ko-sync-dub",
            "DNSName": "ko-sync-dub.tailfacc9c.ts.net.",
            "TailscaleIPs": ["100.100.1.5", "fd7a:115c:a1e0::5"],
        },
        "User": {
            "1001": {"LoginName": "me@example.com"},
            "2002": {"LoginName": "other@example.com"},
        },
        "Peer": {
            "p1": {"UserID": 1001, "HostName": "my-laptop", "DNSName": "my-laptop.tailfacc9c.ts.net.",
                   "TailscaleIPs": ["100.79.23.10"]},
            "p2": {"UserID": 2002, "HostName": "other-pc", "DNSName": "other-pc.tailfacc9c.ts.net.",
                   "TailscaleIPs": ["100.99.0.1"]},
            "p3": {"UserID": 1001, "HostName": "tagged-box", "Tags": ["tag:ci"],
                   "TailscaleIPs": ["100.99.0.2"]},
        },
    }
    seen_req: list[str] = []
    d = Path(tempfile.mkdtemp(prefix="dubapp_ts_"))
    sock_path = str(d / "tailscaled.sock")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(sock_path)
        srv.listen(4)
        stop = threading.Event()

        def serve() -> None:
            srv.settimeout(0.2)
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with conn:
                    req = conn.recv(4096).decode("ascii", errors="replace")
                    seen_req.append(req)
                    body = json.dumps(status_payload).encode("utf-8")
                    conn.sendall(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                        + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                        + body
                    )

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        try:
            tn = remote.Tailnet(8765, socket_path=sock_path)
            assert tn.available() and tn.exe is None
            tn.refresh(min_gap=0)
            assert seen_req and "GET /localapi/v0/status " in seen_req[0]
            assert "host: local-tailscaled.sock" in seen_req[0].lower()
            assert tn.running and tn.login == "me@example.com"
            assert tn.client_ok("127.0.0.1")[0]
            assert tn.client_ok("100.100.1.5")[0]
            assert tn.client_ok("100.79.23.10")[0]
            assert not tn.client_ok("100.99.0.1")[0] and tn.known_other("100.99.0.1")
            assert not tn.client_ok("100.99.0.2")[0] and tn.known_other("100.99.0.2")
            assert not tn.client_ok("192.168.0.5")[0]

            local_hosts = {"127.0.0.1:8765", "localhost:8765", "[::1]:8765"}
            assert tn.host_ok("ko-sync-dub.tailfacc9c.ts.net:8765", local_hosts)
            assert tn.host_ok("ko-sync-dub:8765", local_hosts)
            assert tn.host_ok("100.100.1.5:8765", local_hosts)
            assert tn.host_ok("[fd7a:115c:a1e0::5]:8765", local_hosts)
            assert tn.host_ok("127.0.0.1:8765", local_hosts)
            assert not tn.host_ok("evil.example.com:8765", local_hosts)
            assert not tn.host_ok("ko-sync-dub.tailfacc9c.ts.net:9999", local_hosts)

            # 태그된 사이드카 자기 자신은 원격을 열지 않는다
            status_payload["Self"]["Tags"] = ["tag:server"]
            tn.refresh(min_gap=0)
            assert not tn.running and not tn.client_ok("100.79.23.10")[0]
        finally:
            stop.set()
            srv.close()
            t.join(timeout=2)
    finally:
        try:
            Path(sock_path).unlink(missing_ok=True)
            d.rmdir()
        except OSError:
            pass


def test_sidecar_client_allowed() -> None:
    """사이드카 모드에서 Tailscale 대역은 Tailnet 으로만, 호스트 loopback 게이트웨이만 DockerGate 로 통과."""
    import server as srv_mod

    tn = remote.Tailnet(8765, socket_path="/nonexistent/tailscaled.sock")
    tn.running = True
    tn.self_ips = {"100.100.1.5"}
    tn.peers = {
        "100.79.23.10": {"name": "laptop", "login": "me@example.com", "tagged": False, "same_user": True},
        "100.99.0.1": {"name": "other", "login": "other@example.com", "tagged": False, "same_user": False},
    }
    tn.checked = time.time() + 3600  # 테스트 중 소켓 재조회 방지
    saved = (srv_mod.SIDECAR, srv_mod.CONTAINER, srv_mod.LOOPBACK_PUBLISHED, srv_mod.TAILNET, srv_mod.DOCKER_GATE, remote.own_networks)
    try:
        srv_mod.SIDECAR = True
        srv_mod.CONTAINER = True
        srv_mod.LOOPBACK_PUBLISHED = True
        srv_mod.TAILNET = tn
        srv_mod.DOCKER_GATE = remote.DockerGate(True)
        remote.own_networks = lambda: remote.parse_route_table(ROUTE)

        assert srv_mod.client_allowed("127.0.0.1")[0]
        assert srv_mod.client_allowed("100.79.23.10")[0]       # 같은 Tailscale 계정 노트북
        assert not srv_mod.client_allowed("100.99.0.1")[0]     # 다른 Tailscale 계정 차단
        assert srv_mod.client_allowed("172.18.0.1")[0]         # 호스트 127.0.0.1:8765 포워딩
        assert not srv_mod.client_allowed("192.168.0.23")[0]   # 같은 공유기 LAN 차단
    finally:
        srv_mod.SIDECAR, srv_mod.CONTAINER, srv_mod.LOOPBACK_PUBLISHED, srv_mod.TAILNET, srv_mod.DOCKER_GATE, remote.own_networks = saved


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
