"""도커 컨테이너(리눅스)에서 도는 부분을 시험합니다. 이미지에는 tests/ 가 없으므로 붙여서 돌립니다.


<실행 방법 정리>
    docker compose run --rm -v ./tests:/app/tests --entrypoint python dub -X utf8 /app/tests/test_platform.py

윈도에서 바로 돌리면 리눅스에서만 되는 시험(LINUX_ONLY)은 건너뜁니다.


<시험하는 것 정리>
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
import config  # noqa: E402,F401  (server/agents 와 pipeline 을 sys.path 에 넣습니다)

import remote  # noqa: E402
import winproc  # noqa: E402
from worker import lock_job_dir  # noqa: E402

LINUX = os.name != "nt"
# 손자 프로세스를 하나 띄우고 둘 다 오래 자는 파이썬(그룹째 꺼지는지 봅니다)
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
    winproc.kill_tree(0)  # 자기 그룹을 끄면 이 시험 프로세스가 죽어서 여기까지 오지 못합니다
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
    # tailscale0(100.64.0.0/10) 경로는 도커 브리지 허용 대역에 들어가면 안 됩니다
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
            assert tn.available()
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

            # 태그된 사이드카 자기 자신은 원격을 열지 않습니다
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
    saved = (srv_mod.SIDECAR, srv_mod.LOOPBACK_PUBLISHED, srv_mod.TAILNET, srv_mod.DOCKER_GATE, remote.own_networks)
    try:
        srv_mod.SIDECAR = True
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
        srv_mod.SIDECAR, srv_mod.LOOPBACK_PUBLISHED, srv_mod.TAILNET, srv_mod.DOCKER_GATE, remote.own_networks = saved


def test_handler_disconnect_log() -> None:
    """응답 전송 중 클라이언트가 연결을 끊으면 트레이스백 대신 한 줄 안내 로그(토큰 마스킹·진행 작업 표시)를 남깁니다."""
    import contextlib
    import io
    import server as srv_mod

    class _FakeRunner:
        def __init__(self, current):
            self._current = current

        def snapshot(self) -> dict:
            return {"current": self._current, "queue": []}

    class _BrokenWfile:
        def write(self, _data: bytes) -> int:
            raise BrokenPipeError(32, "Broken pipe")

    def run_case(current, path: str) -> str:
        h = object.__new__(srv_mod.Handler)
        h.client_address = ("::ffff:100.79.23.10", 58979, 0, 0)
        h.command = "GET"
        h.path = path
        h.wfile = _BrokenWfile()
        h.end_headers = lambda: None
        saved_runner = srv_mod.RUNNER
        srv_mod.RUNNER = _FakeRunner(current)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                h._finish_response(b'{"ok": true}')
        finally:
            srv_mod.RUNNER = saved_runner
        return buf.getvalue()

    out_busy = run_case(["iqm-XEqpayc_0-end", True], "/media/iqm-XEqpayc_0-end/subs.vtt?t=SECRET_TOKEN&dl=1")
    assert "[연결 끊김]" in out_busy and "BrokenPipeError" in out_busy, out_busy
    assert "작업 iqm-XEqpayc_0-end 은(는) 계속 진행 중입니다." in out_busy, out_busy
    assert "SECRET_TOKEN" not in out_busy and "?t=***" in out_busy, out_busy

    out_idle = run_case(None, "/api/jobs/iqm-XEqpayc_0-end/chat?lipsync=1")
    assert "[연결 끊김]" in out_idle and "계속 진행 중입니다." not in out_idle, out_idle


def test_translator_chunking_and_autosplit() -> None:
    """긴 대본 구간 분할, 앞 구간 맥락 이어받기, max_tokens 자동 재분할, 1문장 잘림 오류 유지를 검증합니다."""
    import re
    from pipeline.translate import translator as tr

    segs = [
        {"segment_id": i, "speaker_id": "SPEAKER_00", "target_ko_syllables": 6, "source_en": f"Line number {i}."}
        for i in range(1, 6)
    ]

    # 1) 구간 분할(2+2+1) + 앞 구간 맥락 전달 + 검사단 로그 누적 + 번역/검사 max_tokens 자동 재분할
    seen_translate_prompts: list[str] = []
    chunk_events: list[tuple[int, int]] = []
    truncated_once = {"translate": False, "ced": False}

    def fake_llm(prompt: str, max_tokens: int) -> dict:
        if "# Transcript (" in prompt:
            seen_translate_prompts.append(prompt)
            ids = [int(m) for m in re.findall(r"^\[(\d+)\]\s*\|", prompt, re.M)]
            # 첫 번째 2문장 구간 번역은 일부러 max_tokens 잘림을 유도해 1+1 자동 분할 검증
            if len(ids) == 2 and ids == [1, 2] and not truncated_once["translate"]:
                truncated_once["translate"] = True
                return {"text": "1. Context\n잘린 응답...", "stop_reason": "max_tokens"}
            rows = [{"segment_id": i, "translation_ko": f"{i}번 대사"} for i in ids]
            return {
                "text": "1. Context\n장르: 강연, 화자: 발표자(합쇼체)\n2. Local context\n[1] -\n5. Final\n" + json.dumps(rows, ensure_ascii=False),
                "stop_reason": "end_turn",
            }
        # CED / CETC / fix 판별: 프롬프트 고유 문구로 구분
        if "- NOT:" in prompt:
            return {"text": '[{"segment_id": 3, "label": "NAM", "reason": "이름 오역"}]', "stop_reason": "end_turn"}
        if "Fix only the reported problem" in prompt:
            return {"text": '[{"segment_id": 3, "translation_ko": "고친 삼번 대사"}]', "stop_reason": "end_turn"}
        # CED
        ids = [int(m) for m in re.findall(r"^\[(\d+)\]\s*\|", prompt, re.M)]
        if ids == [3, 4] and not truncated_once["ced"]:
            truncated_once["ced"] = True
            return {"text": "[{", "stop_reason": "max_tokens"}
        if 3 in ids:
            return {"text": '[{"segment_id": 3, "error": "이름 확인"}]', "stop_reason": "end_turn"}
        return {"text": "[]", "stop_reason": "end_turn"}

    out, log = tr.run(
        fake_llm,
        segs,
        lang="en",
        say=lambda _: None,
        max_chunk_segs=2,
        on_chunk=lambda i, n: chunk_events.append((i, n)),
    )
    assert chunk_events == [(1, 3), (2, 3), (3, 3)], chunk_events
    assert log["chunks"] == 3, log["chunks"]
    assert truncated_once["translate"] and truncated_once["ced"], truncated_once
    assert [r["translation_ko"] for r in out] == ["1번 대사", "2번 대사", "고친 삼번 대사", "4번 대사", "5번 대사"]
    assert out[2]["translation_before_revision"] == "3번 대사"
    assert out[2]["cetc"]["label"] == "NAM"
    assert len(log["ced"]) == 1 and len(log["cetc"]) == 1 and log["before_fix"] == {"3": "3번 대사"}
    assert "장르: 강연" in log["context"]
    # 첫 번째 호출에는 앞 구간 맥락 블록이 없고, 뒤 구간 호출에는 포함되어야 합니다
    assert "# Context from earlier part" not in seen_translate_prompts[0]
    assert "# Context from earlier part" in seen_translate_prompts[-1]
    assert "장르: 강연" in seen_translate_prompts[-1]

    # 2) 단일 문장에서는 자동 분할이 불가능하므로 기존대로 TranslateError("잘렸어요") 유지
    for stage_answers in (
        [{"text": "cut", "stop_reason": "max_tokens"}],
        [{"text": '[{"segment_id": 1, "translation_ko": "안녕"}]', "stop_reason": "end_turn"},
         {"text": "[]", "stop_reason": "max_tokens"}],
    ):
        ans = list(stage_answers)
        try:
            tr.run(lambda _p, max_tokens: ans.pop(0), segs[:1], lang="en", say=lambda _: None)
            raise AssertionError("1문장 max_tokens 잘림이 통과됨")
        except tr.TranslateError as e:
            assert "잘렸어요" in str(e), e


def test_viddub_config_and_runner() -> None:
    """VidDub 전용 설정·단순화된 작업 그래프·run_viddub 합성/진행률 기록기를 검증합니다."""
    from pipeline.lipsync import run_viddub as rv

    assert config.VIDDUB_MODE in rv.VALID_MODES
    assert config.VIDDUB_RUNNER.is_file()
    assert not hasattr(config, "latentsync_missing")
    assert isinstance(config.viddub_missing(), list)

    # _ProgressWriter 와 _CompositeWriter(profile·jaw·mouth·raw) 동작 검증
    with tempfile.TemporaryDirectory(prefix="dubapp_viddub_") as td:
        prog_path = Path(td) / "progress.json"
        written: list[list] = []

        class _Sink:
            def write(self, frames) -> None:
                written.append(list(frames))

        pw = rv._ProgressWriter(_Sink(), prog_path, frames_total=4, shots_total=2, mode="profile")
        calls: list[tuple] = []

        def fake_paste(src, gen, lm, rendered=None, *, keep_jaw=False, keep_profile=False):
            calls.append((src, gen, lm, rendered, keep_jaw, keep_profile))
            return f"blend:{gen}"

        cw = rv._CompositeWriter(pw, ["s0", "s1"], ["lm0", "lm1"], "profile", fake_paste, lambda _f: (None,))
        cw.write(["g0", "g1"])
        pw.finish_shot()
        pw.write(["p2", "p3"], synced=False)
        pw.finish_shot()
        pw.flush("done")

        assert calls == [("s0", "g0", "lm0", None, False, True), ("s1", "g1", "lm1", None, False, True)], calls
        assert written == [["blend:g0", "blend:g1"], ["p2", "p3"]], written
        d = json.loads(prog_path.read_text(encoding="utf-8"))
        assert d["phase"] == "done" and d["mode"] == "profile"
        assert d["frames_done"] == 4 and d["frames_synced"] == 2 and d["frames_passthrough"] == 2
        assert d["shots_done"] == 2 and d["shots_total"] == 2


# 프로세스 그룹·/proc·fcntl 을 쓰는 시험
LINUX_ONLY = {test_kill_tree_stops_child_and_grandchild, test_start_time_none_for_finished_process,
              test_lock_job_dir_second_process_blocked}


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = skipped = 0
    for t in tests:
        if not LINUX and t in LINUX_ONLY:
            skipped += 1
            print(f"SKIP {t.__name__} (리눅스 전용)")
            continue
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.1f}s)")
        except Exception:
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"{len(tests) - failed - skipped}/{len(tests)} 통과, 건너뜀 {skipped} ({'리눅스' if LINUX else '윈도'})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
