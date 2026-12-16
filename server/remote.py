"""Tailscale 로 다른 기기(노트북)에서 이 PC 의 더빙 서버를 쓰게 하는 부분.

이 PC 에 Tailscale 이 깔려 있으면 server.py 는 모든 주소에서 듣고(그래야 Tailscale 주소로 들어온 요청을 받는다),
요청마다 여기서 두 가지를 본다.

1. 보낸 기기: 이 PC 자신(127.0.0.1, 이 PC 의 Tailscale 주소)이거나, 이 PC 와 **같은 Tailscale 계정**으로 로그인한 기기만.
   같은 집 공유기의 다른 기기(192.168.x.x)나 tailnet 에 공유받아 들어온 남의 기기는 막는다.
2. Host 머리글: 127.0.0.1·localhost 와 이 PC 의 Tailscale 이름·주소만. 다른 사이트가 자기 도메인을 이 PC 주소로
   풀리게 해서(DNS 리바인딩) 브라우저로 몰래 부르는 것을 막는다.

기기·계정 정보는 `tailscale status --json` 으로 얻고, 모르는 주소나 이름이 오면 다시 읽는다(5초에 한 번까지).
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

TS_V4 = ipaddress.ip_network("100.64.0.0/10")
TS_V6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")
_EXE_CANDIDATES = (r"C:\Program Files\Tailscale\tailscale.exe", r"C:\Program Files (x86)\Tailscale\tailscale.exe")


def tailscale_exe() -> str | None:
    found = shutil.which("tailscale")
    if found:
        return found
    return next((p for p in _EXE_CANDIDATES if Path(p).is_file()), None)


def norm_ip(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """'::ffff:100.1.2.3'(듀얼 스택 소켓이 IPv4 를 보여 주는 꼴)은 IPv4 로 바꾼다."""
    try:
        ip = ipaddress.ip_address(text.split("%")[0])
    except ValueError:
        return None
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip


def split_host(host: str) -> tuple[str, int | None]:
    """Host 머리글 → (소문자 이름, 포트). '[fd7a::1]:8765' 같은 IPv6 도."""
    host = host.strip().lower()
    if host.startswith("["):
        name, _, rest = host[1:].partition("]")
        port = rest[1:] if rest.startswith(":") else ""
    else:
        name, _, port = host.rpartition(":") if host.count(":") == 1 else (host, "", "")
    if not port:
        return name, None
    # int() 는 '8_765', ' 8765', '+8765' 도 받으므로 숫자만
    return name, int(port) if re.fullmatch(r"[0-9]{1,5}", port) else -1


def tailnet_ip_host(host: str, port: int) -> bool:
    """Host 가 Tailscale 대역의 '숫자 주소:포트' 인지(일반 도커판에서 tailscale serve --tcp 로 부를 때).

    컨테이너 안에서는 이 PC 의 Tailscale 주소를 알 수 없어 대역만 본다. DNS 리바인딩은 도메인 이름으로 오므로
    숫자 주소만 받으면 막힌다.
    """
    name, p = split_host(host)
    ip = norm_ip(name)
    return p == port and ip is not None and (ip in TS_V4 or ip in TS_V6)


def in_tailnet_or_local(addr: str) -> bool:
    """이 PC 자신이거나 Tailscale 대역 주소인지(계정 검사 전, 연결을 받자마자 거르는 가벼운 검사)."""
    ip = norm_ip(addr)
    return ip is not None and (ip.is_loopback or ip in TS_V4 or ip in TS_V6)


class _UnixHTTPConnection(http.client.HTTPConnection):
    """유닉스 도메인 소켓으로 tailscaled LocalAPI 에 HTTP 요청을 보내는 연결."""

    def __init__(self, socket_path: str, timeout: float = 10.0) -> None:
        super().__init__("local-tailscaled.sock", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        if not hasattr(socket, "AF_UNIX"):
            raise OSError("이 운영체제는 유닉스 도메인 소켓(AF_UNIX)을 지원하지 않습니다.")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


def read_localapi_status(socket_path: str, timeout: float = 10.0) -> dict:
    """tailscaled LocalAPI 유닉스 소켓(/localapi/v0/status)에서 `tailscale status --json` 과 같은 JSON 을 읽는다."""
    conn = _UnixHTTPConnection(socket_path, timeout=timeout)
    try:
        conn.request("GET", "/localapi/v0/status", headers={"Host": "local-tailscaled.sock"})
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"LocalAPI HTTP {resp.status}: {body.decode('utf-8', errors='replace')[:200]}")
        data = json.loads(body.decode("utf-8", errors="replace") or "{}")
        return data if isinstance(data, dict) else {}
    finally:
        conn.close()


def parse_route_table(text: str) -> list:
    """/proc/net/route 내용 → 직접 붙어 있는 도커 IPv4 망 대역들(기본 경로·Tailscale 인터페이스/대역은 제외)."""
    nets = []
    for line in text.splitlines()[1:]:
        c = line.split()
        if len(c) < 8:
            continue
        if c[0].startswith("tailscale"):
            continue
        try:
            dest, gateway, flags, mask = int(c[1], 16), int(c[2], 16), int(c[3], 16), int(c[7], 16)
        except ValueError:
            continue
        if mask == 0 or gateway != 0 or (flags & 1) == 0:
            continue  # 기본 경로·게이트웨이 경유 정적 경로·비활성 경로는 제외하고 직접 연결된 망만 허용
        # 이 표의 16진수는 리눅스 호스트 바이트 순서(x86 은 작은 끝)라 그 순서로 풀어야 192.168.0.0 꼴이 된다
        addr = ipaddress.IPv4Address(struct.pack("<I", dest))
        netmask = ipaddress.IPv4Address(struct.pack("<I", mask))
        net = ipaddress.ip_network(f"{addr}/{netmask}", strict=False)
        if net.subnet_of(TS_V4):
            continue  # Tailscale 대역은 반드시 Tailnet 계정 검사를 거치게 한다
        nets.append(net)
    return nets


def own_networks() -> list:
    try:
        with open("/proc/net/route", encoding="ascii") as f:
            return parse_route_table(f.read())
    except OSError:
        return []


def docker_client_ok(addr: str, loopback_published: bool, nets: list) -> tuple[bool, str]:
    """도커 컨테이너 안에서 보낸 쪽 검사.

    compose.yaml 은 포트를 호스트의 127.0.0.1 에만 열고 그 표시로 DUBAPP_LOOPBACK_PUBLISHED=1 을 준다.
    호스트에서 온 요청은 도커 게이트웨이 주소로 보이는데, 이 컨테이너가 붙은 도커 망 대역 안이다. 표시가 없으면(docker run -p 8765:8765 처럼 compose 없이 켬)
    컨테이너 안(127.0.0.1)에서 온 것만 받는다. 리눅스 도커에서 바깥 기기가 보낸 요청은 원래 주소가
    남아 있으므로 표시가 있어도 도커 망 밖 주소는 막힌다.
    """
    ip = norm_ip(addr)
    if ip is None:
        return False, "보낸 주소를 알 수 없습니다."
    if ip.is_loopback:
        return True, ""
    if ip in TS_V4 or ip in TS_V6:
        return False, "Tailscale 주소는 도커 망 검사가 아니라 Tailscale 계정 검사를 거쳐야 합니다."
    if not loopback_published:
        return False, ("docker compose 로 켜 주세요. 포트가 호스트의 127.0.0.1 에만 열렸다는 표시"
                       "(DUBAPP_LOOPBACK_PUBLISHED=1)가 없어서 컨테이너 밖에서 온 요청은 받지 않습니다.")
    if any(ip in n for n in nets):
        return True, ""
    return False, f"도커 망 밖({ip})에서 온 요청은 받지 않습니다."


class DockerGate:
    _ROUTE_TTL_S = 30.0
    _MAX_WARNED = 256

    def __init__(self, loopback_published: bool) -> None:
        self.loopback_published = loopback_published
        self._lock = threading.Lock()
        self._warned: set[str] = set()
        self._nets: list = []
        self._nets_loaded = False
        self._nets_at: float = 0.0

    def _networks(self) -> list:
        now = time.monotonic()
        with self._lock:
            if not self._nets_loaded or now - self._nets_at > self._ROUTE_TTL_S:
                self._nets = own_networks()
                self._nets_loaded = True
                self._nets_at = now
            return list(self._nets)

    def client_ok(self, addr: str) -> tuple[bool, str]:
        ok, why = docker_client_ok(addr, self.loopback_published, self._networks())
        if not ok:
            log_it = False
            with self._lock:
                if addr not in self._warned:
                    if len(self._warned) >= self._MAX_WARNED:
                        self._warned.clear()
                    self._warned.add(addr)
                    log_it = True
            if log_it:
                print(f"[도커 막음] {addr}: {why}", flush=True)
        return ok, why


class Tailnet:
    def __init__(self, port: int, socket_path: str = "") -> None:
        self.port = port
        self.socket_path = (socket_path or "").strip()
        self.exe = None if self.socket_path else tailscale_exe()
        self._lock = threading.Lock()          # 아래 값들
        self._refresh_lock = threading.Lock()  # tailscale 을 한 번에 하나만 부르게
        self.running = False
        self.login = ""                        # 이 PC 의 Tailscale 계정
        self.self_ips: set[str] = set()
        self.names: set[str] = set()           # 이 PC 의 Tailscale 이름(짧은 이름, 전체 이름, 기기 이름)
        self.dns_name = ""                     # 전체 MagicDNS 이름(예: desktop.tail1234.ts.net)
        self.peers: dict[str, dict] = {}       # 주소 → {"name", "login", "same_user"}
        self.checked = 0.0
        self.error = ""
        self._warned: set[str] = set()
        self.on_change = None                  # 연결됨/끊김이 바뀌면 부름(서버 창에 안내를 다시 찍음)
        self._fails = 0                        # tailscale status 가 잇따라 실패한 횟수

    def available(self) -> bool:
        return bool(self.socket_path or self.exe)

    def _fetch_status(self) -> dict:
        if self.socket_path:
            return read_localapi_status(self.socket_path, timeout=10.0)
        assert self.exe is not None
        p = subprocess.run([self.exe, "status", "--json"], capture_output=True, timeout=10)
        return json.loads(p.stdout.decode("utf-8", errors="replace") or "{}")

    # ------------------------------------------------ 상태 읽기
    def refresh(self, min_gap: float = 5.0) -> None:
        if not self.available():
            return
        with self._refresh_lock:
            if time.time() - self.checked < min_gap:
                return
            self.checked = time.time()
            names, self_ips, peers, dns, login = set(), set(), {}, "", ""
            try:
                st = self._fetch_status()
                me = st.get("Self") or {}
                users = st.get("User") or {}
                uid = me.get("UserID")
                login = (users.get(str(uid)) or {}).get("LoginName", "")
                dns = (me.get("DNSName") or "").rstrip(".").lower()
                if st.get("BackendState") != "Running":
                    error = f"Tailscale 상태: {st.get('BackendState') or '알 수 없음'}"
                elif me.get("Tags"):
                    # 태그된 기기는 UserID 가 사람 계정이 아니라 '태그 기기' 하나라서, 같은 계정 검사가 엉뚱해진다
                    error = "이 기기가 태그된 Tailscale 기기라 원격을 열지 않습니다(사람 계정으로 로그인한 기기여야 함)."
                else:
                    error = ""
                    names = {dns, dns.split(".")[0], (me.get("HostName") or "").lower()} - {""}
                    self_ips = {str(norm_ip(ip)) for ip in me.get("TailscaleIPs") or [] if norm_ip(ip)}
                    for peer in (st.get("Peer") or {}).values():
                        pid = peer.get("UserID")
                        info = {"name": (peer.get("DNSName") or peer.get("HostName") or "").rstrip("."),
                                "login": (users.get(str(pid)) or {}).get("LoginName", ""),
                                "tagged": bool(peer.get("Tags")),
                                "same_user": uid is not None and pid == uid and not peer.get("Tags")}
                        for ip in peer.get("TailscaleIPs") or []:
                            if norm_ip(ip):
                                peers[str(norm_ip(ip))] = info
            except Exception as e:  # noqa: BLE001  Tailscale 이 꺼져 있거나 응답이 이상하면 원격을 닫는다(옛 목록도 버림)
                self._fails += 1
                if self._fails < 2 and self.running:
                    return  # 이미 연결된 상태에서 한 번 늦은 것(GPU 작업으로 바쁠 때 등)만 넘기고 옛 목록을 잠깐 더 쓴다
                error = f"tailscale status 실패: {type(e).__name__}: {e}"
            else:
                self._fails = 0
            running = not error and bool(self_ips)
            if not running:  # 로그인 전·꺼짐·실패: 원격 이름·주소는 하나도 받지 않는다
                names, self_ips, peers = set(), set(), {}
                error = error or "Tailscale 주소가 없습니다."
            with self._lock:
                was = self.running
                self.running, self.error, self.login = running, error, login
                self.self_ips, self.names, self.dns_name, self.peers = self_ips, names, dns, peers
                changed = was != self.running
            if changed and self.on_change:
                self.on_change()

    def start_watch(self, every: float = 60.0) -> None:
        def loop() -> None:
            while True:
                time.sleep(every if self.running else min(every, 5.0))
                self.refresh(min_gap=0)
        threading.Thread(target=loop, daemon=True).start()

    def summary(self) -> dict:
        with self._lock:
            return {"running": self.running, "login": self.login, "name": self.dns_name,
                    "ips": sorted(self.self_ips), "error": self.error}

    # ------------------------------------------------ 검사
    def known_other(self, addr: str) -> bool:
        """이미 아는 다른 계정·태그 기기인지(tailscale 을 부르지 않는 가벼운 검사, 연결을 받자마자 끊을 때)."""
        ip = norm_ip(addr)
        with self._lock:
            peer = self.peers.get(str(ip)) if ip else None
        return bool(peer) and not peer["same_user"]

    def client_ok(self, addr: str) -> tuple[bool, str]:
        """요청을 보낸 기기를 받아도 되는지와, 막을 때 그 까닭."""
        ip = norm_ip(addr)
        if ip is None:
            return False, "알 수 없는 주소"
        if ip.is_loopback:
            return True, ""
        if not (ip in TS_V4 or ip in TS_V6):
            return self._deny(str(ip), "Tailscale 밖의 주소라 받지 않습니다(같은 Tailscale 계정의 기기에서만 쓸 수 있음).")
        for again in (False, True):
            if again:
                self.refresh()
            with self._lock:
                if str(ip) in self.self_ips:
                    return True, ""
                peer = self.peers.get(str(ip))
            if peer and peer["same_user"]:
                return True, ""
            if peer and peer.get("tagged"):
                return self._deny(str(ip), "태그된 Tailscale 기기라 받지 않습니다(사람 계정으로 로그인한 기기에서만 쓸 수 있음).")
            if peer:
                return self._deny(str(ip), f"이 PC 와 다른 Tailscale 계정({peer['login'] or '알 수 없음'})의 기기라 받지 않습니다.")
        return self._deny(str(ip), "이 PC 의 Tailscale 기기 목록에 없는 주소라 받지 않습니다.")

    def _deny(self, ip: str, why: str) -> tuple[bool, str]:
        if ip not in self._warned:
            self._warned.add(ip)
            print(f"[원격 막음] {ip}: {why}", flush=True)
        return False, why

    def host_ok(self, host: str, local_hosts: set[str]) -> bool:
        """Host 머리글이 이 PC 를 가리키는 이름인지."""
        if host.lower() in local_hosts:
            return True
        name, port = split_host(host)
        if port != self.port or not name:
            return False
        ip = norm_ip(name)
        name = str(ip) if ip else name  # IPv6 는 줄여 쓴 꼴이 여러 가지라 맞춰 둔다
        for again in (False, True):
            if again:
                self.refresh()
            with self._lock:
                if name in self.names or name in self.self_ips:
                    return True
        return False
