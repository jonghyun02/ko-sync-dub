"""더빙 서버에 요청을 보낸 쪽 검사. 이 서버는 같은 PC 의 크롬 확장만 부른다.

- 도커 컨테이너(DUBAPP_CONTAINER=1): compose.yaml 이 포트를 호스트의 127.0.0.1 에만 열고, 호스트에서 온 요청은
  도커 게이트웨이 주소로 들어온다. 그래서 '도커 망 안에서 왔는지'를 본다(docker_client_ok).
- 도커 없이 직접 켬: 127.0.0.1 에서만 들으므로 이 PC 자신(루프백)만 받는다.
"""

from __future__ import annotations

import ipaddress
import struct
import threading
import time


def norm_ip(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """'::ffff:172.18.0.1'(듀얼 스택 소켓이 IPv4 를 보여 주는 꼴)은 IPv4 로 바꾼다."""
    try:
        ip = ipaddress.ip_address(text.split("%")[0])
    except ValueError:
        return None
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip


def parse_route_table(text: str) -> list:
    """/proc/net/route 내용 → 직접 붙어 있는 IPv4 망 대역들(기본 경로 0.0.0.0/0 은 뺀다)."""
    nets = []
    for line in text.splitlines()[1:]:
        c = line.split()
        if len(c) < 8:
            continue
        try:
            dest, gateway, flags, mask = int(c[1], 16), int(c[2], 16), int(c[3], 16), int(c[7], 16)
        except ValueError:
            continue
        if mask == 0 or gateway != 0 or (flags & 1) == 0:
            continue  # 기본 경로·게이트웨이 경유 정적 경로·비활성 경로는 제외하고 직접 연결된 망만 허용
        # 이 표의 16진수는 리눅스 호스트 바이트 순서라 네이티브 엔디안("=I")으로 풀어야 192.168.0.0 꼴이 된다
        try:
            addr = ipaddress.IPv4Address(struct.pack("=I", dest))
            netmask = ipaddress.IPv4Address(struct.pack("=I", mask))
            nets.append(ipaddress.ip_network(f"{addr}/{netmask}", strict=False))
        except (ValueError, struct.error):
            continue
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
    호스트에서 온 요청은 도커 게이트웨이 주소로 보이는데, 이 컨테이너가 붙은 도커 망 대역 안이다.
    표시가 없으면(docker run -p 8765:8765 처럼 compose 없이 켬) 컨테이너 안(127.0.0.1)에서 온 것만 받는다.
    리눅스 도커에서 바깥 기기가 보낸 요청은 원래 주소가 남아 있으므로 표시가 있어도 도커 망 밖 주소는 막힌다.
    """
    ip = norm_ip(addr)
    if ip is None:
        return False, "보낸 주소를 알 수 없습니다."
    if ip.is_loopback:
        return True, ""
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


class LocalGate:
    """도커 없이 직접 켰을 때: 이 PC 자신만."""

    def client_ok(self, addr: str) -> tuple[bool, str]:
        ip = norm_ip(addr)
        if ip is not None and ip.is_loopback:
            return True, ""
        return False, "이 PC 에서 온 요청만 받습니다."
