"""더빙 버튼(크롬 확장)이 부르는 서버입니다.

    docker compose up -d


<누가 서버에 접속할 수 있는가 정리> (시연판 demo/tailscale)
이 PC 의 크롬 확장과, 같은 Tailscale 계정의 노트북에서 부를 수 있습니다. 보낸 기기와 Host 검사는 access.py(도커 망)·
remote.py(Tailscale)와 Handler._allowed 에 있습니다.
- 컨테이너 안에서는 모든 주소에서 듣지만, 바깥으로는 compose 가 호스트의 127.0.0.1 포트로만 엽니다.
- 이 PC 에서 온 요청: 도커 게이트웨이 주소로 보이므로 '도커 망 안에서 왔는지'를 봅니다. compose 가 주는
  DUBAPP_LOOPBACK_PUBLISHED=1 이 없으면 컨테이너 안에서 온 요청만 받습니다.
- 노트북에서 온 요청(compose.tailscale.yaml 로 켰을 때): 같은 Tailscale 계정의 기기만 받습니다. 노트북의 확장은 이 서버의
  Tailscale 이름으로 부릅니다. DUBAPP_REMOTE=0 이면 Tailscale 접속을 받지 않습니다.


<작업을 처리하는 방식 정리>
GPU 가 하나라고 가정하고 작업은 한 번에 하나씩 차례로 돌립니다. 작업 하나가 worker.py 하위 프로세스 하나입니다.
<영상id> 는 유튜브(일반·쇼츠) 11자 id 이고, <id> 는 작업 id(<영상id>_<시작초>-<끝초|end>)입니다.


<이 서버에 보낼 수 있는 요청 정리>
API (POST 는 머리글 X-Dubapp: 1 이 있어야 받습니다. 다른 사이트가 몰래 부르는 것을 막기 위해서입니다)
  GET  /api/health               서버 상태(LLM, 지금 도는 작업, 대기 중인 작업). 실행 루프가 죽었거나 작업 폴더 공간이 모자라면 503
  POST /api/jobs                 {url, start, end, lipsync, force, from} 작업 넣기. force=처음부터 다시, from=그 단계부터 다시
  GET  /api/jobs/<id>?lipsync=1  작업 진행 상태
  POST /api/jobs/<id>/cancel     {lipsync} 작업 취소
  GET  /api/jobs/<id>/chat?lipsync=1   사이드 패널에 보여 줄 대본(보기만)·작업 상태
  GET  /api/videos/<영상id>      이 영상으로 돌린 작업 목록

결과 보기 (?t= 는 서버를 켤 때마다 바뀌는 비밀 값입니다. 맞지 않으면 403 을 돌려줍니다)
  GET  /                         다 만든 더빙 목록(재생 화면으로 가는 링크)
  GET  /extension.zip            이 서버 주소가 미리 들어간 크롬 확장(노트북에 올릴 때)
  GET  /play/<id>/<result.mp4|result_ls.mp4>?t=    재생 화면(작업이 끝나면 확장이 새 탭으로 엽니다). &sub=1 이면 자막을 켭니다
  GET  /media/<id>/<result.mp4|result_ls.mp4>?t=   결과 영상(result_ls = 입모양까지 맞춘 것). Range 지원, &dl=1 이면 파일로 받습니다
  GET  /media/<id>/subs.vtt?t=   한국어 자막(대본으로 만든 WebVTT, 결과 영상 기준 시각)
"""

from __future__ import annotations

import errno
import html
import io
import json
import math
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import zipfile
from urllib.parse import parse_qs, quote, urlparse

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

from config import (  # noqa: E402
    BIND, EXTENSION_DIR, HEALTH_MIN_FREE_MB, TAILSCALE_SOCKET, HOST, JOB_ID_RE, JOBS_DIR, LOOPBACK_PUBLISHED, PORT, PUBLIC_PORT, STAGE_KEYS, SUBS_FILE,
    VIDEO_ID_RE, WORKER_SCRIPT, YTDLP_CMD, job_vid, progress_name, result_name, video_url, viddub_missing)
from jsonio import read_json, write_json_atomic  # noqa: E402
from winproc import kill_tree, live_owner, new_group_kwargs, process_start_time  # noqa: E402
from access import DockerGate  # noqa: E402
from access import TS_V4, TS_V6, norm_ip  # noqa: E402
from remote import Tailnet, in_tailnet_or_local  # noqa: E402
from pages import index_page, page, play_page  # noqa: E402
import chat_log  # noqa: E402
import llm  # noqa: E402

RESULT_FILES = {"result.mp4", "result_ls.mp4"}
# 이 PC 를 가리키는 Host 머리글. 호스트 쪽 포트(PUBLIC_PORT)도 넣습니다
LOCAL_HOSTS = {f"{h}:{p}" for h in ("127.0.0.1", "localhost", "[::1]") for p in {PORT, PUBLIC_PORT}}
if 80 in {PORT, PUBLIC_PORT}:
    LOCAL_HOSTS |= {"127.0.0.1", "localhost", "[::1]"}
EXIT_LOCKED = 3  # worker: 같은 작업 폴더를 다른 worker 가 잡고 있음
# 결과 영상 주소에 붙이는 비밀 값. status JSON 은 다른 사이트가 읽을 수 없으므로,
# 다른 사이트가 <video> 로 "이 영상을 더빙했는지" 떠보지 못합니다. 서버를 켤 때마다 바뀝니다.
MEDIA_TOKEN = secrets.token_urlsafe(16)
GATE = DockerGate(LOOPBACK_PUBLISHED)
SIDECAR = bool(TAILSCALE_SOCKET)  # compose.tailscale.yaml 로 켰는지
# 노트북 접속을 받는지. DUBAPP_REMOTE=0 이면 사이드카로 켜도 Tailnet 을 아예 쓰지 않아(소켓 없음) main 과 같이 이 PC 만 받습니다
REMOTE = SIDECAR and os.environ.get("DUBAPP_REMOTE", "1") != "0"
TAILNET = Tailnet(PORT, socket_path=TAILSCALE_SOCKET if REMOTE else "")
PROXY_HEADERS = (
    "X-Forwarded-For",
    "X-Real-IP",
    "Forwarded",
    "Via",
    "Tailscale-User-Login",
    "Tailscale-Funnel-Request",
)
_LOG_TOKEN_RE = re.compile(r"([?&]t=)[^&\s\"']+")


def client_allowed(addr: str) -> tuple[bool, str]:
    """요청 IP 허용 여부. 노트북 접속을 받을 때는 이 PC 자신·Tailscale 대역을 반드시 Tailnet 계정 검사로만 통과시킵니다."""
    if REMOTE:
        if in_tailnet_or_local(addr):
            return TAILNET.client_ok(addr)
        if LOOPBACK_PUBLISHED:
            return GATE.client_ok(addr)
        return TAILNET.client_ok(addr)
    if SIDECAR:  # 사이드카 망 안인데 노트북 접속을 껐으면 Tailscale 대역은 받지 않습니다
        ip = norm_ip(addr)
        if ip is not None and (ip in TS_V4 or ip in TS_V6):
            return False, "노트북 접속(DUBAPP_REMOTE)이 꺼져 있습니다."
    return GATE.client_ok(addr)


def laptop_base() -> str | None:
    """다른 기기가 이 PC 를 부를 주소(Tailscale 이 연결돼 있을 때만). MagicDNS 이름이 없으면 Tailscale IP."""
    ts = TAILNET.summary()
    name = (ts["name"] or next(iter(ts["ips"]), "")) if ts["running"] else ""
    if not name:
        return None
    return f"http://{f'[{name}]' if ':' in name else name}:{PORT}"


def extension_zip(base: str) -> bytes:
    """확장 폴더를 zip 으로. 노트북이 이 서버를 부른 주소(base)를 기본 서버로 넣고, 그 주소를 부를 권한도 매니페스트에 넣습니다
    (그래서 노트북에서는 압축을 풀어 올리기만 하면 설정 없이 이 PC 로 갑니다)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(EXTENSION_DIR.rglob("*")):
            if not f.is_file() or f.name == "server.json":
                continue
            rel = f.relative_to(EXTENSION_DIR).as_posix()
            data = f.read_bytes()
            if rel == "manifest.json":
                m = json.loads(data.decode("utf-8"))
                perm = f"{base}/*"
                if perm not in m.setdefault("host_permissions", []):
                    m["host_permissions"].append(perm)
                data = json.dumps(m, ensure_ascii=False, indent=2).encode("utf-8")
            z.writestr(f"extension/{rel}", data)
        z.writestr("extension/server.json", json.dumps({"server": base}, ensure_ascii=False))
    return buf.getvalue()


def token_ok(q: dict) -> bool:
    # str 끼리의 compare_digest 는 한글 같은 글자에 TypeError 를 내므로 바이트로 비교
    return secrets.compare_digest((q.get("t") or [""])[0].encode("utf-8"), MEDIA_TOKEN.encode("utf-8"))
# 지금 처리 중인 요청이 쓴 서버 주소(예: http://desktop:8765). 결과 주소를 그 기기가 부른 이름으로 만들어 줍니다.
REQ = threading.local()


def request_base() -> str:
    return getattr(REQ, "base", None) or f"http://{HOST}:{PUBLIC_PORT}"


def youtube_id(url: str) -> str | None:
    try:
        u = urlparse(url.strip())
    except ValueError:
        return None
    host = (u.hostname or "").lower()
    vid = None
    if host in ("youtu.be", "www.youtu.be"):
        vid = u.path.strip("/").split("/")[0]
    elif host == "youtube.com" or host.endswith(".youtube.com"):
        if u.path == "/watch":
            vid = (parse_qs(u.query).get("v") or [None])[0]
        elif u.path.startswith(("/shorts/", "/live/", "/embed/")):
            seg = u.path.split("/")
            vid = seg[2] if len(seg) > 2 else None
    return vid if vid and re.fullmatch(r"[A-Za-z0-9_-]{11}", vid) else None


def orphan_owner(job_dir: Path, lipsync: bool) -> dict | None:
    """서버가 띄우지 않은(서버 재시작 전부터 돌던) 살아 있는 worker. 그 변형(립싱크 켬/끔)일 때만."""
    d = live_owner(job_dir)
    if d is None or bool(d.get("lipsync")) != lipsync:
        return None
    return d


def _parse_bool(val) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off"):
            return False
    return None


def job_id_for(vid: str, start: int, end: int | None) -> str:
    return f"{vid}_{start}-{end if end else 'end'}"


class JobRunner:
    """작업 차례 관리. (job_id, lipsync) 를 한 번에 하나씩 worker 로 돌립니다."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.queue: deque[tuple[str, bool, str | None]] = deque()  # (작업, 립싱크, 시작 단계)
        self.current: tuple[str, bool] | None = None
        self._run_id: int = 0
        self._gen: dict[tuple[str, bool], int] = {}
        self.proc: subprocess.Popen | None = None
        self._proc_start: int | None = None
        self.canceled = False
        self.wake = threading.Event()
        self._stop = threading.Event()
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        self._loop_thread = threading.Thread(target=self._loop, daemon=True)
        self._loop_thread.start()

    def shutdown(self) -> None:
        """서버 종료 시 대기 루프를 멈추고 현재 실행 중인 worker 프로세스 나무를 정리합니다."""
        self._stop.set()
        self.wake.set()
        pid_to_kill: int | None = None
        expected_start: int | None = None
        with self.lock:
            self.queue.clear()
            if self.proc and self.proc.poll() is None:
                pid_to_kill = self.proc.pid
                expected_start = self._proc_start
        if pid_to_kill is not None:
            if expected_start is None or process_start_time(pid_to_kill) == expected_start:
                kill_tree(pid_to_kill)
        if self._loop_thread.is_alive() and threading.current_thread() is not self._loop_thread:
            self._loop_thread.join(timeout=3.0)

    # ------------------------------------------------ 상태
    def _active_status_locked(self, job_id: str, lipsync: bool) -> dict | None:
        """self.lock 을 잡은 상태에서 현재 실행·대기 상태를 판정합니다(취소 직후 재요청 시 queued 우선)."""
        job_dir = JOBS_DIR / job_id
        key = (job_id, lipsync)
        queued = [(q[0], q[1]) for q in self.queue]
        if self.current == key and not self.canceled:
            d = read_json(job_dir / progress_name(lipsync)) or {}
            d["state"] = "running"  # worker 가 막 끝난 참이어도 차례가 정리될 때까지
            return self._decorate(job_id, lipsync, d)
        if key in queued:
            ahead = queued.index(key) + (1 if self.current else 0)
            return self._decorate(job_id, lipsync, {
                "state": "queued", "position": ahead + 1, "percent": 0, "stages": [],
                "detail": "앞 작업이 끝나길 기다리는 중"})
        if self.current == key:  # 취소 처리 중이며 재요청으로 큐에 다시 들어오지 않음
            d = read_json(job_dir / progress_name(lipsync)) or {}
            d["state"] = "canceled"
            d.setdefault("error", "취소했습니다.")
            return self._decorate(job_id, lipsync, d)
        return None

    def status(self, job_id: str, lipsync: bool) -> dict:
        job_dir = JOBS_DIR / job_id
        with self.lock:
            active = self._active_status_locked(job_id, lipsync)
            if active is not None:
                return active
        if (job_dir / result_name(lipsync)).is_file():
            d = read_json(job_dir / progress_name(lipsync)) or {}
            d.update(state="done", percent=100.0, error=None)
            return self._decorate(job_id, lipsync, d)
        d = read_json(job_dir / progress_name(lipsync))
        if not d:
            return self._decorate(job_id, lipsync, {"state": "new", "percent": 0, "stages": []})
        if d.get("state") == "done":  # 결과 파일이 지워진 경우
            d["state"] = "new"
        elif d.get("state") in ("running", "queued"):
            if orphan_owner(job_dir, lipsync):  # 서버가 다시 켜지기 전부터 돌던 worker
                d["state"] = "running"
            else:
                # 락을 푼 직후 _loop 가 시작해 progress 를 썼거나, 고아/빠른 작업이 막 끝나 result/done 을 썼을 수 있습니다
                with self.lock:
                    active = self._active_status_locked(job_id, lipsync)
                    if active is not None:
                        return active
                if (job_dir / result_name(lipsync)).is_file():
                    d2 = read_json(job_dir / progress_name(lipsync)) or {}
                    d2.update(state="done", percent=100.0, error=None)
                    return self._decorate(job_id, lipsync, d2)
                d2 = read_json(job_dir / progress_name(lipsync))
                if d2 and d2.get("state") not in ("running", "queued"):
                    if d2.get("state") == "done":
                        d2["state"] = "new"
                    return self._decorate(job_id, lipsync, d2)
                d.update(state="error", error="작업이 중간에 멈췄습니다(서버가 다시 켜졌거나 실행기가 꺼짐). 다시 시도하면 끝난 단계는 건너뜁니다.")
        return self._decorate(job_id, lipsync, d)

    def _decorate(self, job_id: str, lipsync: bool, d: dict) -> dict:
        d["job_id"] = job_id
        d["lipsync"] = lipsync
        job = read_json(JOBS_DIR / job_id / "job.json") or {}
        st = read_json(JOBS_DIR / job_id / "state.json") or {}
        d["title"] = st.get("title", "")
        warns = st.get("warnings")
        d["warnings"] = [str(v) for v in warns.values() if v] if isinstance(warns, dict) else []
        d["start"] = job.get("start", 0)
        d["end"] = job.get("end")
        if d.get("state") == "done":
            name = result_name(lipsync)
            base = request_base()
            d["result_url"] = f"{base}/media/{job_id}/{name}?t={MEDIA_TOKEN}"
            d["play_url"] = f"{base}/play/{job_id}/{name}?t={MEDIA_TOKEN}"
            try:  # 이 결과가 만들어진 때: 확장이 '끝나면 새 탭으로 열기'를 한 결과에 한 번만 하려고 씁니다
                d["finished"] = int((JOBS_DIR / job_id / name).stat().st_mtime)
            except OSError:
                d["finished"] = 0
        d.pop("pid", None)
        return d

    # ------------------------------------------------ 요청
    def submit(self, body: dict) -> tuple[int, dict]:
        vid = youtube_id(str(body.get("url", "")))
        if not vid:
            return 400, {"error": "유튜브(쇼츠 포함) 주소가 아닙니다."}
        raw_start = body.get("start")
        raw_end = body.get("end")
        if isinstance(raw_start, bool) or isinstance(raw_end, bool):
            return 400, {"error": "구간 값이 숫자가 아닙니다."}
        try:
            sf = 0.0 if raw_start in (None, "") else float(raw_start)
            ef = float(raw_end) if raw_end not in (None, "") else None
            if not math.isfinite(sf) or (ef is not None and not math.isfinite(ef)):
                raise ValueError("non-finite")
            if sf < 0:
                return 400, {"error": "시작 시각은 0 이상이어야 합니다."}
            if ef is not None and ef <= 0:
                return 400, {"error": "끝 시각은 0보다 커야 합니다."}
            start = int(sf)
            end = int(ef) if ef is not None else None
        except (TypeError, ValueError, OverflowError):
            return 400, {"error": "구간 값이 숫자가 아닙니다."}
        max_sec = 86400 * 7
        if start > max_sec or (end is not None and end > max_sec):
            return 400, {"error": "구간 값이 허용 범위를 넘었습니다."}
        if end is not None and end <= start:
            return 400, {"error": "구간 끝이 시작보다 앞입니다."}
        lipsync_val = _parse_bool(body.get("lipsync", True))
        if lipsync_val is None:
            return 400, {"error": "lipsync 값이 불리언이 아닙니다."}
        lipsync = lipsync_val
        from_stage = body.get("from")
        if from_stage is not None and from_stage not in STAGE_KEYS:
            return 400, {"error": f"알 수 없는 단계: {from_stage}"}
        force_val = _parse_bool(body.get("force", False))
        if force_val is None:
            return 400, {"error": "force 값이 불리언이 아닙니다."}
        force = force_val or from_stage is not None
        job_id = job_id_for(vid, start, end)
        job_dir = JOBS_DIR / job_id
        res_path = job_dir / result_name(lipsync)
        if not force and (res_path.is_file() or (job_dir / result_name(not lipsync)).is_file()):
            # 결과 영상이 있어도 지금 화자 설정(화자 분리 켬/끔·모델 판·규칙 판)으로 만든 것이 아니거나 상태 파일이
            # 없거나 깨졌으면 그대로 돌려주지 않고 다시 만듭니다
            from config import diar_restart_from, diar_stale

            old_st = read_json(job_dir / "state.json") or {}
            if diar_stale(old_st):
                force, from_stage = True, diar_restart_from(old_st)

        # force 재실행 시 파일이 재생 중이면 락 밖에서 0.1초씩 쉬되, 실제 unlink 와 큐 등록은 반드시 락 안에서 원자적으로 수행합니다
        for attempt in range(11):
            retry_sleep = False
            with self.lock:  # 상태 판정·파일 삭제·차례 넣기를 한 번에(두 번 눌러도 한 번만, 중간 끼어들기 차단)
                st = self.status(job_id, lipsync)
                if st["state"] in ("running", "queued"):
                    return 200, st
                if st["state"] == "done" and not force:
                    return 200, st
                if force and self.job_in_use(job_id):
                    return 409, {"error": "같은 구간의 이전 작업이 아직 돌고 있습니다. 끝난 뒤 다시 시도하세요."}
                job_dir.mkdir(parents=True, exist_ok=True)
                if force:
                    from_stage = from_stage or "download"
                    if res_path.is_file():
                        try:
                            res_path.unlink(missing_ok=True)
                        except PermissionError:
                            if attempt < 10:
                                retry_sleep = True
                            else:
                                return 409, {"error": "결과 영상이 재생 중이라 바꿀 수 없습니다. 재생 화면을 닫고 다시 시도하세요."}
                if not retry_sleep:
                    # 다른 쪽(립싱크 켬/끔) 결과 정리는 worker 가 실제로 그 단계를 다시 돌릴 때 합니다
                    job = read_json(job_dir / "job.json") or {}
                    job.update(url=video_url(vid), video_id=vid, start=start, end=end)
                    job.setdefault("created", time.time())
                    write_json_atomic(job_dir / "job.json", job)
                    key = (job_id, lipsync)
                    self._gen[key] = self._gen.get(key, 0) + 1
                    self.queue.append((job_id, lipsync, from_stage))
                    st = self.status(job_id, lipsync)
            if not retry_sleep:
                self.wake.set()
                return 200, st
            time.sleep(0.1)
        return 409, {"error": "결과 영상이 재생 중이라 바꿀 수 없습니다. 재생 화면을 닫고 다시 시도하세요."}

    def cancel(self, job_id: str, lipsync: bool) -> dict:
        job_dir = JOBS_DIR / job_id
        key = (job_id, lipsync)
        mark = False
        pid_to_kill: int | None = None
        expected_start: int | None = None
        proc_ref: subprocess.Popen | None = None
        with self.lock:
            # _gen 은 submit() 만 증가시킵니다: 동시 중복 cancel 이 서로의 canceled 기록을 무효화하지 않고
            # 존재하지 않는 job_id 로 _gen 이 무한 누적되는 것도 막습니다(cancel→submit ABA 는 그대로 차단).
            gen_key = self._gen.get(key, 0)
            before = len(self.queue)
            self.queue = deque(q for q in self.queue if (q[0], q[1]) != key)
            mark = len(self.queue) != before
            if self.current == key:
                self.canceled = True  # 아직 Popen 전이면 _run 이 띄우지 않고 바로 끝냅니다
                mark = True
                if self.proc and self.proc.poll() is None:
                    proc_ref = self.proc
                    pid_to_kill = self.proc.pid
                    expected_start = self._proc_start
            elif not mark:
                owner = orphan_owner(job_dir, lipsync)  # 서버 재시작 전부터 돌던, 이 변형의 worker
                if owner:
                    pid_to_kill = int(owner["pid"])
                    expected_start = owner.get("start")
                    mark = True
        if pid_to_kill is not None:
            still_target = (proc_ref is None or proc_ref.poll() is None) and (
                expected_start is None or process_start_time(pid_to_kill) == expected_start
            )
            if still_target:
                kill_tree(pid_to_kill)
        if mark:
            with self.lock:
                # 같은 변형에 새 세대(재요청 등)가 들어오지 않았을 때만 progress 를 canceled 로 기록
                not_superseded = self._gen.get(key, 0) == gen_key
                if not_superseded and not (job_dir / result_name(lipsync)).is_file():
                    p = job_dir / progress_name(lipsync)
                    d = read_json(p) or {"stages": []}
                    d.update(state="canceled", error="취소했습니다.")
                    write_json_atomic(p, d)
        return self.status(job_id, lipsync)

    def video_jobs(self, vid: str) -> list[dict]:
        """이 영상으로 한 번이라도 돌린 작업(립싱크 켬/끔 따로)을 최근 순으로."""
        out = []
        for d in JOBS_DIR.glob(f"{vid}_*"):
            # 작업 폴더 이름 꼴(<영상 id>_<시작>-<끝>)인 것만
            if not (d.is_dir() and job_vid(d.name) == vid):
                continue
            for lipsync in (True, False):
                st = self.status(d.name, lipsync)
                if st["state"] != "new":
                    p = d / progress_name(lipsync)
                    try:
                        st["_t"] = p.stat().st_mtime
                    except OSError:
                        st["_t"] = time.time()
                    out.append(st)
        out.sort(key=lambda s: s.pop("_t"), reverse=True)
        return out

    # ------------------------------------------------ 대본 보기(사이드 패널)
    def job_in_use(self, job_id: str) -> bool:
        """이 구간(립싱크 켬/끔 어느 쪽이든)을 worker 가 돌리고 있거나 차례를 기다리는 중."""
        with self.lock:
            if self.current and self.current[0] == job_id:
                return True
            if any(q[0] == job_id for q in self.queue):
                return True
        return live_owner(JOBS_DIR / job_id) is not None

    def variant_in_use(self, job_id: str, lipsync: bool) -> bool:
        """이 구간·입모양 변형을 worker 가 돌리고 있거나 차례를 기다리는 중."""
        key = (job_id, lipsync)
        with self.lock:
            if self.current == key and not self.canceled:
                return True
            if any((q[0], q[1]) == key for q in self.queue):
                return True
        return orphan_owner(JOBS_DIR / job_id, lipsync) is not None

    def chat_view(self, job_id: str, lipsync: bool) -> dict:
        job_dir = JOBS_DIR / job_id
        d = chat_log.view(job_dir)
        d.update(job_id=job_id, lipsync=lipsync, in_use=self.variant_in_use(job_id, lipsync),
                 job=self.status(job_id, lipsync))
        return d

    def health_problems(self) -> list[str]:
        """작업을 받아도 돌리지 못하는 상태면 그 까닭들(없으면 빈 목록). 헬스체크가 503 으로 알립니다."""
        problems = []
        if not self._loop_thread.is_alive() and not self._stop.is_set():
            problems.append("작업 실행 루프가 멈췄습니다(서버를 다시 켜 주세요).")
        try:
            free_mb = shutil.disk_usage(JOBS_DIR).free // (1024 * 1024)
            if free_mb < HEALTH_MIN_FREE_MB:
                problems.append(f"작업 폴더({JOBS_DIR}) 남은 공간이 {free_mb}MB 입니다(최소 {HEALTH_MIN_FREE_MB}MB).")
        except OSError as e:
            problems.append(f"작업 폴더({JOBS_DIR})를 확인하지 못했습니다: {e}")
        if JOBS_DIR.is_dir() and not os.access(JOBS_DIR, os.W_OK | os.X_OK):
            problems.append(f"작업 폴더({JOBS_DIR})에 쓸 수 없습니다.")
        return problems

    def snapshot(self) -> dict:
        with self.lock:
            return {"current": list(self.current) if self.current else None,
                    "queue": [[q[0], q[1]] for q in self.queue]}

    # ------------------------------------------------ 실행
    def _loop(self) -> None:
        while not self._stop.is_set():
            self.wake.wait(1.0)
            self.wake.clear()
            if self._stop.is_set():
                break
            with self.lock:
                if self.current or not self.queue:
                    continue
                job_id, lipsync, from_stage = self.queue.popleft()
                self._run_id += 1
                run_id = self._run_id
                self.current, self.canceled = (job_id, lipsync), False
            try:
                self._run(job_id, lipsync, from_stage, run_id)
            except Exception as e:  # 이 스레드가 죽으면 이후 작업이 영영 대기라서 여기서 막습니다
                traceback.print_exc()
                try:
                    p = JOBS_DIR / job_id / progress_name(lipsync)
                    d = read_json(p) or {"stages": []}
                    d.update(state="error", error=f"서버에서 작업을 돌리다 실패했습니다: {type(e).__name__}: {e}")
                    write_json_atomic(p, d)
                except Exception:
                    traceback.print_exc()
            finally:
                with self.lock:
                    self.current, self.proc, self._proc_start = None, None, None
                self.wake.set()

    def _run(self, job_id: str, lipsync: bool, from_stage: str | None, run_id: int = 0) -> None:
        job_dir = JOBS_DIR / job_id
        prog = job_dir / progress_name(lipsync)
        busy_msg = "같은 구간의 이전 작업이 아직 돌고 있습니다(서버를 다시 켜기 전부터). 끝난 뒤 다시 눌러 주세요."
        if live_owner(job_dir):
            d = read_json(prog) or {"stages": []}
            d.update(state="error", error=busy_msg)
            write_json_atomic(prog, d)
            print(f"[건너뜀] {job_id}: 다른 실행기가 이 작업 폴더를 쓰고 있음", flush=True)
            return
        with self.lock:
            if self.canceled and self._run_id == run_id:
                d = read_json(prog) or {"stages": []}
                d.update(state="canceled", error="취소했습니다.")
                write_json_atomic(prog, d)
                return
            if self._stop.is_set():
                return
        write_json_atomic(prog, {"state": "running", "percent": 0, "stages": [], "detail": "작업 준비 중",
                                 "updated": time.time()})
        cmd = [sys.executable, "-X", "utf8", str(WORKER_SCRIPT), "--job-dir", str(job_dir.resolve())]
        if lipsync:
            cmd.append("--lipsync")
        if from_stage:
            cmd += ["--from", from_stage]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        log_path = job_dir / "log.txt"
        print(f"[작업 시작] {job_id} 립싱크={lipsync} from={from_stage}", flush=True)
        with open(log_path, "a", encoding="utf-8") as log:
            with self.lock:
                if self.canceled and self._run_id == run_id:
                    d = read_json(prog) or {"stages": []}
                    d.update(state="canceled", error="취소했습니다.")
                    write_json_atomic(prog, d)
                    return
                if self._stop.is_set():
                    return
            log.write(f"\n\n######## {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
            log.flush()
            # worker 를 따로 프로세스 그룹으로 띄워 취소 때 립싱크 하위 프로세스까지 같이 끕니다
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(APP_DIR), env=env,
                                    **new_group_kwargs())
            p_start = process_start_time(proc.pid)
            kill_now = False
            with self.lock:
                self.proc = proc
                self._proc_start = p_start
                if (self.canceled and self._run_id == run_id) or self._stop.is_set():
                    kill_now = True
            if kill_now:
                kill_tree(proc.pid)
            rc = proc.wait()
        with self.lock:
            was_canceled = self.canceled and self._run_id == run_id
            stopping = self._stop.is_set()
        d = read_json(prog) or {"stages": []}
        if stopping and not was_canceled:
            # 서버 정상 종료(SIGTERM/Ctrl+C)로 중단된 경우: 이미 완료(rc==0)한 게 아니면 사용자 취소로 덮어쓰지 않습니다
            if rc == 0 and (job_dir / result_name(lipsync)).is_file():
                d.update(state="done", percent=100.0, error=None)
                write_json_atomic(prog, d)
            print(f"[작업 중단(서버 종료)] {job_id} 립싱크={lipsync} exit={rc}", flush=True)
            return
        if was_canceled:
            # 취소가 도착하기 직전 이미 결과 MP4 까지 정상 종료(rc==0)했으면 완료로 유지합니다
            if rc == 0 and (job_dir / result_name(lipsync)).is_file():
                d.update(state="done", percent=100.0, error=None)
            else:
                d.update(state="canceled", error="취소했습니다.")
            write_json_atomic(prog, d)
        elif rc == EXIT_LOCKED:
            d.update(state="error", error=busy_msg)
            write_json_atomic(prog, d)
        elif rc != 0 and d.get("state") != "error":
            tail = ""
            try:
                with open(log_path, "rb") as lf:
                    lf.seek(0, os.SEEK_END)
                    lf.seek(max(0, lf.tell() - 16384))
                    tail = lf.read().decode("utf-8", errors="replace")
            except OSError:
                tail = ""
            lines = tail.strip().splitlines()
            d.update(state="error", error=f"작업이 비정상 종료됐습니다(exit {rc}): {' / '.join(lines[-3:])[-300:]}")
            write_json_atomic(prog, d)
        print(f"[작업 끝] {job_id} 립싱크={lipsync} exit={rc} 상태={d.get('state')}", flush=True)


RUNNER: JobRunner | None = None

def vtt_time(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def subtitle_vtt(job_id: str) -> bytes | None:
    """결과 영상에 얹을 한국어 자막(WebVTT). 믹싱 결과(manifest_mix.json)의 실제 배치 시각(effective_start_sec·
    synced_tts_duration_sec)을 우선 쓰고, 믹싱 전이면 번역 대본 시각을 씁니다. 대본이 아직 없으면 None."""
    job_dir = JOBS_DIR / job_id
    st = read_json(job_dir / "state.json") or {}
    mixed = read_json(job_dir / "work" / "manifest_mix.json") if "mix" in (st.get("done") or []) else None
    script = (mixed.get("segments") if mixed else None) or (
        chat_log.load_script(job_dir) if chat_log.script_ready(job_dir) else None
    )
    if not script:
        return None
    def _start_sec(seg: dict) -> float:
        eff = seg.get("effective_start_sec")
        return float(eff if eff is not None else (seg.get("start_sec") or 0))

    rows: list[tuple[float, float, str]] = []
    for s in sorted(script, key=_start_sec):
        text = " ".join(str(s.get("translated_ko") or "").split())  # 빈 줄이 끼면 자막 하나가 끊깁니다
        if not text:
            continue
        a = _start_sec(s)
        synced_dur = s.get("synced_tts_duration_sec")
        if synced_dur is not None:
            b = max(a + float(synced_dur), a + 0.5)
        else:
            b = max(float(s.get("end_sec") or 0), a + 0.5)
        rows.append((a, b, text))
    out = ["WEBVTT", ""]
    for idx, (a, b, text) in enumerate(rows):
        if idx + 1 < len(rows):
            next_a = rows[idx + 1][0]
            if next_a > a + 0.1:
                b = min(b, next_a)
        out += [f"{vtt_time(a)} --> {vtt_time(b)}", html.escape(text, quote=False), ""]  # 자막 글에서 & < > 는 특수 문자
    return "\n".join(out).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "dubapp/0.1"
    timeout = 30

    def log_message(self, fmt: str, *args) -> None:  # 진행 확인 요청은 너무 많아 찍지 않습니다
        if getattr(self, "command", None) == "GET" and getattr(self, "path", "").startswith(("/api/jobs/", "/api/videos/", "/api/health")):
            return
        line = _LOG_TOKEN_RE.sub(r"\1***", fmt % args)
        sys.stderr.write("%s %s\n" % (self.log_date_time_string(), line))

    def _log_disconnect(self, err: BaseException) -> None:
        """답을 보내기 전에 확장 프로그램·브라우저가 연결을 닫았을 때 traceback 대신 한 줄만 남깁니다(주소의 비밀 값은 가림)."""
        client = self.client_address[0] if self.client_address else "?"
        path = _LOG_TOKEN_RE.sub(r"\1***", getattr(self, "path", "") or "")
        cmd = getattr(self, "command", None) or "?"
        cur = RUNNER.snapshot().get("current") if RUNNER is not None else None
        tail = f" 작업 {cur[0]} 은(는) 계속 진행 중입니다." if cur else ""
        print(f"[연결 끊김] {client} {cmd} {path} ({type(err).__name__}): 클라이언트가 답을 받기 전에 연결을 닫았습니다.{tail}",
              flush=True)

    def _finish_response(self, body: bytes | None) -> None:
        """헤더를 마치고 본문을 보냅니다. 상대가 먼저 끊었으면 한 줄 기록만 하고 넘어갑니다(작업은 그대로 진행)."""
        try:
            self.end_headers()
            if body:
                self.wfile.write(body)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError) as e:
            self.close_connection = True
            self._log_disconnect(e)

    def _send_json(self, code: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self._finish_response(None if self.command == "HEAD" else body)

    def _body(self) -> dict | None:
        """본문 JSON 객체. 비었으면 {}, 읽지 못하면 None."""
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None
        if n < 0 or n > 65536:
            return None
        if n == 0:
            return {}
        try:
            data = json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return None
        return data if isinstance(data, dict) else None

    def _send_html(self, body: bytes, head: bool, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        # 주소에 비밀 값(?t=)이 들어 있으므로 다른 사이트로 가는 링크에 주소를 흘리지 않습니다
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; media-src 'self'; "
                                                    "img-src 'self'; frame-ancestors 'none'")
        self._finish_response(None if head else body)

    def _send_bytes(self, body: bytes, content_type: str, head: bool) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self._finish_response(None if head else body)

    def _allowed(self) -> bool:
        """보낸 기기(이 PC·같은 Tailscale 계정의 기기)와 Host 를 봅니다. 통과하면 이 요청의 서버 주소를 기억합니다."""
        # 이 PC 에서 온 요청은 도커 게이트웨이 주소로(access.docker_client_ok), 노트북은 Tailscale 주소로(remote.Tailnet) 들어옵니다
        ok, why = client_allowed(self.client_address[0])
        if ok and any(self.headers.get(k) for k in PROXY_HEADERS):
            # 이 PC 안의 프록시(tailscale serve·funnel 등)를 거친 요청은 127.0.0.1 로 보여 계정 검사를 건너뛰게 되므로 받지 않습니다
            ok, why = False, "프록시를 거친 요청은 받지 않습니다(tailscale serve/funnel 대신 Tailscale 주소로 직접 부르세요)."
        if not ok:
            self._send_json(403, {"error": why})
            return False
        host = self.headers.get("Host", "")
        # DNS 리바인딩(남의 도메인이 이 PC 주소로 풀리게 하는 수법) 막기
        # 노트북 접속을 받으면 LocalAPI 로 아는 이 PC 의 MagicDNS 전체 이름·Tailscale 주소만 더 받습니다(꺼져 있으면 main 과 같음)
        if not TAILNET.host_ok(host, LOCAL_HOSTS):
            self._send_json(403, {"error": "허용하지 않는 Host"})
            return False
        REQ.base = f"http://{host.lower()}"
        return True

    def _from_extension_or_local(self, header: str) -> bool:
        v = self.headers.get(header)
        return not v or v.startswith("chrome-extension://") or v.lower() == request_base()

    def do_GET(self) -> None:  # noqa: N802
        if self._allowed():
            self._route(head=False)

    def do_HEAD(self) -> None:  # noqa: N802
        if self._allowed():
            self._route(head=True)

    def _route(self, head: bool) -> None:
        u = urlparse(self.path)
        parts = [p for p in u.path.split("/") if p]
        q = parse_qs(u.query)
        assert RUNNER is not None
        if parts == ["api", "health"]:
            problems = RUNNER.health_problems()
            body = {"ok": not problems, "name": socket.gethostname(), "llm": llm.describe(), **RUNNER.snapshot()}
            if REMOTE:
                body["tailscale"] = TAILNET.summary()
            if problems:  # 컨테이너 healthcheck(curl -f)가 실패로 보게 503. 확장 옵션 화면은 error 를 그대로 보여 줌
                body.update(error=" ".join(problems), problems=problems)
            return self._send_json(503 if problems else 200, body)
        if not parts and not REMOTE:
            return self._send_html(index_page(MEDIA_TOKEN), head)
        if not parts:
            laptop = laptop_base()
            extra = ('<a href="/extension.zip">크롬 확장 받기(이 서버 주소가 들어 있음)</a>'
                     + (f'<div class="meta">노트북(같은 Tailscale 계정)에서는 {html.escape(laptop)} 로 엽니다.</div>' if laptop else ""))
            return self._send_html(index_page(MEDIA_TOKEN, extra), head)
        if parts == ["extension.zip"] and REMOTE:
            if not (EXTENSION_DIR / "manifest.json").is_file():
                return self._send_json(404, {"error": "확장 폴더가 없습니다(compose.tailscale.yaml 로 켜면 저장소의 extension 폴더를 붙입니다)."})
            base = request_base()
            if base in {f"http://{h}" for h in LOCAL_HOSTS}:
                # 이 PC 에서 받은 zip 을 노트북에 옮겨 쓰는 경우: 127.0.0.1 은 노트북 자신이 되므로 Tailscale 주소를 넣습니다
                base = laptop_base() or base
            body = extension_zip(base)
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", 'attachment; filename="extension.zip"')
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self._finish_response(None if head else body)
            return
        if len(parts) == 3 and parts[:2] == ["api", "jobs"] and JOB_ID_RE.match(parts[2]):
            lipsync = (q.get("lipsync") or ["1"])[0].strip().lower() not in ("0", "false", "no", "off")
            return self._send_json(200, RUNNER.status(parts[2], lipsync))
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "chat" and JOB_ID_RE.match(parts[2]):
            lipsync = (q.get("lipsync") or ["1"])[0].strip().lower() not in ("0", "false", "no", "off")
            return self._send_json(200, RUNNER.chat_view(parts[2], lipsync))
        if len(parts) == 3 and parts[:2] == ["api", "videos"] and VIDEO_ID_RE.match(parts[2]):
            return self._send_json(200, {"jobs": RUNNER.video_jobs(parts[2])})
        if len(parts) == 3 and parts[0] == "media" and JOB_ID_RE.match(parts[1]) and parts[2] in RESULT_FILES:
            if not token_ok(q):
                return self._send_json(403, {"error": "결과 주소가 맞지 않습니다(서버가 다시 켜졌으면 더빙 버튼에서 다시 여세요)."})
            dl = f"{parts[1]}_dub.mp4" if (q.get("dl") or [""])[0] == "1" else None
            return self._send_file(JOBS_DIR / parts[1] / parts[2], head, download_name=dl)
        if len(parts) == 3 and parts[0] == "media" and JOB_ID_RE.match(parts[1]) and parts[2] == SUBS_FILE:
            if not token_ok(q):
                return self._send_json(403, {"error": "자막 주소가 맞지 않습니다(서버가 다시 켜졌으면 다시 여세요)."})
            vtt = subtitle_vtt(parts[1])
            if vtt is None:
                return self._send_json(404, {"error": "대본이 아직 없습니다."})
            return self._send_bytes(vtt, "text/vtt; charset=utf-8", head)
        if len(parts) == 3 and parts[0] == "play" and JOB_ID_RE.match(parts[1]) and parts[2] in RESULT_FILES:
            if not token_ok(q):
                return self._send_html(page("한국어 더빙 결과", '<h1>결과 주소가 맞지 않습니다</h1><div class="meta">더빙 서버가 다시 '
                                            '켜져서 옛 주소가 막혔습니다. <a href="/">더빙 목록</a>에서 다시 여세요.</div>'), head, code=403)
            if not (JOBS_DIR / parts[1] / parts[2]).is_file():
                return self._send_html(page("한국어 더빙 결과", '<h1>결과 영상이 없습니다</h1><div class="meta">다시 만드는 중이거나 '
                                            '지워졌습니다. <a href="/">더빙 목록</a></div>'), head, code=404)
            return self._send_html(play_page(parts[1], parts[2], MEDIA_TOKEN, (q.get("sub") or [""])[0] == "1"), head)
        self._send_json(404, {"error": "없는 주소"})

    def do_POST(self) -> None:  # noqa: N802
        if not self._allowed():
            return
        if self.headers.get("X-Dubapp") != "1" or not self._from_extension_or_local("Origin"):
            return self._send_json(403, {"error": "확장 프로그램에서 온 요청이 아닙니다."})
        parts = [p for p in urlparse(self.path).path.split("/") if p]
        body = self._body()
        if body is None:
            return self._send_json(400, {"error": "요청 본문을 읽지 못했습니다(UTF-8 JSON 객체여야 함)."})
        assert RUNNER is not None
        if parts == ["api", "jobs"]:
            code, data = RUNNER.submit(body)
            return self._send_json(code, data)
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "cancel" and JOB_ID_RE.match(parts[2]):
            ls = _parse_bool(body.get("lipsync", True))
            if ls is None:
                return self._send_json(400, {"error": "lipsync 값이 불리언이 아닙니다."})
            return self._send_json(200, RUNNER.cancel(parts[2], ls))
        self._send_json(404, {"error": "없는 주소"})

    def _send_file(self, path: Path, head: bool, download_name: str | None = None) -> None:
        fobj = None
        try:
            try:
                fobj = None if head else open(path, "rb")
                size = path.stat().st_size if fobj is None else os.fstat(fobj.fileno()).st_size
            except OSError:
                return self._send_json(404, {"error": "결과 파일이 없습니다."})
            start, end = 0, max(0, size - 1)
            partial = False
            m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range") or "")
            if m and (m.group(1) or m.group(2)):
                unsatisfiable = False
                if m.group(1):
                    s = int(m.group(1))
                    if m.group(2):
                        e = int(m.group(2))
                        if e < s:
                            # 끝이 시작보다 앞인 Range 는 문법 오류 → 무시하고 전체(200 OK)를 줍니다(RFC 9110 §14.1.2)
                            pass
                        elif size == 0 or s >= size:
                            unsatisfiable = True
                        else:
                            start, end, partial = s, min(e, size - 1), True
                    elif size == 0 or s >= size:
                        unsatisfiable = True
                    else:
                        start, end, partial = s, size - 1, True
                else:  # 끝에서 N 바이트
                    n = int(m.group(2))
                    if n == 0 or size == 0:
                        unsatisfiable = True
                    else:
                        start, end, partial = max(0, size - n), size - 1, True
                if unsatisfiable:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            if partial:
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("X-Content-Type-Options", "nosniff")
            if download_name:
                self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(download_name)}")
            self.send_header("Accept-Ranges", "bytes")
            content_len = (end - start + 1) if size > 0 else 0
            self.send_header("Content-Length", str(content_len))
            self.send_header("Cache-Control", "no-cache")
            try:
                self.end_headers()
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError):
                self.close_connection = True
                return  # 헤더를 보내기도 전에 브라우저가 끊은 것(탐색·닫기)이라 조용히 넘깁니다
            if head or fobj is None or content_len == 0:
                return
            try:
                fobj.seek(start)
                left = content_len
                while left > 0:
                    chunk = fobj.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError):
                pass  # 영상 탐색·일시정지 중 브라우저가 끊거나 소켓 타임아웃이 나는 건 정상
        finally:
            if fobj is not None:
                fobj.close()


def check_tools() -> list[str]:
    missing = [exe for exe in ("ffmpeg", "ffprobe") if not shutil.which(exe)]
    yt = YTDLP_CMD[0]
    if not (Path(yt).is_file() if (os.sep in yt or "/" in yt) else shutil.which(yt)):
        missing.append("yt-dlp")
    return missing


class RemoteServer(ThreadingHTTPServer):
    """원격 모드(모든 주소에서 들음). 이 PC 자신·Tailscale 대역이 아닌 연결은 받자마자 닫습니다:
    공유기 안 다른 기기가 연결을 잔뜩 열어도 요청마다 스레드가 뜨지 않게(계정 검사는 그다음 Handler._allowed)."""

    def verify_request(self, request, client_address) -> bool:
        addr = client_address[0]
        if in_tailnet_or_local(addr):
            # 이미 아는 다른 계정·태그 기기도 여기서 끊습니다(빈 연결을 잔뜩 열어 스레드를 쌓지 못하게, tailscale 은 부르지 않음)
            return not TAILNET.known_other(addr)
        # 사이드카 모드에서 호스트 127.0.0.1 포트로 들어온 이 PC 의 요청(도커 브리지 게이트웨이)도 허용
        return LOOPBACK_PUBLISHED and GATE.client_ok(addr)[0]

    def server_bind(self) -> None:
        # HTTPServer.server_bind 의 getfqdn('::') 는 느려서 건너뜁니다. 재시작 때 TIME_WAIT 소켓 때문에 EADDRINUSE 가 나지 않게 SO_REUSEADDR 를 켭니다.
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        socket.socket.bind(self.socket, self.server_address)
        self.server_name, self.server_port = "localhost", self.server_address[1]


class DualStackServer(RemoteServer):
    """IPv6 '::' 하나로 IPv4 도 받습니다(Tailscale 주소는 100.x 와 fd7a:… 둘 다 있습니다)."""
    address_family = socket.AF_INET6

    def server_bind(self) -> None:
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


def remote_notice() -> None:
    ts = TAILNET.summary()
    if ts["running"]:
        names = [n for n in (ts["name"], *ts["ips"]) if n]
        print(f"[Tailscale] 계정 {ts['login'] or '?'} · 같은 계정의 노트북에서 이 주소로 쓸 수 있습니다:")
        for n in names:
            print(f"    http://{n if ':' not in n else f'[{n}]'}:{PORT}")
        first = names[0] if ":" not in names[0] else f"[{names[0]}]"
        print(f"    노트북 크롬에서 http://{first}:{PORT}/extension.zip 를 받아 압축을 풀어 확장으로 올리면 이 PC 로 연결됩니다.")
    else:
        hint = (" (.env 에 태그 없는 TS_AUTHKEY 를 넣거나 `docker compose exec tailscale tailscale up --accept-dns=false`)"
                if SIDECAR else "")
        print(f"[Tailscale] 아직 연결 전입니다({ts['error'] or '로그인 필요'}). 로그인하면 1분 안에 노트북에서도 쓸 수 있습니다"
              f"(서버를 다시 켤 필요 없음){hint}.", flush=True)


def main() -> None:
    global RUNNER
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    missing = check_tools()
    if missing:
        print(f"[경고] PATH 에서 찾지 못한 도구: {', '.join(missing)}")
    ls_missing = viddub_missing()
    if ls_missing:
        print("[경고] 입모양(VidDub) 준비가 안 됐습니다. 입모양 없는 더빙은 됩니다.")
        for m in ls_missing:
            print(f"    없음: {m}")
    RUNNER = JobRunner()
    # Tailscale 사이드카로 켰으면 모든 주소에서 듣습니다(누가 보냈는지는 요청마다 Handler._allowed 가 봅니다).
    # 아직 로그인 전이어도 이렇게 열어 두면 로그인한 뒤 서버를 다시 켜지 않아도 됩니다.
    remote = REMOTE
    if remote:
        TAILNET.refresh(min_gap=0)
        TAILNET.on_change = remote_notice
        TAILNET.start_watch()
        try:
            httpd = DualStackServer(("::", PORT), Handler)
        except OSError as e:
            if e.errno == errno.EADDRINUSE:  # 포트를 이미 다른 서버가 씀
                raise
            print(f"[경고] IPv6 로 듣지 못해 IPv4 로만 듣습니다: {e}")
            httpd = RemoteServer(("0.0.0.0", PORT), Handler)
    else:
        class _HTTPServer(ThreadingHTTPServer):
            address_family = socket.AF_INET6 if ":" in BIND else socket.AF_INET

            def server_bind(self) -> None:
                if self.address_family == socket.AF_INET6 and BIND == "::":
                    try:
                        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                    except OSError:
                        pass
                super().server_bind()

        httpd = _HTTPServer((BIND, PORT), Handler)
    httpd.daemon_threads = True
    print(f"더빙 서버 준비: http://{HOST}:{PUBLIC_PORT}  (작업 폴더 {JOBS_DIR})")
    print(f"LLM: {llm.describe()}", flush=True)
    if remote:
        if LOOPBACK_PUBLISHED:
            print(f"[도커+Tailscale] 이 PC 는 http://127.0.0.1:{PUBLIC_PORT} 로, 노트북은 아래 Tailscale 주소로 접속합니다.")
        remote_notice()
    elif LOOPBACK_PUBLISHED:
        print(f"[도커] 컨테이너 안 {BIND}:{PORT} 에서 듣고, 이 컨테이너를 띄운 PC 의 http://127.0.0.1:{PUBLIC_PORT} 로만 열려 있습니다.")
    else:
        print("[도커] compose.yaml 없이 켜져서 컨테이너 안에서 온 요청만 받습니다. 크롬 확장으로 쓰려면 docker compose up 으로 켜 주세요.")
    print("유튜브 영상·쇼츠 오른쪽 아래 '한국어 더빙' 버튼을 누르면 여기서 작업이 돌아갑니다. 끄려면 docker compose down 을 입력하세요.")
    def _on_term(_signum, _frame) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_term)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if RUNNER is not None:
            RUNNER.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    main()
