"""더빙 버튼(크롬 확장)이 부르는 서버.

    .venv\\Scripts\\python.exe -X utf8 server.py

이 PC 에 Tailscale 이 없으면 127.0.0.1 에서만 듣는다. 있으면 모든 주소에서 듣되, 이 PC 자신과
같은 Tailscale 계정의 기기(노트북 등)가 보낸 요청만 받는다(remote.py). 노트북의 확장은 이 PC 의 Tailscale 이름으로 부른다.
DUBAPP_REMOTE=0 이면 Tailscale 이 있어도 127.0.0.1 에서만 듣는다.
도커 컨테이너(DUBAPP_CONTAINER=1)에서는 컨테이너의 0.0.0.0 에서 듣고, 바깥으로는 compose.yaml 이 호스트의
127.0.0.1 포트로만 연다. 요청은 도커 게이트웨이 주소로 보이므로 보낸 기기는 '도커 망 안에서 왔는지'만 보고
(compose 가 준 DUBAPP_LOOPBACK_PUBLISHED=1 이 없으면 컨테이너 안에서 온 것만), Host 검사는 그대로 한다(remote.docker_client_ok).

GPU 가 하나라 작업은 한 번에 하나씩 차례로 돌린다. 작업 하나 = worker.py 하위 프로세스 하나.

API (POST 는 머리글 X-Dubapp: 1 이 있어야 받는다. 다른 사이트가 몰래 부르는 것을 막음)
  GET  /api/health
  POST /api/jobs                 {url, start, end, lipsync, force, from, until, style}
  GET  /api/jobs/<id>?lipsync=1
  POST /api/jobs/<id>/cancel     {lipsync}
  GET  /api/jobs/<id>/chat?lipsync=1   대본·대화·상태(사이드 패널)
  POST /api/jobs/<id>/chat       {message, lipsync}   대본 대화(답·고치기·전체 다시 쓰기·되돌리기·만들기)
  POST /api/jobs/<id>/undo       한 단계 되돌리기
  POST /api/jobs/<id>/render     {lipsync}   대본까지 이어서 / 목소리부터 만들기
  POST /api/jobs/<id>/preview    {ids}       고친 줄만 MOSS-TTS 로 미리 합성(대본 확인 중, 결과는 대본 보기의 audio)
  GET  /api/videos/<영상id>        이 영상으로 돌린 작업 목록
  GET  /api/videos/<영상id>/chat   시작 전 대화(요구사항 받기)
  POST /api/videos/<영상id>/chat   {message, title, current_time, duration, is_live, platform}

영상 id 는 유튜브(일반·쇼츠) 11자 id, 인스타그램 릴스는 'ig.<게시물 코드>'.
  GET  /media/<id>/<result.mp4|result_ls.mp4>?t=   (Range 지원, &dl=1 이면 파일로 받기)
  GET  /media/<id>/preview/line_XXXX.wav?t=        줄 미리듣기 소리
  GET  /play/<id>/<file>?t=      새 탭용 재생 화면(확장이 작업이 끝나면 이 주소를 새 탭으로 연다)
  GET  /                         다 만든 더빙 목록(재생 화면으로 가는 링크)
  GET  /extension.zip            이 서버 주소가 미리 들어간 크롬 확장(노트북에 올릴 때)
"""

from __future__ import annotations

import html
import io
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

from config import (  # noqa: E402
    BIND, CONTAINER, EXTENSION_DIR, EXTRA_HOSTS, GPU_BUSY_MIB, HOST, JOBS_DIR, LOOPBACK_PUBLISHED, PORT, PUBLIC_PORT, STAGE_KEYS, WORKER_SCRIPT, latentsync_missing,
    progress_name, result_name)
from jsonio import read_json, write_json_atomic  # noqa: E402
from winproc import gpu_used_mib, kill_tree, live_owner, new_group_kwargs  # noqa: E402
from remote import DockerGate, Tailnet, in_tailnet_or_local  # noqa: E402
import chat_agent  # noqa: E402
import face_prep  # noqa: E402
import intake_agent  # noqa: E402
import llm  # noqa: E402
import preview  # noqa: E402

# 영상 id: 유튜브(일반·쇼츠)는 11자 그대로, 인스타그램은 'ig.' + 게시물 코드(유튜브 id 에 없는 '.' 로 구분).
# 작업 id = <영상 id>_<시작초>-<끝초|end>. 인스타 코드에도 '_' 가 들어가므로 영상 id 는 뒤의 구간을 떼어 얻는다.
VID_PAT = r"(?:[A-Za-z0-9_-]{11}|ig\.[A-Za-z0-9_-]{5,64})"
JOB_ID_RE = re.compile(rf"^(?P<vid>{VID_PAT})_\d+-(?:\d+|end)$")
VIDEO_ID_RE = re.compile(rf"^{VID_PAT}$")
IG_CODE_RE = re.compile(r"^[A-Za-z0-9_-]{5,64}$")
IG_KINDS = ("reel", "reels", "p", "tv")
IG_ACCOUNT_KINDS = ("reel", "p", "tv")
IG_RESERVED = {"stories", "explore", "accounts", "direct", "about", "legal", "developer", "web", "api"}
RESULT_FILES = {"result.mp4", "result_ls.mp4"}
# 이 PC 를 가리키는 Host 머리글. 컨테이너면 호스트 쪽 포트(PUBLIC_PORT)와 같은 compose 안 서비스 이름(EXTRA_HOSTS)도
LOCAL_HOSTS = {f"{h}:{p}" for h in ("127.0.0.1", "localhost", "[::1]") for p in {PORT, PUBLIC_PORT}} | EXTRA_HOSTS
EXIT_LOCKED = 3  # worker: 같은 작업 폴더를 다른 worker 가 잡고 있음
# 결과 영상 주소에 붙이는 비밀 값. status JSON 은 다른 사이트가 읽을 수 없으므로,
# 다른 사이트가 <video> 로 "이 영상을 더빙했는지" 떠보지 못한다. 서버를 켤 때마다 바뀐다.
MEDIA_TOKEN = secrets.token_urlsafe(16)
MAX_STYLE_CHARS = 300
TAILNET = Tailnet(PORT)
DOCKER_GATE = DockerGate(LOOPBACK_PUBLISHED)
PROXY_HEADERS = ("Tailscale-User-Login", "Tailscale-Funnel-Request", "X-Forwarded-For", "Forwarded")


def token_ok(q: dict) -> bool:
    # str 끼리의 compare_digest 는 한글 같은 글자에 TypeError 를 내므로 바이트로 비교
    return secrets.compare_digest((q.get("t") or [""])[0].encode("utf-8"), MEDIA_TOKEN.encode("utf-8"))
# 지금 처리 중인 요청이 쓴 서버 주소(예: http://desktop:8765). 결과 주소를 그 기기가 부른 이름으로 만들어 준다.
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


def instagram_code(url: str) -> str | None:
    """인스타그램 릴스·게시물 주소의 코드. /reel/<코드>, /reels/<코드>, /p/<코드>, /tv/<코드>, /<계정>/reel/<코드>."""
    try:
        u = urlparse(url.strip())
    except ValueError:
        return None
    host = (u.hostname or "").lower()
    if host not in ("instagram.com", "www.instagram.com", "m.instagram.com"):
        return None
    seg = [s for s in u.path.split("/") if s]
    # 계정 이름이 앞에 붙은 주소(/<계정>/reel/<코드>/). /stories/… /explore/… 같은 인스타 자체 경로는 계정이 아님
    if len(seg) >= 3 and seg[1] in IG_ACCOUNT_KINDS and seg[0] not in IG_RESERVED and seg[0] not in IG_KINDS:
        seg = seg[1:]
    # /reels/audio/<오디오 id>/ 는 게시물이 아니라 그 소리를 쓴 릴스 목록
    if len(seg) >= 2 and seg[0] in IG_KINDS and seg[1] != "audio" and IG_CODE_RE.match(seg[1]):
        return seg[1]
    return None


def video_key(url: str) -> str | None:
    """주소 → 영상 id(작업 폴더 이름 앞부분). 유튜브(일반·쇼츠)·인스타그램이 아니면 None."""
    vid = youtube_id(url)
    if vid:
        return vid
    code = instagram_code(url)
    return f"ig.{code}" if code else None


def video_url(vid: str) -> str:
    """영상 id → yt-dlp 에 줄 주소."""
    if vid.startswith("ig."):
        return f"https://www.instagram.com/p/{vid[3:]}/"
    return f"https://www.youtube.com/watch?v={vid}"


def job_vid(job_id: str) -> str | None:
    m = JOB_ID_RE.match(job_id)
    return m.group("vid") if m else None


def orphan_owner(job_dir: Path, lipsync: bool | None = None) -> dict | None:
    """서버가 띄우지 않은(서버 재시작 전부터 돌던) 살아 있는 worker. lipsync 를 주면 그 변형일 때만."""
    d = live_owner(job_dir)
    if d is None or (lipsync is not None and bool(d.get("lipsync")) != lipsync):
        return None
    return d


def remove_result(path: Path) -> bool:
    """결과 파일을 지운다. 재생 중이라 잠겨 있으면 False(옮기기도 같은 이유로 막힌다).

    재생 화면을 막 닫았으면 파일을 보내던 스레드가 연결 끊김을 알아채고 파일을 닫을 때까지 잠깐 걸리므로
    1초 동안 다시 해 본다.
    """
    for _ in range(10):
        try:
            path.unlink(missing_ok=True)
            return True
        except PermissionError:
            time.sleep(0.1)
    return False


def job_id_for(vid: str, start: int, end: int | None) -> str:
    return f"{vid}_{start}-{end if end else 'end'}"


class JobRunner:
    """작업 차례 관리. (job_id, lipsync) 를 한 번에 하나씩 worker 로 돌린다."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.queue: deque[tuple[str, bool, str | None, str | None]] = deque()  # (작업, 립싱크, 시작 단계, 멈출 단계)
        self.current: tuple[str, bool] | None = None
        self.proc: subprocess.Popen | None = None
        self.canceled = False
        self.previews: set[str] = set()  # 미리듣기를 띄운 작업(작업을 돌리기 전에 끔)
        self.preview_wait: dict[str, list[int]] = {}  # 작업별로 그래픽카드가 비면 만들 고친 줄
        self._gpu_seen: tuple[float, int | None] = (0.0, None)
        self.chat_busy: dict[str, dict] = {}  # job_id → {"detail": ...}: 대화 에이전트가 대본을 고치는 중
        self.intake_busy: dict[str, dict] = {}  # 영상 id → {"detail": ...}: 시작 전 대화를 처리하는 중
        self.wake = threading.Event()
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=self._loop, daemon=True).start()

    # ------------------------------------------------ 상태
    def status(self, job_id: str, lipsync: bool) -> dict:
        job_dir = JOBS_DIR / job_id
        with self.lock:
            key = (job_id, lipsync)
            queued = [(q[0], q[1]) for q in self.queue]
            if self.current == key:
                d = read_json(job_dir / progress_name(lipsync)) or {}
                d["state"] = "running"  # worker 가 막 끝난 참이어도 차례가 정리될 때까지는 진행 중
                return self._decorate(job_id, lipsync, d)
            if key in queued:
                ahead = queued.index(key) + (1 if self.current else 0)
                return self._decorate(job_id, lipsync, {
                    "state": "queued", "position": ahead + 1, "percent": 0, "stages": [],
                    "detail": "앞 작업이 끝나길 기다리는 중"})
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
                d["orphan"] = True
            else:
                d.update(state="error", error="작업이 중간에 멈췄습니다(서버가 다시 켜졌거나 실행기가 꺼짐). 다시 시도하면 끝난 단계는 건너뜁니다.")
        return self._decorate(job_id, lipsync, d)

    def _decorate(self, job_id: str, lipsync: bool, d: dict) -> dict:
        d["job_id"] = job_id
        d["lipsync"] = lipsync
        job = read_json(JOBS_DIR / job_id / "job.json") or {}
        st = read_json(JOBS_DIR / job_id / "state.json") or {}
        d["title"] = st.get("title", "")
        d["style"] = job.get("style", "")
        sa = st.get("style_agent")
        if isinstance(sa, dict):  # 스타일 에이전트가 정한 지침·용어·고친 줄(확장 완료 화면에 보여 줌)
            d["style_agent"] = {k: sa.get(k) for k in ("request", "summary", "speech_level", "rules", "glossary",
                                                       "check_error", "source")}
            d["style_agent"]["fixed"] = [{k: f.get(k) for k in ("id", "problem", "before", "after")}
                                         for f in (sa.get("fixed") or [])][:20]
        d["start"] = job.get("start", 0)
        d["end"] = job.get("end")
        if d.get("state") == "done":
            name = result_name(lipsync)
            base = request_base()  # 노트북이 Tailscale 이름으로 불렀으면 그 이름으로
            d["result_url"] = f"{base}/media/{job_id}/{name}?t={MEDIA_TOKEN}"
            d["play_url"] = f"{base}/play/{job_id}/{name}?t={MEDIA_TOKEN}"
            try:  # 이 결과가 만들어진 때: 확장이 '끝나면 새 탭으로 열기'를 한 결과에 한 번만 하려고 쓴다
                d["finished"] = int((JOBS_DIR / job_id / name).stat().st_mtime)
            except OSError:
                d["finished"] = 0
        d.pop("pid", None)
        return d

    # ------------------------------------------------ 요청
    def submit(self, body: dict, from_chat: bool = False) -> tuple[int, dict]:
        vid = video_key(str(body.get("url", "")))
        if not vid:
            return 400, {"error": "유튜브(쇼츠 포함)나 인스타그램 릴스 주소가 아닙니다."}
        try:
            start = max(0, int(float(body.get("start") or 0)))
            end = body.get("end")
            end = int(float(end)) if end not in (None, "", 0) else None
        except (TypeError, ValueError):
            return 400, {"error": "구간 값이 숫자가 아닙니다."}
        if end is not None and end <= start:
            return 400, {"error": "구간 끝이 시작보다 앞입니다."}
        lipsync = bool(body.get("lipsync", True))
        from_stage = body.get("from")
        if from_stage is not None and from_stage not in STAGE_KEYS:
            return 400, {"error": f"알 수 없는 단계: {from_stage}"}
        force = bool(body.get("force")) or from_stage is not None
        until = body.get("until")
        if until not in (None, "translate"):
            return 400, {"error": "멈출 단계는 translate 만 쓸 수 있습니다."}
        if "style" in body and len(str(body.get("style") or "")) > MAX_STYLE_CHARS:
            return 400, {"error": f"번역 스타일은 {MAX_STYLE_CHARS}자까지 쓸 수 있습니다."}
        job_id = job_id_for(vid, start, end)
        job_dir = JOBS_DIR / job_id

        with self.lock:  # 상태 판정과 차례 넣기를 한 번에(두 번 눌러도 한 번만 들어감)
            if job_id in self.chat_busy and not from_chat:
                return 409, {"error": "에이전트가 대본을 고치는 중입니다. 끝난 뒤 다시 눌러 주세요."}
            st = self.status(job_id, lipsync)
            if st["state"] in ("running", "queued"):
                st["note"] = "이미 돌고 있어서 요청을 새로 넣지 않았습니다."
                return 200, st
            if st["state"] == "done" and not force:
                return 200, st
            if st["state"] == "script" and until and not force:  # 대본이 이미 나와 기다리는 중
                return 200, st
            job_dir.mkdir(parents=True, exist_ok=True)
            if force:
                from_stage = from_stage or "download"
                if not remove_result(job_dir / result_name(lipsync)):
                    return 409, {"error": "결과 영상이 재생 중이라 바꿀 수 없습니다. 재생 화면을 닫고 다시 시도하세요."}
                # 다른 쪽(립싱크 켬/끔) 결과 정리는 worker 가 실제로 그 단계를 다시 돌릴 때 한다
            job = read_json(job_dir / "job.json") or {}
            job.update(url=video_url(vid), video_id=vid, start=start, end=end)
            if "style" in body:  # 실제로 차례에 넣을 때만 바꾼다
                job["style"] = str(body.get("style") or "").strip()
            job.setdefault("created", time.time())
            write_json_atomic(job_dir / "job.json", job)
            self.preview_wait.pop(job_id, None)  # 만들기·받아쓰기 재실행 뒤에는 기다리던 미리듣기가 쓸모없거나 줄 뜻이 바뀜
            self.queue.append((job_id, lipsync, from_stage, until))
            st = self.status(job_id, lipsync)
        self.wake.set()
        return 200, st

    def cancel(self, job_id: str, lipsync: bool) -> dict:
        job_dir = JOBS_DIR / job_id
        mark = False
        with self.lock:
            before = len(self.queue)
            self.queue = deque(q for q in self.queue if (q[0], q[1]) != (job_id, lipsync))
            mark = len(self.queue) != before
            if self.current == (job_id, lipsync):
                self.canceled = True  # 아직 Popen 전이면 _run 이 띄우자마자 끈다
                if self.proc and self.proc.poll() is None:
                    kill_tree(self.proc.pid)
            elif not mark:
                owner = orphan_owner(job_dir, lipsync)  # 서버 재시작 전부터 돌던, 이 변형의 worker
                if owner:
                    kill_tree(int(owner["pid"]))
                    mark = True
        if mark or lipsync:
            # 대본 확인 동안 따로 띄워 둔 얼굴 전처리·미리듣기(실행기가 끝나도 살아 있음)도 같이 끈다
            if face_prep.kill(job_dir / "work"):
                print(f"[취소] {job_id} 얼굴 전처리도 껐습니다.", flush=True)
                mark = True
            if preview.kill(job_dir / "work"):
                print(f"[취소] {job_id} 미리듣기도 껐습니다.", flush=True)
        if mark:
            p = job_dir / progress_name(lipsync)
            d = read_json(p) or {"stages": []}
            d.update(state="canceled", error="취소했습니다.")
            write_json_atomic(p, d)
        return self.status(job_id, lipsync)

    def video_jobs(self, vid: str) -> list[dict]:
        """이 영상으로 한 번이라도 돌린 작업(립싱크 켬/끔 따로)을 최근 순으로."""
        out = []
        for d in JOBS_DIR.glob(f"{vid}_*"):
            # 인스타 코드에는 '_' 가 들어가서 'ig.ab_*' 가 'ig.ab_cd_0-30' 도 잡는다: 영상 id 가 정확히 같은 것만
            if not (d.is_dir() and job_vid(d.name) == vid):
                continue
            for lipsync in (True, False):
                st = self.status(d.name, lipsync)
                if st["state"] != "new":
                    p = d / progress_name(lipsync)
                    st["_t"] = p.stat().st_mtime if p.is_file() else time.time()
                    out.append(st)
        out.sort(key=lambda s: s.pop("_t"), reverse=True)
        return out

    # ------------------------------------------------ 대본 대화(사이드 패널)
    def job_in_use(self, job_id: str) -> bool:
        """이 구간(립싱크 켬/끔 어느 쪽이든)을 worker 가 돌리고 있거나 차례를 기다리는 중."""
        with self.lock:
            if self.current and self.current[0] == job_id:
                return True
            if any(q[0] == job_id for q in self.queue):
                return True
        return live_owner(JOBS_DIR / job_id) is not None

    def chat_view(self, job_id: str, lipsync: bool) -> dict:
        job_dir = JOBS_DIR / job_id
        d = chat_agent.view(job_dir, lipsync, (job_dir / result_name(lipsync)).is_file())
        with self.lock:
            busy = self.chat_busy.get(job_id)
        d.update(job_id=job_id, lipsync=lipsync, busy=busy is not None, detail=(busy or {}).get("detail", ""),
                 in_use=self.job_in_use(job_id), job=self.status(job_id, lipsync))
        if d.get("script"):  # 미리 합성해 둔 줄(지금 대사·구간과 같을 때만)
            work = job_dir / "work"
            pv = preview.state(work)
            with self.lock:
                waiting = list(self.preview_wait.get(job_id) or [])
            if waiting and pv["status"] != "running" and not busy and not d["in_use"]:
                # 앞 미리듣기·얼굴 준비·다른 작업 때문에 미뤄 둔 고친 줄: 그래픽카드가 비면 이어서 만든다
                code, _ = self.preview_start(job_id, waiting)
                if code in (200, 202):
                    pv = preview.state(work)
            done = preview.lines(work, chat_agent.load_script(job_dir) or [])
            base = request_base()
            for line in d["script"]:
                x = done.get(line["n"]) or {}
                if "file" in x:
                    line["audio"] = f"{base}/media/{job_id}/preview/{x['file']}?t={MEDIA_TOKEN}"
                elif x.get("failed"):
                    line["audio_failed"] = True
            with self.lock:
                pv["waiting"] = list(self.preview_wait.get(job_id) or [])
            d["preview"] = pv
            d["preview_available"] = preview.available()
        return d

    def preview_start(self, job_id: str, ids: list) -> tuple[int, dict]:
        """고친 줄 미리듣기(대본 확인 중에만). 그래픽카드가 바쁘면(409) 그 줄을 기다리는 줄로 남겨 두고,
        사이드 패널이 대본 보기를 부를 때 그래픽카드가 비면 이어서 만든다(chat_view)."""
        job_dir = JOBS_DIR / job_id
        err = self._chat_guard(job_id)
        if err:
            return err
        try:
            want = list(dict.fromkeys(int(x) for x in ids))
        except (TypeError, ValueError):
            return 400, {"error": "줄 번호가 맞지 않습니다."}
        if not want:
            return 400, {"error": "들어 볼 줄이 없습니다."}
        used = self._gpu_used()  # nvidia-smi 는 느려서 잠금 밖에서
        with self.lock:
            code, out = self._preview_try(job_dir, job_id, want, used)
            pending = list(dict.fromkeys(self.preview_wait.get(job_id, []) + want))
            if not (code == 409 and out.get("busy")):
                # 띄웠거나 이미 있거나, 기다려도 풀리지 않는 오류: 이번 줄은 기다림에서 뺀다(한 번에 못 넣은 줄만 남김)
                pending = [i for i in pending if i not in want or i in out.get("left", [])]
            if pending:
                self.preview_wait[job_id] = pending
            else:
                self.preview_wait.pop(job_id, None)
        return code, out

    def _gpu_used(self) -> int | None:
        """그래픽카드 사용량. 패널이 1.5초마다 부르므로 10초 동안은 재 둔 값을 쓴다."""
        at, used = self._gpu_seen
        if time.time() - at > 10:
            used = gpu_used_mib()
            self._gpu_seen = (time.time(), used)
        return used

    def _preview_try(self, job_dir: Path, job_id: str, want: list[int], used: int | None) -> tuple[int, dict]:
        """잠금 안에서. 409 에 busy 가 있으면 기다리면 풀리는 경우(그 줄을 기다리는 줄로 남김)."""
        if self.current or self.job_in_use(job_id):
            return 409, {"error": "다른 더빙을 만드는 중이라 그래픽카드가 비면 들어 볼 수 있어요.", "busy": "job"}
        fp = face_prep.state(job_dir / "work")
        if fp["status"] == "running":
            done, total = fp.get("frames_done") or 0, fp.get("frames_total") or 0
            return 409, {"error": f"입모양용 얼굴 준비가 끝나면 들어 볼 수 있어요({done}/{total} 프레임).",
                         "busy": "face_prep"}
        # 미리듣기는 전체에서 하나만: 모델을 올리기 전 1분쯤은 그래픽카드 메모리를 거의 안 써서 사용량으로는 못 막는다
        for other in list(self.previews):
            if preview.state(JOBS_DIR / other / "work")["status"] != "running":
                self.previews.discard(other)
            elif other != job_id:
                return 409, {"error": "다른 구간의 미리듣기를 만드는 중이에요. 끝나면 이어서 만들어요.", "busy": "preview"}
        if job_id not in self.previews and used is not None and used > GPU_BUSY_MIB:
            return 409, {"error": f"그래픽카드를 다른 프로그램이 쓰고 있어요({used} MiB). 끝나면 들어 볼 수 있어요.",
                         "busy": "gpu"}
        code, out = preview.start(job_dir, want)
        if code == 202:
            self.previews.add(job_id)
        return code, out

    def _stop_previews(self) -> None:
        """작업을 돌리기 전: 띄워 둔 미리듣기를 모두 끈다(그래픽카드를 하나만 쓰므로)."""
        with self.lock:
            ids, self.previews = list(self.previews), set()
        for job_id in ids:
            if preview.kill(JOBS_DIR / job_id / "work"):
                print(f"[미리듣기] {job_id} 멈춤(작업 시작)", flush=True)

    def chat_post(self, job_id: str, body: dict) -> tuple[int, dict]:
        message = str(body.get("message") or "").strip()
        if not message:
            return 400, {"error": "보낼 말이 비어 있습니다."}
        if len(message) > chat_agent.MAX_MESSAGE_CHARS:
            return 400, {"error": f"한 번에 {chat_agent.MAX_MESSAGE_CHARS}자까지 보낼 수 있습니다."}
        job_dir = JOBS_DIR / job_id
        err = self._chat_guard(job_id)
        if err:
            return err
        with self.lock:
            if job_id in self.chat_busy:
                return 409, {"error": "앞의 말을 아직 처리하고 있습니다."}
            if self.job_in_use(job_id):
                return 409, {"error": "지금 이 구간의 더빙을 만드는 중이라, 끝난 뒤에 대본을 고칠 수 있어요."}
            self.chat_busy[job_id] = {"detail": "생각하는 중"}
        try:
            chat_agent.append_message(job_dir, {"role": "user", "text": message, "time": time.time()})
        except Exception as e:  # noqa: BLE001  저장 실패로 '처리 중'이 영영 남지 않게
            with self.lock:
                self.chat_busy.pop(job_id, None)
            return 500, {"error": f"대화 기록을 저장하지 못했습니다: {e}"}
        lipsync = bool(body.get("lipsync", True))
        threading.Thread(target=self._chat_turn, args=(job_id, message, lipsync), daemon=True).start()
        return 202, {"busy": True}

    def _chat_guard(self, job_id: str) -> tuple[int, dict] | None:
        if not chat_agent.load_script(JOBS_DIR / job_id):
            return 409, {"error": "아직 번역된 대본이 없습니다. 더빙이 번역 단계를 지난 뒤에 대화할 수 있어요."}
        if not chat_agent.script_ready(JOBS_DIR / job_id):
            return 409, {"error": "번역이 도중에 멈춘 대본이에요. 대화창 아래 '다시 시도'로 대본부터 끝내 주세요."}
        return None

    def chat_undo(self, job_id: str) -> tuple[int, dict]:
        """되돌리기 버튼(바로 처리)."""
        job_dir = JOBS_DIR / job_id
        err = self._chat_guard(job_id)
        if err:
            return err
        with self.lock:
            if job_id in self.chat_busy:
                return 409, {"error": "앞의 말을 아직 처리하고 있습니다."}
            if self.job_in_use(job_id):
                return 409, {"error": "지금 이 구간의 더빙을 만드는 중이라, 끝난 뒤에 되돌릴 수 있어요."}
            self.chat_busy[job_id] = {"detail": "되돌리는 중"}
        try:
            chat_agent.append_message(job_dir, {"role": "user", "text": "(되돌리기 버튼)", "time": time.time()})
            chat_agent.append_message(job_dir, chat_agent.undo_now(job_dir))
        except Exception as e:  # noqa: BLE001
            return 500, {"error": f"되돌리지 못했습니다: {e}"}
        finally:
            with self.lock:
                self.chat_busy.pop(job_id, None)
        return 200, {"ok": True}

    def _chat_turn(self, job_id: str, message: str, lipsync: bool = True) -> dict:
        job_dir = JOBS_DIR / job_id

        def set_detail(detail: str) -> None:
            with self.lock:
                if job_id in self.chat_busy:
                    self.chat_busy[job_id]["detail"] = detail

        try:
            msg = chat_agent.run_turn(job_dir, message, set_detail, dub_state=self.status(job_id, lipsync).get("state", ""),
                                      lipsync=lipsync)
        except Exception as e:  # noqa: BLE001  대화가 끊기지 않게 오류도 답으로 남긴다
            traceback.print_exc()
            msg = {"role": "agent", "text": f"처리하지 못했어요: {e}"[:500], "action": "error", "changes": [],
                   "time": time.time()}
        try:
            chat_agent.append_message(job_dir, msg)
            if msg.get("action") == "make":  # "이대로 만들어": 대화가 끝나기 전에 차례에 넣어 버튼과 겹치지 않게
                self._make_from_chat(job_dir, job_id, lipsync)
            elif msg.get("action") == "edit" and msg.get("changes"):  # 고친 줄은 바로 미리 합성해 들려준다
                code, out = self.preview_start(job_id, [c["id"] for c in msg["changes"]])
                if code not in (200, 202):
                    print(f"[미리듣기] {job_id} 기다림: {out.get('error')}", flush=True)
        finally:
            with self.lock:
                self.chat_busy.pop(job_id, None)
        print(f"[대화] {job_id} {msg.get('action')} 바뀐 줄 {len(msg.get('changes') or [])}", flush=True)
        return msg

    def _make_from_chat(self, job_dir: Path, job_id: str, lipsync: bool) -> None:
        code, st = self.render(job_id, lipsync, from_chat=True)
        note = None
        if code != 200 and "재생 중" in str(st.get("error", "")):
            note = "결과 영상을 재생 중이라 바로 만들 수 없어요. 아래 버튼을 누르면 재생을 닫고 만들어요."
        elif code != 200:
            note = f"만들기를 시작하지 못했어요: {st.get('error', code)}"
        elif st.get("state") == "done":
            note = "지금 대본으로 만든 더빙이 이미 있어요. 아래 '▶ 결과 보기'로 볼 수 있어요."
        if note:
            chat_agent.append_message(job_dir, {"role": "agent", "text": note, "action": "status", "time": time.time()})

    def render(self, job_id: str, lipsync: bool, from_chat: bool = False) -> tuple[int, dict]:
        """고친 대본을 소리·입모양에 반영. 대본이 바뀌었으면 목소리 합성부터, 아니면 남은 단계만 이어서."""
        job_dir = JOBS_DIR / job_id
        job = read_json(job_dir / "job.json")
        if not job:
            return 404, {"error": "작업이 없습니다."}
        with self.lock:
            if job_id in self.chat_busy and not from_chat:
                return 409, {"error": "에이전트가 대본을 고치는 중입니다. 끝난 뒤 다시 눌러 주세요."}
            if self.job_in_use(job_id):
                return 409, {"error": "이 구간의 더빙을 이미 만드는 중입니다."}
            st = read_json(job_dir / "state.json") or {}
            body = {"url": job["url"], "start": job.get("start", 0), "end": job.get("end"), "lipsync": lipsync}
            if not chat_agent.script_ready(job_dir):
                body["until"] = "translate"  # 대본이 아직 없으면(앞 단계 실패 등) 대본까지 이어서 하고 다시 멈춘다
            elif chat_agent.script_changed_since_tts(job_dir) or "tts" not in (st.get("done") or []):
                body["from"] = "tts"
            return self.submit(body, from_chat=from_chat)

    def snapshot(self) -> dict:
        with self.lock:
            return {"current": list(self.current) if self.current else None,
                    "queue": [[q[0], q[1]] for q in self.queue]}

    # ------------------------------------------------ 실행
    def _loop(self) -> None:
        while True:
            self.wake.wait(1.0)
            self.wake.clear()
            with self.lock:
                if self.current or not self.queue:
                    continue
                job_id, lipsync, from_stage, until = self.queue.popleft()
                self.current, self.canceled = (job_id, lipsync), False
            self._stop_previews()
            try:
                self._run(job_id, lipsync, from_stage, until)
            except Exception as e:  # 이 스레드가 죽으면 이후 작업이 영영 대기라서 여기서 막는다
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
                    self.current, self.proc = None, None
                self.wake.set()

    def _run(self, job_id: str, lipsync: bool, from_stage: str | None, until: str | None = None) -> None:
        job_dir = JOBS_DIR / job_id
        prog = job_dir / progress_name(lipsync)
        busy_msg = "같은 구간의 이전 작업이 아직 돌고 있습니다(서버를 다시 켜기 전부터). 끝난 뒤 다시 눌러 주세요."
        if live_owner(job_dir):
            d = read_json(prog) or {"stages": []}
            d.update(state="error", error=busy_msg)
            write_json_atomic(prog, d)
            print(f"[건너뜀] {job_id}: 다른 실행기가 이 작업 폴더를 쓰고 있음", flush=True)
            return
        write_json_atomic(prog, {"state": "running", "percent": 0, "stages": [], "detail": "작업 준비 중",
                                 "updated": time.time()})
        cmd = [sys.executable, "-X", "utf8", str(WORKER_SCRIPT), "--job-dir", str(job_dir)]
        if lipsync:
            cmd.append("--lipsync")
        if from_stage:
            cmd += ["--from", from_stage]
        if until:
            cmd += ["--until", until]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        env.pop("CLAUDECODE", None)
        log_path = job_dir / "log.txt"
        print(f"[작업 시작] {job_id} 립싱크={lipsync} from={from_stage}", flush=True)
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"\n\n######## {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
            log.flush()
            # 리눅스(컨테이너)는 worker 를 따로 프로세스 그룹으로 띄워 취소 때 립싱크 하위 프로세스까지 같이 끈다
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(APP_DIR), env=env,
                                    **new_group_kwargs())
            with self.lock:
                self.proc = proc
                if self.canceled:
                    kill_tree(proc.pid)
            rc = proc.wait()
        d = read_json(prog) or {"stages": []}
        if self.canceled:
            d.update(state="canceled", error="취소했습니다.")
            write_json_atomic(prog, d)
        elif rc == EXIT_LOCKED:
            d.update(state="error", error=busy_msg)
            write_json_atomic(prog, d)
        elif rc != 0 and d.get("state") != "error":
            lines = log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            d.update(state="error", error=f"작업이 비정상 종료됐습니다(exit {rc}): {' / '.join(lines[-3:])[-300:]}")
            write_json_atomic(prog, d)
        print(f"[작업 끝] {job_id} 립싱크={lipsync} exit={rc} 상태={d.get('state')}", flush=True)
        self._announce(job_id, lipsync, d)

    def _announce(self, job_id: str, lipsync: bool, d: dict) -> None:
        """작업이 멈추거나 끝나면 대화창에 알린다(사이드 패널이 처음부터 끝까지 대화로 이어지게)."""
        job_dir = JOBS_DIR / job_id
        state = d.get("state")
        if state == "script":
            n = len(chat_agent.load_script(job_dir) or [])
            text = (f"대본이 나왔어요({n}줄). 줄을 누르면 그 위치를 들어 볼 수 있어요. 고칠 곳을 말해 주시고, "
                    "괜찮으면 '이대로 만들어'라고 하거나 아래 버튼을 누르세요.")
        elif state == "done":
            text = f"더빙을 다 만들었어요(입모양 {'O' if lipsync else 'X'}). 아래 '▶ 결과 보기'로 볼 수 있어요."
            failed = (read_json(job_dir / "state.json") or {}).get("tts_failed") or []
            if failed:  # MOSS-TTS 가 세 번 다 빈 소리를 낸 줄(짧은 무음으로 채움)
                text += f" {', '.join(map(str, failed[:10]))}번 줄은 목소리를 만들지 못해 비어 있어요. 그 줄을 조금 고친 뒤 다시 만들어 주세요."
        elif state == "canceled":
            text = "취소했어요."
        elif state == "error":
            text = f"멈췄어요. {d.get('error') or ''}".strip()
        else:
            return
        try:
            chat_agent.append_message(job_dir, {"role": "agent", "text": text, "action": "status", "state": state,
                                                "time": time.time()})
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    # ------------------------------------------------ 시작 전 대화(요구사항 받기)
    def _job_style(self, job_id: str) -> str:
        """시작 전 에이전트에게 보여 줄 그 구간의 번역 요구: 대본이 있으면 지금 대본이 따르는 것, 없으면 요청한 것."""
        job_dir = JOBS_DIR / job_id
        if chat_agent.script_ready(job_dir):
            return chat_agent.current_style(job_dir)
        return ((read_json(job_dir / "job.json") or {}).get("style") or "").strip()

    def _intake_to_existing(self, vid: str, job_id: str, out: dict, msg: dict) -> None:
        """대본이 이미 있는 구간: 대화를 그 작업으로 옮기고, 새 번역 요구가 지금 지침과 다르면 대본 대화로 바로 반영한다."""
        job_dir = JOBS_DIR / job_id
        current = chat_agent.current_style(job_dir)  # 대본 대화의 다시 쓰기·되돌리기까지 따라가는 값
        style = out["style"]
        restyle = bool(style) and style != current
        hand = sum(1 for s in chat_agent.load_script(job_dir) or [] if s.get("edited_in_chat"))
        msg["request"] = {k: out[k] for k in ("start", "end", "lipsync", "style")}
        msg["note"] = "이 구간은 대본이 이미 있어서 그 대본으로 이어 가요."
        go = False
        if restyle and hand:  # 손으로 고친 줄을 말없이 덮지 않는다
            msg["note"] += f" 대화로 직접 고친 줄이 {hand}개 있어서 말투는 아직 바꾸지 않았어요. 바꾸려면 대본 대화에서 다시 말해 주세요."
        elif restyle:
            with self.lock:
                busy = job_id in self.chat_busy or self.job_in_use(job_id)
                if not busy:
                    self.chat_busy[job_id] = {"detail": "번역 요구를 반영하는 중"}
                    go = True
            msg["note"] += (" 말씀하신 번역 요구는 대본 대화로 바로 반영할게요." if go else
                            " 지금 다른 일을 하는 중이라, 번역 요구는 끝난 뒤 대본 대화에서 다시 말해 주세요.")
        text = f"{chat_agent.RESTYLE_PREFIX}{style}"
        try:
            chat_agent.append_message(intake_agent.intake_dir(vid), msg)
            intake_agent.move_to_job(vid, job_dir, {"job_id": job_id, "lipsync": out["lipsync"]})
            if go:
                chat_agent.append_message(job_dir, {"role": "user", "text": text, "time": time.time()})
        except Exception:
            if go:  # _chat_turn 에 넘기기 전에 실패하면 잡아 둔 대화 잠금을 직접 푼다
                with self.lock:
                    self.chat_busy.pop(job_id, None)
            raise
        print(f"[시작 대화] {vid} → 이미 있는 대본 {job_id} 스타일 반영={go}", flush=True)
        if go:
            with self.lock:  # 시작 전 대화는 끝남: 패널이 바로 작업 화면으로 넘어가 진행을 보게
                self.intake_busy.pop(vid, None)
            self._chat_turn(job_id, text, out["lipsync"])  # chat_busy 는 _chat_turn 이 끝나며 비운다

    def intake_view(self, vid: str) -> dict:
        d = intake_agent.view(vid)
        with self.lock:
            busy = self.intake_busy.get(vid)
        d.update(video_id=vid, busy=busy is not None, detail=(busy or {}).get("detail", ""),
                 jobs=[{k: j.get(k) for k in ("job_id", "lipsync", "state", "start", "end")} for j in self.video_jobs(vid)[:6]])
        return d

    def intake_post(self, vid: str, body: dict) -> tuple[int, dict]:
        message = str(body.get("message") or "").strip()
        if not message:
            return 400, {"error": "보낼 말이 비어 있습니다."}
        if len(message) > chat_agent.MAX_MESSAGE_CHARS:
            return 400, {"error": f"한 번에 {chat_agent.MAX_MESSAGE_CHARS}자까지 보낼 수 있습니다."}
        ctx = {k: body.get(k) for k in ("title", "current_time", "duration", "is_live", "platform")}
        with self.lock:
            if vid in self.intake_busy:
                return 409, {"error": "앞의 말을 아직 처리하고 있습니다."}
            self.intake_busy[vid] = {"detail": "생각하는 중"}
        try:
            intake_agent.add_user_message(vid, message)
        except Exception as e:  # noqa: BLE001
            with self.lock:
                self.intake_busy.pop(vid, None)
            return 500, {"error": f"대화 기록을 저장하지 못했습니다: {e}"}
        threading.Thread(target=self._intake_turn, args=(vid, message, ctx), daemon=True).start()
        return 202, {"busy": True}

    def _intake_turn(self, vid: str, message: str, ctx: dict) -> None:
        d = intake_agent.intake_dir(vid)
        try:
            prev = [{"start": j.get("start"), "end": j.get("end"), "lipsync": j.get("lipsync"), "state": j.get("state"),
                     "style": self._job_style(str(j.get("job_id")))}
                    for j in self.video_jobs(vid)[:6]]
            out = intake_agent.run(vid, message, ctx, prev)
            msg = {"role": "agent", "text": out["reply"], "action": out["action"], "time": time.time()}
            if out.get("long_warn"):
                msg["long_warn"] = out["long_warn"]
            if out["action"] != "start":
                chat_agent.append_message(d, msg)
                return
            job_id = job_id_for(vid, out["start"], out["end"])
            if chat_agent.script_ready(JOBS_DIR / job_id):  # 이 구간은 대본이 이미 있음: 다시 돌리지 않고 그 작업으로
                self._intake_to_existing(vid, job_id, out, msg)
                return
            body = {"url": video_url(vid), "start": out["start"], "end": out["end"],
                    "lipsync": out["lipsync"], "style": out["style"], "until": "translate"}
            if self.job_in_use(job_id):  # 같은 구간을 다른 설정(입모양 켬/끔)이 만드는 중: 그 작업의 말투를 건드리지 않는다
                cur_style = ((read_json(JOBS_DIR / job_id / "job.json") or {}).get("style") or "").strip()
                if out["style"] and out["style"] != cur_style:
                    msg.update(action="answer", text=f"{out['reply']}\n\n이 구간은 지금 다른 설정으로 대본을 만드는 중이라 말투 요청을 "
                                                     "바로 반영할 수 없어요. 대본이 나오면 대본 대화에서 말투를 바꿔 주세요.")
                    chat_agent.append_message(d, msg)
                    return
                body.pop("style")  # 말투를 말하지 않았으면 앞 요청의 말투를 그대로 둔다
            code, st = self.submit(body)
            if code != 200:
                msg.update(action="error", text=f"{out['reply']}\n\n시작하지 못했어요: {st.get('error', code)}")
                chat_agent.append_message(d, msg)
                return
            msg["request"] = {k: out[k] for k in ("start", "end", "lipsync", "style")}
            chat_agent.append_message(d, msg)
            intake_agent.move_to_job(vid, JOBS_DIR / st["job_id"], {"job_id": st["job_id"], "lipsync": out["lipsync"]})
            print(f"[시작 대화] {vid} → {st['job_id']} 립싱크={out['lipsync']} 스타일={out['style'][:40]!r}", flush=True)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            try:
                chat_agent.append_message(d, {"role": "agent", "text": f"처리하지 못했어요: {e}"[:500], "action": "error",
                                              "time": time.time()})
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        finally:
            with self.lock:
                self.intake_busy.pop(vid, None)


RUNNER: JobRunner | None = None

PAGE_CSS = """
:root{color-scheme:dark}*{box-sizing:border-box}
body{margin:0;background:#0f0f10;color:#e8e8ea;font:15px/1.5 system-ui,-apple-system,"Malgun Gothic",sans-serif}
a{color:#8ab4ff;text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1100px;margin:0 auto;padding:20px 20px 40px}
h1{font-size:19px;margin:0 0 4px;font-weight:650}.meta{color:#9a9aa2;font-size:13px;margin-bottom:14px}
video{display:block;width:100%;max-height:78vh;background:#000;border-radius:10px}
.links{display:flex;gap:16px;flex-wrap:wrap;margin-top:12px;font-size:14px}
.top{display:flex;justify-content:space-between;align-items:baseline;gap:12px;margin-bottom:16px}
ul.list{list-style:none;margin:0;padding:0;display:grid;gap:8px}
ul.list li{background:#1a1a1d;border-radius:10px;padding:12px 14px}
ul.list .t{font-weight:600}ul.list .m{color:#9a9aa2;font-size:13px}
.empty{color:#9a9aa2;padding:30px 0}
"""


def page(title: str, body: str) -> bytes:
    return (f'<!doctype html><html lang="ko"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>'
            f"<style>{PAGE_CSS}</style></head><body><div class=\"wrap\">{body}</div></body></html>").encode("utf-8")


def fmt_sec(sec) -> str:
    sec = max(0, int(sec or 0))
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def job_info(job_id: str, lipsync: bool) -> dict:
    job_dir = JOBS_DIR / job_id
    job = read_json(job_dir / "job.json") or {}
    st = read_json(job_dir / "state.json") or {}
    start, end = job.get("start", 0), job.get("end")
    vid = job_vid(job_id) or ""
    if vid.startswith("ig."):
        source = video_url(vid)
    else:
        source = f"https://www.youtube.com/watch?v={vid}&t={int(start or 0)}s"
    return {"title": st.get("title") or job_id, "range": f"{fmt_sec(start)}~{fmt_sec(end) if end else '끝'}",
            "lipsync": lipsync, "source": source, "style": (job.get("style") or "").strip()}


def play_page(job_id: str, name: str) -> bytes:
    lipsync = name == result_name(True)
    info = job_info(job_id, lipsync)
    media = f"/media/{job_id}/{name}?t={MEDIA_TOKEN}"
    meta = f"{info['range']} · 입모양 {'O' if lipsync else 'X'}" + (f" · 번역: {info['style']}" if info["style"] else "")
    body = (f'<h1>{html.escape(info["title"])}</h1><div class="meta">{html.escape(meta)}</div>'
            f'<video src="{html.escape(media)}" controls autoplay playsinline></video>'
            f'<div class="links"><a href="{html.escape(media)}&amp;dl=1">영상 파일 받기</a>'
            f'<a href="{html.escape(info["source"])}" target="_blank" rel="noopener noreferrer">원본 영상</a>'
            f'<a href="/">더빙 목록</a></div>')
    return page(f"{info['title']} · 한국어 더빙", body)


def index_page() -> bytes:
    items = []
    for d in JOBS_DIR.iterdir() if JOBS_DIR.is_dir() else []:
        if not (d.is_dir() and JOB_ID_RE.match(d.name)):
            continue
        for lipsync in (True, False):
            f = d / result_name(lipsync)
            if f.is_file():
                items.append((f.stat().st_mtime, d.name, lipsync))
    items.sort(reverse=True)
    rows = []
    for mtime, job_id, lipsync in items[:200]:
        info = job_info(job_id, lipsync)
        href = f"/play/{job_id}/{result_name(lipsync)}?t={MEDIA_TOKEN}"
        made = time.strftime("%m-%d %H:%M", time.localtime(mtime))
        rows.append(f'<li><a class="t" href="{html.escape(href)}">{html.escape(info["title"])}</a>'
                    f'<div class="m">{html.escape(info["range"])} · 입모양 {"O" if lipsync else "X"} · {made}</div></li>')
    listing = f'<ul class="list">{"".join(rows)}</ul>' if rows else '<div class="empty">아직 다 만든 더빙이 없습니다.</div>'
    laptop = laptop_base()
    where = (f'<div class="meta">노트북(같은 Tailscale 계정)에서는 {html.escape(laptop)} 로 엽니다.</div>' if laptop else "")
    body = (f'<div class="top"><h1>한국어 더빙 결과 · {html.escape(socket.gethostname())}</h1>'
            f'<a href="/extension.zip">크롬 확장 받기(이 서버 주소가 들어 있음)</a></div>{where}{listing}')
    return page("한국어 더빙 결과", body)


def laptop_base() -> str | None:
    """다른 기기가 이 PC 를 부를 주소(Tailscale 이 연결돼 있을 때만). MagicDNS 이름이 없으면 Tailscale IP."""
    ts = TAILNET.summary()
    name = ts["name"] or next(iter(ts["ips"]), "") if ts["running"] else ""
    if not name:
        return None
    return f"http://{f'[{name}]' if ':' in name else name}:{PORT}"


def extension_zip(base: str) -> bytes:
    """확장 폴더를 zip 으로. 노트북이 이 서버를 부른 주소(base)를 기본 서버로 넣고, 그 주소를 부를 권한도 매니페스트에 넣는다
    (그래서 노트북에서는 압축을 풀어 올리기만 하면 설정 없이 이 PC 로 간다)."""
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


class Handler(BaseHTTPRequestHandler):
    server_version = "dubapp/0.1"

    def log_message(self, fmt: str, *args) -> None:  # 진행 확인 요청은 너무 많아 찍지 않는다
        if self.command == "GET" and self.path.startswith(("/api/jobs/", "/api/videos/", "/api/health")):
            return
        sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

    def _send_json(self, code: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict | None:
        """본문 JSON 객체. 비었으면 {}, 읽지 못하면 None."""
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None
        if n <= 0:
            return {}
        if n > 65536:
            return None
        try:
            data = json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return None
        return data if isinstance(data, dict) else None

    def _send_html(self, body: bytes, head: bool) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        # 주소에 비밀 값(?t=)이 들어 있으므로 다른 사이트로 가는 링크에 주소를 흘리지 않는다
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; media-src 'self'; "
                                                    "img-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def _allowed(self) -> bool:
        """보낸 기기(이 PC·같은 Tailscale 계정의 기기)와 Host 를 본다. 통과하면 이 요청의 서버 주소를 기억한다."""
        # 컨테이너: 호스트에서 온 요청이 도커 게이트웨이 주소로 들어온다(remote.docker_client_ok)
        gate = DOCKER_GATE if CONTAINER else TAILNET
        ok, why = gate.client_ok(self.client_address[0])
        if ok and any(self.headers.get(k) for k in PROXY_HEADERS):
            # 이 PC 안의 프록시(tailscale serve·funnel 등)를 거친 요청은 127.0.0.1 로 보여 계정 검사를 건너뛰게 되므로 받지 않는다
            ok, why = False, "프록시를 거친 요청은 받지 않습니다(tailscale serve/funnel 대신 Tailscale 주소로 직접 부르세요)."
        if not ok:
            self._send_json(403, {"error": why})
            return False
        host = self.headers.get("Host", "")
        # DNS 리바인딩(남의 도메인이 이 PC 주소로 풀리게 하는 수법) 막기
        if not TAILNET.host_ok(host, LOCAL_HOSTS):
            self._send_json(403, {"error": "허용하지 않는 Host"})
            return False
        # 같은 compose 안 mcp 가 서비스 이름(dub:8765)으로 부르면, 돌려줄 결과 주소는 사람이 여는 호스트 주소로
        REQ.base = f"http://{HOST}:{PUBLIC_PORT}" if host.lower() in EXTRA_HOSTS else f"http://{host.lower()}"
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
            return self._send_json(200, {"ok": True, "name": socket.gethostname(), "tailscale": TAILNET.summary(),
                                         "llm": llm.describe(), **RUNNER.snapshot()})
        if not parts:
            return self._send_html(index_page(), head)
        if parts == ["extension.zip"]:
            base = request_base()
            if base in {f"http://{h}" for h in LOCAL_HOSTS}:
                # 이 PC 에서 받은 zip 을 노트북에 옮겨 쓰는 경우: 127.0.0.1 은 노트북 자신이 되므로 Tailscale 주소를 넣는다
                base = laptop_base() or base
            body = extension_zip(base)
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", 'attachment; filename="extension.zip"')
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head:
                self.wfile.write(body)
            return
        if len(parts) == 3 and parts[:2] == ["api", "jobs"] and JOB_ID_RE.match(parts[2]):
            lipsync = (q.get("lipsync") or ["1"])[0] not in ("0", "false")
            return self._send_json(200, RUNNER.status(parts[2], lipsync))
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "chat" and JOB_ID_RE.match(parts[2]):
            lipsync = (q.get("lipsync") or ["1"])[0] not in ("0", "false")
            return self._send_json(200, RUNNER.chat_view(parts[2], lipsync))
        if len(parts) == 3 and parts[:2] == ["api", "videos"] and VIDEO_ID_RE.match(parts[2]):
            return self._send_json(200, {"jobs": RUNNER.video_jobs(parts[2])})
        if len(parts) == 4 and parts[:2] == ["api", "videos"] and parts[3] == "chat" and VIDEO_ID_RE.match(parts[2]):
            return self._send_json(200, RUNNER.intake_view(parts[2]))
        if len(parts) == 3 and parts[0] == "media" and JOB_ID_RE.match(parts[1]) and parts[2] in RESULT_FILES:
            if not token_ok(q):
                return self._send_json(403, {"error": "결과 주소가 맞지 않습니다(서버가 다시 켜졌으면 더빙 버튼에서 다시 여세요)."})
            dl = f"{parts[1]}_dub.mp4" if (q.get("dl") or [""])[0] == "1" else None
            return self._send_file(JOBS_DIR / parts[1] / parts[2], head, download_name=dl)
        if (len(parts) == 4 and parts[0] == "media" and JOB_ID_RE.match(parts[1]) and parts[2] == "preview"
                and re.fullmatch(r"line_\d{4}\.wav", parts[3])):
            if not token_ok(q):
                return self._send_json(403, {"error": "주소가 맞지 않습니다."})
            return self._send_file(JOBS_DIR / parts[1] / "work" / "preview" / parts[3], head, content_type="audio/wav")
        if len(parts) == 3 and parts[0] == "play" and JOB_ID_RE.match(parts[1]) and parts[2] in RESULT_FILES:
            if not token_ok(q):
                return self._send_html(page("한국어 더빙 결과", '<h1>결과 주소가 맞지 않습니다</h1><div class="meta">더빙 서버가 다시 '
                                            '켜져서 옛 주소가 막혔습니다. <a href="/">더빙 목록</a>에서 다시 여세요.</div>'), head)
            if not (JOBS_DIR / parts[1] / parts[2]).is_file():
                return self._send_html(page("한국어 더빙 결과", '<h1>결과 영상이 없습니다</h1><div class="meta">다시 만드는 중이거나 '
                                            '지워졌습니다. <a href="/">더빙 목록</a></div>'), head)
            return self._send_html(play_page(parts[1], parts[2]), head)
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
        if len(parts) == 4 and parts[:2] == ["api", "videos"] and parts[3] == "chat" and VIDEO_ID_RE.match(parts[2]):
            code, data = RUNNER.intake_post(parts[2], body)
            return self._send_json(code, data)
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "cancel" and JOB_ID_RE.match(parts[2]):
            return self._send_json(200, RUNNER.cancel(parts[2], bool(body.get("lipsync", True))))
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "chat" and JOB_ID_RE.match(parts[2]):
            code, data = RUNNER.chat_post(parts[2], body)
            return self._send_json(code, data)
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "undo" and JOB_ID_RE.match(parts[2]):
            code, data = RUNNER.chat_undo(parts[2])
            return self._send_json(code, data)
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "render" and JOB_ID_RE.match(parts[2]):
            code, data = RUNNER.render(parts[2], bool(body.get("lipsync", True)))
            return self._send_json(code, data)
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "preview" and JOB_ID_RE.match(parts[2]):
            ids = body.get("ids")
            code, data = RUNNER.preview_start(parts[2], ids if isinstance(ids, list) else [])
            return self._send_json(code, data)
        self._send_json(404, {"error": "없는 주소"})

    def _send_file(self, path: Path, head: bool, download_name: str | None = None,
                   content_type: str = "video/mp4") -> None:
        if not path.is_file():
            return self._send_json(404, {"error": "결과 파일이 없습니다."})
        size = path.stat().st_size
        start, end = 0, size - 1
        partial = False
        m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range") or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                s = int(m.group(1))
                e = int(m.group(2)) if m.group(2) else size - 1
                if e >= s:  # 끝이 시작보다 앞인 Range 는 무시하고 전체를 준다(RFC 9110)
                    start, end, partial = s, min(e, size - 1), True
            else:  # 끝에서 N 바이트
                start, partial = max(0, size - int(m.group(2))), True
            if partial and start >= size:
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
        self.send_header("Content-Type", content_type)
        self.send_header("X-Content-Type-Options", "nosniff")
        if download_name:
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(download_name)}")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if head:
            return
        try:
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass  # 영상 탐색 중 브라우저가 끊는 건 정상


def check_tools() -> list[str]:
    return [exe for exe in ("ffmpeg", "ffprobe", "yt-dlp", "claude") if not shutil.which(exe)]


class RemoteServer(ThreadingHTTPServer):
    """원격 모드(모든 주소에서 들음). 이 PC 자신·Tailscale 대역이 아닌 연결은 받자마자 닫는다:
    공유기 안 다른 기기가 연결을 잔뜩 열어도 요청마다 스레드가 뜨지 않게(계정 검사는 그다음 Handler._allowed)."""

    def verify_request(self, request, client_address) -> bool:
        # 이미 아는 다른 계정·태그 기기도 여기서 끊는다(빈 연결을 잔뜩 열어 스레드를 쌓지 못하게, tailscale 은 부르지 않음)
        return in_tailnet_or_local(client_address[0]) and not TAILNET.known_other(client_address[0])

    def server_bind(self) -> None:
        # HTTPServer.server_bind 의 getfqdn('::') 는 느리고, 윈도의 SO_REUSEADDR 은 다른 프로세스와 포트를 나눠 쓰게 해서 건너뜀
        socket.socket.bind(self.socket, self.server_address)
        self.server_name, self.server_port = "localhost", self.server_address[1]


class DualStackServer(RemoteServer):
    """IPv6 '::' 하나로 IPv4 도 받는다(Tailscale 주소는 100.x 와 fd7a:… 둘 다 있다)."""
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
        print(f"[Tailscale] 아직 연결 전입니다({ts['error'] or '로그인 필요'}). 로그인하면 1분 안에 노트북에서도 쓸 수 있습니다"
              "(서버를 다시 켤 필요 없음).")


def main() -> None:
    global RUNNER
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    missing = check_tools()
    if missing:
        print(f"[경고] PATH 에서 찾지 못한 도구: {', '.join(missing)}"
              + ("" if CONTAINER else " (windows-local\\1_install_dubapp.cmd 가 ffmpeg·yt-dlp 를 설치합니다)"))
    ls_missing = latentsync_missing()
    if ls_missing:
        print("[경고] 입모양(LatentSync) 준비가 안 됐습니다. 입모양 없는 더빙은 됩니다."
              + ("" if CONTAINER else " 입모양까지 하려면 windows-local\\1_install_dubapp.cmd 를 실행하세요."))
        for m in ls_missing:
            print(f"    없음: {m}")
    RUNNER = JobRunner()
    # Tailscale 이 깔려 있으면 모든 주소에서 듣는다(누가 보냈는지는 요청마다 Handler._allowed 가 본다).
    # 아직 로그인 전이어도 이렇게 열어 두면 로그인한 뒤 서버를 다시 켜지 않아도 된다.
    remote = bool(TAILNET.exe) and os.environ.get("DUBAPP_REMOTE", "1") != "0" and not CONTAINER
    if remote:
        TAILNET.refresh(min_gap=0)
        TAILNET.on_change = remote_notice
        TAILNET.start_watch()
        try:
            httpd = DualStackServer(("::", PORT), Handler)
        except OSError as e:
            if getattr(e, "winerror", None) == 10048 or e.errno in (98, 10048):  # 포트를 이미 다른 서버가 씀
                raise
            print(f"[경고] IPv6 로 듣지 못해 IPv4 로만 듣습니다: {e}")
            httpd = RemoteServer(("0.0.0.0", PORT), Handler)
    else:
        httpd = ThreadingHTTPServer((BIND, PORT), Handler)
    httpd.daemon_threads = True
    print(f"더빙 서버 준비: http://{HOST}:{PUBLIC_PORT}  (작업 폴더 {JOBS_DIR})")
    if remote:
        remote_notice()
    elif CONTAINER and LOOPBACK_PUBLISHED:
        print(f"[도커] 컨테이너 안 {BIND}:{PORT} 에서 듣고, 이 컨테이너를 띄운 PC 의 http://127.0.0.1:{PUBLIC_PORT} 로만 열려 있습니다.")
    elif CONTAINER:
        print("[도커] compose.yaml 없이 켜져서 컨테이너 안에서 온 요청만 받습니다. 크롬 확장으로 쓰려면 docker compose up 으로 켜 주세요.")
    else:
        print("[Tailscale] 이 PC 에서만 씁니다(" + ("DUBAPP_REMOTE=0" if TAILNET.exe else "Tailscale 이 깔려 있지 않음") + ").")
    print("유튜브 영상·쇼츠, 인스타그램 릴스 오른쪽 아래 '한국어 더빙' 버튼을 누르면 여기서 작업이 돌아갑니다. 끄려면 이 창을 닫으세요.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
