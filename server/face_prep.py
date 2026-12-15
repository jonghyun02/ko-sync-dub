"""립싱크 얼굴 전처리를 미리 돌려 두기(그래프의 병렬 가지).

LatentSync 는 얼굴 검출·랜드마크·정렬(InsightFace)과 입 합성(UNet)을 한 번에 하는데, 앞쪽은 더빙 목소리와
상관없이 원본 영상만 있으면 된다. 그래서 받아쓰기가 끝나면 LatentSync 가상환경의 prep_faces.py 를 따로 띄워
사람이 대본을 보는 동안(그래픽카드가 노는 동안) 얼굴 캐시를 만들고, 립싱크는 run_long.py 에
--face-cache 로 넘겨 그 부분을 건너뛴다. 캐시가 원본과 안 맞으면 립싱크가 알아서 그 자리에서 계산한다.

대본 확인에서 실행기는 끝나므로 전처리는 실행기와 따로 사는 프로세스다. pid 와 생성 시각을
work/face_prep.json 에 적어 두고, 서버의 취소·그래프의 기다림이 그것으로 같은 프로세스인지 확인한다.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Callable

from config import LATENTSYNC_CONFIG, LATENTSYNC_PREP, LATENTSYNC_PY
from jsonio import read_json, write_json_atomic
from winproc import kill_tree, process_start_time, spawn_detached

INFO_FILE = "face_prep.json"
CACHE_SUB = Path("s6_lipsync") / "face_cache"
_STRIP_ENV_KEYS = (
    "VIRTUAL_ENV", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY",
    "LANGSMITH_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
)


def _valid_pid(val: object) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 1:
        return None
    return val



def cache_dir(work: Path) -> Path:
    return work / CACHE_SUB


def min_face_args(st: dict) -> list[str]:
    """작은 화면은 얼굴도 작아서 기준을 낮춘다(360p 강연에서 38%→78%). 립싱크와 같은 값이어야 캐시가 맞는다."""
    side = min(st.get("height", 0), st.get("width") or st.get("height", 0))
    return ["--min-face-w", "24", "--min-face-h", "36"] if 0 < side < 720 else []


def available() -> bool:
    return LATENTSYNC_PY.is_file() and LATENTSYNC_PREP.is_file()


def _live(info: dict | None) -> bool:
    if not isinstance(info, dict) or info.get("start") is None:
        return False
    pid = _valid_pid(info.get("pid"))
    return pid is not None and process_start_time(pid) == info["start"]


def _matches_video(done: dict, video: str) -> bool:
    try:
        resolved = str(Path(video).resolve())
        s = os.stat(resolved)
    except OSError:
        return False
    done_video = str(done.get("video") or "")
    try:
        done_resolved = str(Path(done_video).resolve()) if done_video else ""
    except OSError:
        done_resolved = os.path.abspath(done_video)
    return (os.path.normcase(done_resolved) == os.path.normcase(resolved)
            and done.get("video_size") == s.st_size and done.get("video_mtime_ns") == s.st_mtime_ns)


def state(work: Path, video: str | None = None) -> dict:
    """{"status": done|running|failed|stale|none, ...}. video 를 주면 캐시·실행 중 전처리가 그 영상 것인지도 본다."""
    cdir = cache_dir(work)
    info = read_json(work / INFO_FILE)
    done = read_json(cdir / "done.json")
    prog = read_json(cdir / "progress.json") or {}
    if done:
        if video and not _matches_video(done, video):
            return {"status": "stale", "why": "다른 영상으로 만든 캐시"}
        return {"status": "done", "frames": done.get("n_frames") or prog.get("frames_total"),
                "faces": done.get("n_faces"), "prep_s": done.get("prep_s")}
    if _live(info):
        if video and info.get("video_size") is not None and not _matches_video(info, video):
            return {"status": "stale", "why": "원본 영상이 바뀌어 이전 전처리가 오래됨", "pid": info["pid"]}
        return {"status": "running", "pid": info["pid"], "frames_done": prog.get("frames_done"),
                "frames_total": prog.get("frames_total")}
    if info:
        return {"status": "failed", "why": str(prog.get("error") or "전처리 프로세스가 끝났는데 결과가 없음")[:300]}
    return {"status": "none"}


def launch(work: Path, st: dict, env: dict | None = None) -> dict:
    """전처리를 띄운다(이미 됐거나 돌고 있으면 그대로). 실행기와 따로 살도록 분리해서 띄운다."""
    video = st.get("input_video")
    if not video or not available():
        return {"status": "off", "why": "LatentSync 전처리 도구 없음" if video else "원본 영상 없음"}
    now = state(work, video)
    if now["status"] in ("done", "running"):
        return now
    if now["status"] == "stale":
        kill(work)
    cdir = cache_dir(work)
    try:
        (cdir / "done.json").unlink(missing_ok=True)
    except OSError:
        pass
    shutil.rmtree(cdir, ignore_errors=True)
    cdir.mkdir(parents=True, exist_ok=True)
    resolved_video = str(Path(video).resolve())
    try:
        vstat = os.stat(resolved_video)
    except OSError:
        vstat = None
    cmd = [str(LATENTSYNC_PY), "-u", str(LATENTSYNC_PREP), "--video", resolved_video,
           "--work", str(cdir.resolve()), "--config", LATENTSYNC_CONFIG, *min_face_args(st)]
    env = dict(env or os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    for key in _STRIP_ENV_KEYS:
        env.pop(key, None)
    proc = spawn_detached(cmd, cdir / "prep.log", env)
    info = {"pid": proc.pid, "start": process_start_time(proc.pid), "since": time.time(), "video": resolved_video,
            "video_size": vstat.st_size if vstat else None, "video_mtime_ns": vstat.st_mtime_ns if vstat else None,
            "cmd": cmd[2:]}
    try:
        write_json_atomic(work / INFO_FILE, info)
    except BaseException:
        kill_tree(proc.pid)
        raise
    print(f"[얼굴 전처리] 따로 시작 pid={proc.pid} → {cdir}", flush=True)
    return {"status": "running", "pid": proc.pid}


def wait(work: Path, video: str, timeout_s: float, on_tick: Callable[[dict], None] = lambda s: None,
         poll_s: float = 2.0) -> dict:
    """돌고 있으면 끝날 때까지 기다린다. 결과 상태를 돌려준다(실패해도 예외 없음: 립싱크가 직접 계산)."""
    t0 = time.monotonic()
    while True:
        s = state(work, video)
        if s["status"] == "stale" and s.get("pid"):
            kill(work)
            s["waited_s"] = round(time.monotonic() - t0, 1)
            return s
        if s["status"] != "running":
            s["waited_s"] = round(time.monotonic() - t0, 1)
            return s
        if time.monotonic() - t0 > timeout_s:
            kill(work)
            return {"status": "failed", "why": f"{timeout_s:.0f}초 안에 안 끝나서 멈춤",
                    "waited_s": round(time.monotonic() - t0, 1)}
        on_tick(s)
        time.sleep(poll_s)


def kill(work: Path, wait_s: float = 2.5) -> bool:
    """취소: 이 작업의 전처리 프로세스가 살아 있으면 끄고 종료(VRAM·파일 잠금 해제)를 기다린다."""
    info = read_json(work / INFO_FILE)
    if not _live(info):
        return False
    pid = _valid_pid(info.get("pid"))
    if pid is None:
        return False
    kill_tree(pid)
    deadline = time.monotonic() + max(0.0, float(wait_s))
    while _live(info) and time.monotonic() < deadline:
        time.sleep(0.05)
    return True
