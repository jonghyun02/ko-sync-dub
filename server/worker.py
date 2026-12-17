"""더빙 작업 하나를 끝까지 돌리는 실행기입니다. conda 환경 dub 의 파이썬으로 실행합니다.


<실행 방법 정리>
    python worker.py --job-dir jobs/<작업 id> [--lipsync] [--from translate]


<작업을 처리하는 방식 정리>
단계마다 결과를 state.json 에 적어 두고, 다시 돌리면 끝난 단계는 건너뜁니다.
`--from <단계>` 를 주면 그 단계부터 다시 합니다(예: 번역부터 다시 하려면 translate).
진행 상황은 progress.json 에 쓰고, 서버와 확장이 이 파일을 읽습니다.
단계는 config.STAGES 순서대로 하나씩 돕니다(run_stages).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

from config import (  # noqa: E402
    CLAUDE_MODEL,
    MODELS_DIR,
    GPU_BUSY_MIB,
    JOBS_DIR,
    STAGE_KEYS,
    STAGES,
    VIDDUB_DIR,
    VIDDUB_PY,
    VIDDUB_SCRIPT,
    VIDDUB_WEIGHTS,
    YTDLP_CMD,
    YTDLP_FORMAT,
    YTDLP_SORT,
    progress_name,
    result_name,
    viddub_missing,
)

from jsonio import read_json, replace_file_retry, write_json_atomic  # noqa: E402
from winproc import clear_owner, gpu_used_mib, process_start_time, write_owner  # noqa: E402


# 실행기가 띄우는 다른 환경(앞단·MOSS·VidDub, 저마다 다른 torch·CUDA)에는 이 프로세스가 도중에 바꾼
# 환경변수를 물려주지 않으려고 시작할 때의 환경을 따로 둡니다.
BASE_ENV = dict(os.environ)
GPU_STAGES = {"separate", "asr", "dubsel", "tts", "lipsync"}
EXIT_LOCKED = 3


_LLM_SECRET_KEYS = ("VIRTUAL_ENV", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "LANGSMITH_API_KEY")
_HF_SECRET_KEYS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def _non_llm_env(*, strip_hf: bool = False, **extra: str) -> dict[str, str]:
    """LLM 을 부르지 않는 하위 프로세스(yt-dlp·분리·전사·TTS·립싱크)용 환경: 불필요한 API 키와 VIRTUAL_ENV 를 제거합니다."""
    env = dict(BASE_ENV, **extra)
    for k in _LLM_SECRET_KEYS:
        env.pop(k, None)
    if strip_hf:
        for k in _HF_SECRET_KEYS:
            env.pop(k, None)
    return env


class StageError(RuntimeError):
    """사용자에게 그대로 보여줄 오류."""


def lock_job_dir(job_dir: Path):
    """작업 폴더를 잠급니다. 다른 worker 가 잡고 있으면 None. 잡은 파일은 프로세스가 끝날 때까지 쥐고 있습니다."""
    f = open(job_dir / ".lock", "a+b")
    import fcntl

    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    except OSError:
        # 잠금을 못 쓰는 파일시스템(윈도 폴더를 그대로 붙인 경우 등)은 '다른 실행기가 씀'으로 숨기지 않고 원인을 그대로 올립니다
        f.close()
        raise
    return f


# ---------------------------------------------------------------- 진행 상황

class Progress:
    def __init__(self, job_dir: Path, lipsync: bool):
        self.path = job_dir / progress_name(lipsync)
        self.stages = [
            {"key": k, "label": label, "weight": w, "status": "pending"}
            for k, label, w in STAGES
            if lipsync or k != "lipsync"
        ]
        self.state = "running"
        self.current: str | None = None
        self.frac = 0.0
        self.detail = ""
        self.error: str | None = None
        self.result: str | None = None
        self.started = time.time()
        self._lock = threading.RLock()
        self.write()

    def _stage(self, key: str) -> dict:
        return next(s for s in self.stages if s["key"] == key)

    def label(self, key: str) -> str:
        return self._stage(key)["label"]

    def percent(self) -> float:
        total = sum(s["weight"] for s in self.stages) or 1
        acc = sum(s["weight"] for s in self.stages if s["status"] in ("done", "skipped"))
        if self.current and self._stage(self.current)["status"] == "running":
            acc += self._stage(self.current)["weight"] * max(0.0, min(1.0, self.frac))
        return round(100.0 * acc / total, 1)

    def write(self) -> None:
        with self._lock:
            write_json_atomic(self.path, {
                "state": self.state,
                "stage": self.current,
                "stage_label": self.label(self.current) if self.current else "",
                "detail": self.detail,
                "percent": self.percent() if self.state != "done" else 100.0,
                "stages": [{"key": s["key"], "label": s["label"], "status": s["status"]} for s in self.stages],
                "error": self.error,
                "result": self.result,
                "elapsed_s": round(time.time() - self.started, 1),
                "updated": time.time(),
                "pid": os.getpid(),
            })

    def begin(self, key: str, detail: str = "") -> None:
        with self._lock:
            self.current, self.frac, self.detail = key, 0.0, detail
            self._stage(key)["status"] = "running"
            print(f"\n===== [{key}] {self.label(key)} =====", flush=True)
            self.write()

    def update(self, frac: float | None = None, detail: str | None = None) -> None:
        with self._lock:
            if frac is not None:
                self.frac = frac
            if detail is not None:
                self.detail = detail
            self.write()

    def end(self, key: str, skipped: bool = False) -> None:
        with self._lock:
            self._stage(key)["status"] = "skipped" if skipped else "done"
            if self.current == key:
                self.current = None
            self.frac, self.detail = 0.0, ""
            self.write()

    def fail(self, msg: str) -> None:
        with self._lock:
            self.state, self.error = "error", msg
            if self.current:
                self._stage(self.current)["status"] = "error"
            self.write()

    def finish(self, result_name: str) -> None:
        with self._lock:
            self.state, self.result, self.current, self.detail = "done", result_name, None, ""
            self.write()


# ---------------------------------------------------------------- 도우미

TIMEOUT_RC = 124  # run_streaming 이 시간 초과로 끈 경우의 종료 코드(timeout(1) 과 같은 값)


def _descendant_pids(root: int) -> list[int]:
    """root 아래 모든 자손 프로세스 번호(/proc 의 부모 번호로 찾음). /proc 이 없으면 빈 목록."""
    children: dict[int, list[int]] = {}
    for d in Path("/proc").glob("[0-9]*"):
        try:
            stat = (d / "stat").read_bytes()
            ppid = int(stat[stat.rfind(b")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(int(d.name))
    out, todo = [], [root]
    while todo:
        for c in children.get(todo.pop(), []):
            out.append(c)
            todo.append(c)
    return out


def _kill_proc_tree(proc: subprocess.Popen) -> None:
    """proc 과 그 자손을 끕니다(dubsel 처럼 손자 프로세스를 띄우는 도구용). 실행기 자신의 프로세스 그룹은 건드리지 않습니다."""
    kids = _descendant_pids(proc.pid)
    try:
        proc.kill()
    except OSError:
        pass
    sig = getattr(signal, "SIGKILL", None)
    for pid in kids if sig is not None else []:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def run_streaming(cmd: list[str], on_line=None, cwd: str | None = None, env: dict | None = None,
                  timeout: float | None = None) -> int:
    """하위 프로세스 출력을 로그로 흘리면서 줄마다 on_line 을 부릅니다.
    timeout(초)을 넘기면 프로세스와 그 자손을 끄고 TIMEOUT_RC 를 돌려줍니다."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", cwd=cwd, env=env, bufsize=1)
    assert proc.stdout is not None
    finished = False
    timed_out = threading.Event()
    timer = None
    if timeout:
        def _expire() -> None:
            if proc.poll() is not None:  # 마감과 거의 같은 때 스스로 끝났으면 그 결과를 씁니다
                return
            timed_out.set()
            print(f"[시간 초과] {int(timeout)}초가 지나 하위 프로세스를 끕니다.", flush=True)
            _kill_proc_tree(proc)

        timer = threading.Timer(timeout, _expire)
        timer.daemon = True
        timer.start()
    try:
        for line in proc.stdout:
            print(line.rstrip(), flush=True)
            if on_line:
                try:
                    on_line(line)
                except Exception:
                    pass
        finished = True
    finally:
        if timer is not None:
            timer.cancel()
        proc.stdout.close()
        if not finished and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
    rc = proc.wait()
    return TIMEOUT_RC if timed_out.is_set() and rc != 0 else rc


def ffprobe_json(path: Path) -> dict:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
            env=_non_llm_env(strip_hf=True))
    except subprocess.TimeoutExpired as e:
        raise StageError(f"미디어 분석(ffprobe) 시간 초과: {path.name}") from e
    if out.returncode != 0:
        raise StageError(f"미디어 분석(ffprobe) 실패({path.name}): {(out.stderr or '').strip()[-200:]}")
    try:
        return json.loads(out.stdout or "{}")
    except json.JSONDecodeError as e:
        raise StageError(f"미디어 분석(ffprobe) 출력 파싱 실패({path.name})") from e


# ---------------------------------------------------------------- 단계

def fetch_full_video(job: dict, prog: Progress, *, force: bool = False) -> Path:
    """영상 전체를 받아 영상별로 한 번만 보관합니다.

    유튜브(일반·쇼츠) 모두 job["url"] 로 받습니다(서버가 영상 id 로 만든 주소).
    yt-dlp 의 --download-sections 는 ffmpeg 가 유튜브 주소를 중간부터 읽다가 영상 쪽이
    HTTP 400 으로 끊겨 소리만 남는 일이 있어(2026-12-06 확인) 쓰지 않습니다.
    """
    src_dir = JOBS_DIR / "_src" / job["video_id"]
    full = src_dir / "source.mp4"
    if not force and full.is_file() and full.stat().st_size > 0:
        try:
            probe = ffprobe_json(full)
            kinds = {s.get("codec_type") for s in probe.get("streams", [])}
            if {"video", "audio"} <= kinds:
                prog.update(0.9, "받아 둔 영상 다시 씀")
                return full
        except StageError:
            pass
        print(f"[받기] 캐시 영상이 손상되어 다시 받습니다: {full}", flush=True)
    src_dir.mkdir(parents=True, exist_ok=True)
    # 이전 SIGKILL 취소 등으로 남은 죽은 .dl_<pid> 임시 폴더를 정리합니다
    for stale in src_dir.glob(".dl_*"):
        if stale.is_dir():
            try:
                old_pid = int(stale.name.removeprefix(".dl_"))
            except ValueError:
                old_pid = None
            if old_pid is None or process_start_time(old_pid) is None:
                shutil.rmtree(stale, ignore_errors=True)
    # 중간 취소·병합 실패 때 손상된 source.mp4 가 캐시에 남지 않도록 임시 폴더에 내려받고 검증 뒤 원자적으로 옮깁니다
    tmp_dir = src_dir / f".dl_{os.getpid()}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [*YTDLP_CMD, "--no-playlist", "--newline", "--socket-timeout", "30",
           "-f", YTDLP_FORMAT, "-S", YTDLP_SORT,
           "--merge-output-format", "mp4", "--remux-video", "mp4", "--match-filter", "!is_live",
           "--write-info-json", "-o", str(tmp_dir / "source.%(ext)s")]
    if shutil.which("node"):
        cmd += ["--js-runtimes", "node"]
    cmd.append(job["url"])
    # 영상과 소리를 따로 받으므로 두 번째 파일은 뒤쪽 절반으로 셉니다
    part = {"n": 0, "live": False, "error": ""}

    def on_line(line: str) -> None:
        if "does not pass filter" in line:  # --match-filter !is_live 에 걸리면 받지 않고 exit 0
            part["live"] = True
        if line.startswith("ERROR:"):
            part["error"] = line
        if line.startswith("[download] Destination:"):
            part["n"] += 1
        elif line.startswith("[download]") and "%" in line:
            pct = float(line.split("%")[0].split()[-1])
            base = 0.0 if part["n"] <= 1 else 0.85
            span = 0.85 if part["n"] <= 1 else 0.1
            prog.update(base + span * pct / 100.0, f"받는 중 {pct:.0f}%")

    try:
        rc = run_streaming(cmd, on_line, env=_non_llm_env(strip_hf=True))
        if part["live"]:
            raise StageError("라이브 방송은 더빙할 수 없습니다.")
        if rc != 0:
            why = part["error"].removeprefix("ERROR:").strip()[:200]
            raise StageError(f"yt-dlp 로 영상을 받지 못했습니다(exit {rc}){': ' + why if why else ''}. 로그를 확인하세요.")
        tmp_full = tmp_dir / "source.mp4"
        if not tmp_full.is_file() or tmp_full.stat().st_size == 0:
            got = [p.name for p in tmp_dir.glob("source.*") if not p.name.endswith(".json")]
            raise StageError(f"받은 파일이 mp4 가 아닙니다: {got or '없음'}")
        probe = ffprobe_json(tmp_full)
        kinds = {s.get("codec_type") for s in probe.get("streams", [])}
        if not {"video", "audio"} <= kinds:
            raise StageError(f"받은 파일에 영상과 소리가 다 있지 않습니다: {sorted(k for k in kinds if k)}")
        tmp_info = tmp_dir / "source.info.json"
        if tmp_info.is_file():
            replace_file_retry(tmp_info, src_dir / "source.info.json")
        replace_file_retry(tmp_full, full)
        return full
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def stage_download(job: dict, work: Path, st: dict, prog: Progress, *, force: bool = False) -> None:
    from pipeline.utils import run_ffmpeg

    full = fetch_full_video(job, prog, force=force)
    info_path = full.with_name("source.info.json")
    info = read_json(info_path) if info_path.is_file() else None
    if info:
        st["title"] = info.get("title") or ""
        st["channel"] = info.get("channel") or ""

    start, end = job.get("start") or 0, job.get("end")
    if start > 0 or end:
        prog.update(0.95, "구간 자르는 중")
        out_dir = work / "input"
        out_dir.mkdir(parents=True, exist_ok=True)
        src = out_dir / "source.mp4"
        trim = ["-ss", str(start)] + (["-t", str(end - start)] if end else [])
        run_ffmpeg([*trim, "-i", str(full), "-map", "0:v:0", "-map", "0:a:0",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v", "libx264", "-crf", "17", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(src)],
                   error_context="구간 자르기")
    else:
        src = full
    probe = ffprobe_json(src)
    kinds = {s.get("codec_type") for s in probe.get("streams", [])}
    if not {"video", "audio"} <= kinds:
        raise StageError(f"받은 파일에 영상과 소리가 다 있지 않습니다: {sorted(k for k in kinds if k)}")
    vs = next(s for s in probe["streams"] if s.get("codec_type") == "video")
    st["input_video"] = str(src)
    st["height"] = int(vs.get("height") or 0)
    st["width"] = int(vs.get("width") or 0)
    st["duration"] = float(probe.get("format", {}).get("duration") or 0)
    if st["duration"] <= 0.1:
        raise StageError("자른 구간 길이가 너무 짧습니다(시작 시각이 영상 길이를 넘었는지 확인해 주세요).")
    print(f"받기 끝: {st.get('title')} | {st['height']}p | {st['duration']:.1f}초", flush=True)


def need_front(what: str) -> None:
    from config import front_missing

    lack = front_missing()
    if lack:
        raise StageError(f"{what}에 쓸 앞단 환경이 준비되지 않았습니다. 없음: " + "; ".join(lack))


def run_front(script: Path, args: list[str], device: str, what: str, reasons: dict[int, str] | None = None) -> None:
    """앞단 환경(RoFormer·WhisperX, torch 2.8)의 파이썬으로 분리·받아쓰기 도구를 띄웁니다.
    reasons 는 도구가 일부러 내는 종료 코드별 사용자 안내(예: 받아쓴 문장 없음)."""
    from config import FRONT_PY

    need_front(what)
    cmd = [str(FRONT_PY), "-X", "utf8", "-u", str(script), *args, "--device", device]
    env = _non_llm_env(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""  # 분리 도구는 GPU 가 보이면 스스로 쓰므로 가립니다
    rc = run_streaming(cmd, env=env)
    if rc != 0:
        raise StageError((reasons or {}).get(rc) or f"{what} 단계가 실패했습니다(exit {rc}). 로그를 확인하세요.")


def stage_separate(work: Path, st: dict, device: str, prog: Progress) -> None:
    """원본 소리를 뽑고 Mel-Band RoFormer 로 목소리·배경음을 나눕니다. dubsel 용 목소리는 htdemucs 로 한 번 더 뽑습니다
    (pipeline/separate.py, 앞단 환경)."""
    from config import SEPARATE_SCRIPT, SEPARATOR_MODEL_DIR
    from pipeline.media import stage0_extract_media

    need_front("목소리 분리")  # 소리를 뽑기 전에 먼저 확인
    prog.update(0.05, "소리와 영상 나누는 중")
    raw, silent = stage0_extract_media(Path(st["input_video"]), work)
    out = work / "s1_preprocess" / "roformer"
    (out / "result.json").unlink(missing_ok=True)
    prog.update(0.2, "Mel-Band RoFormer 로 목소리 분리 중")
    run_front(SEPARATE_SCRIPT, ["--input", str(Path(raw).resolve()), "--out", str(out.resolve()),
                                "--model-dir", str(SEPARATOR_MODEL_DIR)], device, "목소리 분리")
    res = read_json(out / "result.json") or {}
    vocals, bgm = Path(res.get("vocals") or ""), Path(res.get("no_vocals") or "")
    if not (vocals.is_file() and bgm.is_file()):
        raise StageError("목소리 분리 결과(vocals.wav·no_vocals.wav)가 없습니다. 로그를 확인하세요.")
    st.update(raw_44k_wav=str(raw), silent_video=str(silent), vocals_wav=str(vocals), bgm_wav=str(bgm),
              separate_engine=res.get("engine"))

    # dubsel(칸 정보·덩어리 나누기)용 목소리: dubsel 설정값이 htdemucs 목소리에 맞춰져 있어 따로 한 번 더 뽑습니다
    from pipeline.config import DUBSEL_SEPARATOR_MODEL

    out_d = work / "s1_preprocess" / "htdemucs"
    (out_d / "result.json").unlink(missing_ok=True)
    prog.update(0.7, f"dubsel 용 목소리 분리 중({DUBSEL_SEPARATOR_MODEL})")
    run_front(SEPARATE_SCRIPT, ["--input", str(Path(raw).resolve()), "--out", str(out_d.resolve()),
                                "--model", DUBSEL_SEPARATOR_MODEL, "--vocals-only",
                                "--model-dir", str(SEPARATOR_MODEL_DIR)], device, "dubsel 용 목소리 분리")
    res_d = read_json(out_d / "result.json") or {}
    dub_vocals = Path(res_d.get("vocals") or "")
    if not dub_vocals.is_file():
        raise StageError("dubsel 용 목소리 분리 결과(s1_preprocess/htdemucs/vocals.wav)가 없습니다. 로그를 확인하세요.")
    st["dubsel_vocals_wav"] = str(dub_vocals)


def stage_diarize(work: Path, st: dict, device: str, prog: Progress) -> Path:
    """Nemotron 3 Diarization 으로 누가 언제 말했는지 구합니다(pipeline/diarize.py, diar 환경). 결과 s2_asr/diar.json."""
    from config import DIAR_AUDIO, DIAR_PY, DIAR_SCRIPT, diar_missing, diar_model

    lack = diar_missing()
    if lack:
        raise StageError("화자 분리 환경이 준비되지 않았습니다(docker/conda/diar.yml 로 만들거나, 화자 분리 없이 하려면 "
                         "DUBAPP_DIARIZE=0). 없음: " + "; ".join(lack))
    audio = st["vocals_wav"] if DIAR_AUDIO == "roformer" else (st.get("raw_44k_wav") or st["vocals_wav"])
    out = work / "s2_asr" / "diar.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    cmd = [str(DIAR_PY), "-X", "utf8", "-u", str(DIAR_SCRIPT), "--audio", str(Path(audio).resolve()),
           "--out", str(out.resolve()), "--model", diar_model(), "--device", device]
    env = _non_llm_env(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    rc = run_streaming(cmd, env=env)
    if rc == 4:
        raise StageError("화자 분리 결과에 말소리 구간이 하나도 없습니다. 이 구간에 말소리가 있는지 확인해 주세요.")
    if rc != 0 or not out.is_file():
        raise StageError(f"화자 분리가 실패했습니다(exit {rc}). 로그를 확인하세요.")
    return out


def stage_asr(work: Path, st: dict, device: str, prog: Progress) -> None:
    """WhisperX large-v3-turbo 받아쓰기 + 낱말 정렬로 줄 시각을 잡고 참고 목소리를 고릅니다(pipeline/transcribe.py, 앞단 환경).
    받아쓰기는 분리 전 원본 소리로(측정한 설정), 참고 목소리는 분리한 목소리에서 자릅니다.
    화자 분리가 켜져 있으면(DUBAPP_DIARIZE, 기본 켬) 먼저 화자를 나누고, 받아쓰기가 줄마다 화자를 붙입니다."""
    from config import ASR_SCRIPT, DIAR_MAX_SPEAKERS, DIARIZE, diar_signature

    out = work / "s2_asr"
    (out / "asr.json").unlink(missing_ok=True)
    extra: list[str] = []
    if DIARIZE:
        prog.update(0.02, "Nemotron 3 로 화자 나누는 중")
        diar = stage_diarize(work, st, device, prog)
        extra = ["--diar", str(diar.resolve()), "--max-speakers", str(DIAR_MAX_SPEAKERS)]
    else:
        (out / "diar.json").unlink(missing_ok=True)  # 끈 상태에서 지난 결과를 읽지 않게
    prog.update(0.1, "WhisperX 로 받아쓰고 낱말 시각 맞추는 중")
    run_front(ASR_SCRIPT, ["--audio", str(Path(st.get("raw_44k_wav") or st["vocals_wav"]).resolve()),
                           "--vocals", str(Path(st["vocals_wav"]).resolve()), "--work", str(work.resolve()), *extra],
              device, "받아쓰기", {3: "받아쓴 영어 문장이 없습니다. 이 구간에 말소리가 있는지 확인해 주세요."})
    res = read_json(out / "asr.json") or {}
    st["diarization"] = diar_signature()
    st["speakers"] = sorted({str(s.get("speaker_id") or "SPEAKER_00") for s in res.get("segments") or []})

    manifest, ref = res.get("segments") or [], Path(res.get("ref_wav") or "")
    if not manifest or not ref.is_file():
        raise StageError("받아쓰기 결과(s2_asr/asr.json)나 참고 목소리가 없습니다. 로그를 확인하세요.")
    st["asr_engine"] = res.get("engine")
    if os.environ.get("DUB_TWO_SPEAKER", "").strip() == "1":  # 실험 기능(기본 꺼짐): 꺼져 있으면 이 경로를 타지 않음
        if DIARIZE:
            # Nemotron 화자 분리가 이미 줄을 나누고 화자별 참고 구간까지 정했으므로 덮어쓰지 않습니다
            print("[경고] DUB_TWO_SPEAKER=1 은 DUBAPP_DIARIZE=1(Nemotron 화자 분리)과 함께 쓰지 않아 건너뜁니다.", flush=True)
        else:
            manifest = two_speaker(work, st, manifest, device)
            st["speakers"] = sorted({str(s.get("speaker_id") or "SPEAKER_00") for s in manifest})
    save_manifest(work, "asr", manifest)
    st["ref_wav"] = str(ref)
    st["segments"] = len(manifest)
    prog.update(0.9, "칸 정보(말한 시간·쉼 자리·음절 수) 만드는 중")
    make_slot(work, st)


def two_speaker(work: Path, st: dict, manifest: list, device: str) -> list:
    """(실험, DUB_TWO_SPEAKER=1 일 때만) 줄마다 speaker_id 를 SPEAKER_00/01 로 붙입니다(pipeline/two_speaker.py, 앞단 환경).
    DUB_SPEAKER_MAP=<json> 이 있으면 화자 나누기 대신 그 표를 씁니다. 실패하면 경고만 남기고 원래 줄(SPEAKER_00)로 계속합니다."""
    from config import PIPELINE_DIR

    tmp = work / "s2_asr" / "two_speaker_manifest.json"
    st.setdefault("warnings", {}).pop("two_speaker", None)
    try:
        for p in (tmp, tmp.with_name(tmp.name + ".bak")):
            p.unlink(missing_ok=True)
        write_json_atomic(tmp, {"segments": manifest})
        spk_map = os.environ.get("DUB_SPEAKER_MAP", "").strip()
        args = ["--manifest", str(tmp.resolve())]
        if spk_map:
            args += ["--map", str(Path(spk_map).resolve())]
        else:
            args += ["--vocals", str(Path(st["vocals_wav"]).resolve()), "--num-speakers", "2"]
        run_front(PIPELINE_DIR / "two_speaker.py", args, device, "2인 화자 붙이기")
        new = (read_json(tmp) or {}).get("segments")
        if not isinstance(new, list) or len(new) != len(manifest):
            raise RuntimeError("결과 줄 수가 받아쓰기 줄 수와 다릅니다.")
        return new
    except Exception as e:  # noqa: BLE001  (실험 기능이라 어떤 실패든 작업을 멈추지 않음)
        msg = f"2인 화자 붙이기 실패 → 한 화자(SPEAKER_00)로 계속합니다: {e}"[:500]
        print(f"[경고] {msg}", flush=True)
        st["warnings"]["two_speaker"] = msg
        return manifest


def dubsel_vocals(st: dict) -> str:
    """dubsel 이 읽을 목소리(1단계의 htdemucs 목소리). 이 기능 전에 분리한 작업이면 분리부터 다시 하라고 알립니다."""
    v = st.get("dubsel_vocals_wav")
    if not v or not Path(v).is_file():
        raise StageError("dubsel 용 목소리(s1_preprocess/htdemucs/vocals.wav)가 없습니다. 분리 단계부터 다시 시작해 주세요.")
    return v


def make_slot(work: Path, st: dict) -> None:
    """받아쓰기 결과(s2_asr/whisperx.json)와 분리한 목소리로 dubsel 칸 정보 s2_asr/01_asr_slot.json 을 만듭니다
    (pipeline/dubsel/dubsel_service/integration/make_slot.py, 앞단 환경). 음성 검출(silero-vad)은 CPU 로 돕니다."""
    from config import FRONT_PY, SLOT_SCRIPT

    out = work / "s2_asr" / "01_asr_slot.json"
    out.unlink(missing_ok=True)  # 지난 결과가 남아 성공처럼 보이지 않게
    cmd = [str(FRONT_PY), "-X", "utf8", "-u", str(SLOT_SCRIPT),
           "--whisperx", str((work / "s2_asr" / "whisperx.json").resolve()),
           "--vocals", str(Path(dubsel_vocals(st)).resolve()), "--out", str(out.resolve())]
    rc = run_streaming(cmd, env=_non_llm_env(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1"))
    if rc != 0 or not out.is_file():
        raise StageError(f"칸 정보(s2_asr/01_asr_slot.json) 만들기가 실패했습니다(exit {rc}). 로그를 확인하세요.")
    st["asr_slot"] = str(out)


# 번역 단계 안의 진행 표시: 번역단이 대본 전체를 한 번에 옮기는 데 시간이 가장 오래 걸립니다
TRANSLATE_STEPS = {
    "translate": (0.05, "대본 전체 번역 중"),
    "ced": (0.60, "검사: 오류가 있는 줄 찾는 중"),
    "cetc": (0.75, "검사: 오류 유형 확인 중"),
    "fix": (0.88, "검사에서 확인된 줄 고치는 중"),
}


def stage_translate(job: dict, work: Path, st: dict, prog: Progress, gen: int) -> None:
    """번역(pipeline/translate): 번역단이 대본을 옮기고, 검사단(CED → CETC → 수정)이 치명적 오류만 고칩니다.
    긴 대본은 구간을 나눠 번역·검수하고, 진행률은 구간 단위로 이어서 보여 줍니다.

    원문 언어는 앞단(전사)이 쓴 언어(pipeline/config.py 의 ASR_LANGUAGE)를 따릅니다. 대사는 다음 단계가 읽는 translated_ko 에 넣고, 검사단 기록(cetc·
    translation_before_revision·asr_suspect)은 그 줄에 같이 남깁니다. 모델에 보낸 프롬프트·답 전문과 토큰·비용은
    work/s3_translate/log.json. 번역은 늘 새로 묻습니다(gen 은 쓰지 않음)."""
    import anthropic

    from llm import KEY_HELP, NO_KEY_HELP
    from pipeline.config import ASR_LANGUAGE
    from pipeline.translate.translator import Claude, TranslateError, run

    manifest = load_manifest(work, "asr")
    if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        raise StageError(NO_KEY_HELP)

    def say(msg: str) -> None:
        print(f"[번역] {msg.strip()}", flush=True)

    chunk_state = [1, 1]  # [지금 구간, 전체 구간]
    shown = [0.0]         # 검사가 절반으로 나뉘어 앞 단계부터 다시 돌 때 진행률이 뒤로 가지 않게

    def on_chunk(idx: int, total: int) -> None:
        chunk_state[0], chunk_state[1] = idx, total

    def on_step(step: str) -> None:
        frac, text = TRANSLATE_STEPS[step]
        idx, total = chunk_state
        if total > 1:
            frac = ((idx - 1) + frac) / total
            text = f"구간 {idx}/{total} · " + ("대본 번역 중" if step == "translate" else text)
        shown[0] = max(shown[0], frac)
        prog.update(shown[0], f"{len(manifest)}문장 {text}" if step == "translate" else text)

    try:
        llm = Claude(model=CLAUDE_MODEL, say=say)
        rows, log = run(llm, manifest, lang=ASR_LANGUAGE, say=say, on_step=on_step,
                        on_chunk=on_chunk)  # 앞단(전사)의 언어
    except TranslateError as e:
        raise StageError(str(e)) from e
    except anthropic.AuthenticationError as e:
        raise StageError(KEY_HELP) from e
    except anthropic.APIError as e:
        raise StageError(f"Claude API 오류: {e}"[:500]) from e

    for r in rows:
        r["translated_ko"] = r.pop("translation_ko")
    out = work / "s3_translate"
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out / "log.json", {"model": CLAUDE_MODEL, "tokens_in": llm.tokens_in,
                                         "tokens_out": llm.tokens_out, "cost_usd": round(llm.cost(), 5), **log})
    (work / "manifest_translate_seg.json").unlink(missing_ok=True)  # 재번역 시 구 dubsel 백업·산출물 제거
    for stale_dubsel in (
        work / "s3b_dubsel" / "dubsel" / "05_script_final.json",
        work / "s3b_dubsel" / "dubsel" / "03_analysis.json",
        work / "s3b_dubsel" / "a_return" / "04_translation.json",
        work / "s3b_dubsel" / "a_return" / "04_translation_failed.json",
        work / "s3b_dubsel" / "bridge_meta.json",
    ):
        stale_dubsel.unlink(missing_ok=True)
    save_manifest(work, "translate", rows)
    chunks_note = f", {log['chunks']}구간" if log.get("chunks", 1) > 1 else ""
    say(f"원문 {log['lang']}{chunks_note}, 검사단이 고른 줄 {len(log.get('ced', []))}개 → 오류로 확인 {len(log.get('cetc', []))}개 "
        f"→ 고친 줄 {len(log.get('before_fix', {}))}개, 비용 약 ${llm.cost():.4f}")


def stage_dubsel(work: Path, st: dict, prog: Progress) -> None:
    """dubsel: 번역 대본을 원본 쉼 자리에 맞춰 덩어리로 나누고 덩어리마다 시작 시점·목표 길이를 정합니다.

    pipeline/dubsel_bridge.py 의 prepare(대본·받아쓰기 → work/s3b_dubsel/ 의 01·refs·04) → dubsel 환경에서
    run_dubsel.py(→ 05_script_final.json) → apply(05 덩어리 → manifest_translate.json) 순서입니다. 목소리는 1단계의
    htdemucs 목소리를 씁니다. 원래 줄 단위 대본은 manifest_translate_seg.json 에 남습니다.

    dubsel 은 길이를 다듬는 단계라, 실패하면(환경·키 없음, Gemini·CometKiwi 오류, 시간 초과) 작업을 멈추지 않고
    원래 줄 단위 번역으로 목소리를 만들며 경고를 남깁니다(DUBAPP_DUBSEL_REQUIRED=1 이면 예전처럼 멈춤)."""
    from config import DUBSEL_REQUIRED

    warnings = st.setdefault("warnings", {})
    warnings.pop("dubsel", None)  # 지난 실행의 경고는 이번 결과로 다시 정합니다
    st.pop("dubsel_skipped", None)
    try:
        st["dubsel_lines"] = _run_dubsel(work, st, prog)
    except Exception as e:  # noqa: BLE001  (실행 파일 오류 등 무엇이든. 취소(SystemExit)는 Exception 이 아니라 그대로 나감)
        if DUBSEL_REQUIRED:
            raise
        _dubsel_fallback(work, st, prog, str(e) if isinstance(e, StageError) else f"{type(e).__name__}: {e}")


def _dubsel_fallback(work: Path, st: dict, prog: Progress, reason: str) -> None:
    """dubsel 이 실패했을 때: 줄 단위 번역 대본을 manifest_translate.json 에 되돌려 두고 경고를 남깁니다."""
    from pipeline import dubsel_bridge as bridge

    try:
        cur = load_manifest(work, "translate")
        if any("dubsel" in r for r in cur):  # 예전 실행이 이미 덩어리 대본을 넣어 두었으면 원래 줄 대본으로
            write_json_atomic(work / "manifest_translate.json", {"segments": bridge._source_manifest(work)})
    except Exception as e:  # noqa: BLE001
        raise StageError(f"{reason} — 원래 번역으로 되돌리지도 못했습니다: {e}"[:500]) from e
    msg = f"길이 맞추기(dubsel)를 건너뛰고 원래 번역으로 목소리를 만들었어요: {reason}"[:300]
    print(f"[경고] {msg}", flush=True)
    st["dubsel_skipped"] = reason[:500]
    st.setdefault("warnings", {})["dubsel"] = msg
    st.pop("dubsel_lines", None)
    prog.update(1.0, "dubsel 건너뜀 · 원래 번역으로 계속")


def _run_dubsel(work: Path, st: dict, prog: Progress) -> int:
    """prepare → run_dubsel.py → apply. 실패하면 StageError. 돌려주는 값은 TTS 줄 수."""
    from config import DUBSEL_PY, DUBSEL_SCRIPT, DUBSEL_SERVICE_DIR, DUBSEL_TIMEOUT_SEC, dubsel_missing
    from pipeline import dubsel_bridge as bridge

    lack = dubsel_missing()
    if lack:
        raise StageError("덩어리 나누기(dubsel)에 쓸 환경이 준비되지 않았습니다. 없음: " + "; ".join(lack))
    env = dict(BASE_ENV, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    for k in ("VIRTUAL_ENV", "ANTHROPIC_API_KEY", "LANGSMITH_API_KEY"):
        env.pop(k, None)
    for k in ("GEMINI_API_KEY", "HF_TOKEN", "OPENAI_API_KEY"):  # 환경변수가 없으면 저장소 맨 위 .env 에서
        if not env.get(k) and (val := bridge.dotenv_value(k)):
            env[k] = val
    if not env.get("GEMINI_API_KEY"):
        raise StageError("덩어리 나누기(dubsel)에 쓸 GEMINI_API_KEY 가 없습니다. .env 에 넣고 서버를 다시 띄워 주세요.")
    if not env.get("HF_TOKEN"):
        print("[dubsel] 주의: HF_TOKEN 이 없습니다. CometKiwi 모델을 아직 받지 않았다면 받기가 실패합니다.", flush=True)

    prog.update(0.05, "dubsel 에 넘길 파일 만드는 중")
    try:
        clip = bridge.prepare(work, Path(dubsel_vocals(st)))
    except Exception as e:  # noqa: BLE001  (어떤 실패든 사용자에게 보여 줄 문장으로)
        raise StageError(f"dubsel 준비가 실패했습니다: {e}"[:500]) from e

    prog.update(0.15, "dubsel 로 덩어리 나누는 중(Gemini·CometKiwi)")
    clip = clip.resolve()
    cmd = [str(DUBSEL_PY), "-X", "utf8", "-u", str(DUBSEL_SCRIPT), "--clip-dir", str(clip),
           "--fixed-time", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())]
    env["RUNS_DIR"] = str(clip / "runs")
    rc = run_streaming(cmd, cwd=str(DUBSEL_SERVICE_DIR), env=env, timeout=DUBSEL_TIMEOUT_SEC)
    if rc == TIMEOUT_RC:
        raise StageError(f"dubsel 이 {DUBSEL_TIMEOUT_SEC}초 안에 끝나지 않았습니다(Gemini·CometKiwi 응답 확인).")
    if rc != 0:
        raise StageError(f"dubsel 이 실패했습니다(exit {rc}). {clip} 의 contract_report_*.json·dubsel/*.log 를 확인하세요.")

    prog.update(0.9, "덩어리 대본을 목소리 단계에 넘기는 중")
    try:
        rows = bridge.apply(work)
    except Exception as e:  # noqa: BLE001  (어떤 실패든 사용자에게 보여 줄 문장으로)
        raise StageError(f"dubsel 결과를 대본에 넣지 못했습니다: {e}"[:500]) from e
    return len(rows)


def stage_tts(work: Path, st: dict, device: str, prog: Progress) -> None:
    """MOSS-TTS 4B 로 대본 전체를 합성합니다(pipeline/tts.py 를 conda 환경 moss 에서 띄움).

    합성 캐시(work/s4_moss)가 있으면 같은 줄은 다시 생성하지 않습니다. device 는 다른 단계와 맞춘 자리(MOSS 는 GPU 만)."""
    from config import (
        MOSS_CODEC,
        MOSS_MODEL,
        MOSS_PY,
        TTS_REF_STRATEGY,
        TTS_REPETITION_PENALTY,
        TTS_SCRIPT,
        TTS_TEMPERATURE,
        TTS_TOP_K,
        TTS_TOP_P,
        moss_missing,
    )

    lack = moss_missing()
    if lack:
        raise StageError("목소리 합성(MOSS-TTS)이 준비되지 않았습니다. 없음: " + "; ".join(lack))
    manifest = load_manifest(work, "translate")
    out = work / "s4_tts"
    out.mkdir(parents=True, exist_ok=True)
    (out / "progress.json").unlink(missing_ok=True)
    cmd = [
        str(MOSS_PY), "-X", "utf8", "-u", str(TTS_SCRIPT),
        "--work", str(work.resolve()),
        "--vocals", str(Path(st["vocals_wav"]).resolve()),
        "--ref", str(Path(st["ref_wav"]).resolve()),
        "--model", MOSS_MODEL,
        "--codec", MOSS_CODEC,
        "--ref-strategy", TTS_REF_STRATEGY,
        "--temperature", str(TTS_TEMPERATURE),
        "--top-p", str(TTS_TOP_P),
        "--top-k", str(TTS_TOP_K),
        "--repetition-penalty", str(TTS_REPETITION_PENALTY),
    ]
    from config import DIARIZE

    if DIARIZE:
        spk_refs = work / "s2_refs" / "speaker_refs.json"
        if not spk_refs.is_file():
            # 받아쓰기 결과(asr.json)의 화자별 구간으로 다시 만듭니다(지워졌을 때 첫 화자 목소리로 넘어가지 않게)
            speakers = (read_json(work / "s2_asr" / "asr.json") or {}).get("speakers") or {}
            if speakers:
                write_json_atomic(spk_refs, {k: {"ref_wav": v.get("ref_wav"), "windows": v.get("windows") or []}
                                             for k, v in speakers.items()})
                print("speaker_refs.json 이 없어 asr.json 의 화자별 구간으로 다시 만들었습니다.", flush=True)
            elif len(st.get("speakers") or []) > 1:
                raise StageError("화자별 참고 구간(s2_refs/speaker_refs.json)이 없습니다. 받아쓰기부터 다시 시작해 주세요.")
        if spk_refs.is_file():
            cmd += ["--speaker-refs", str(spk_refs.resolve())]
    env = _non_llm_env(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    label = {"encode": "참고 목소리 준비", "generate": "대사 생성", "decode": "소리로 바꾸는 중"}
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(2.0):
            d = read_json(out / "progress.json")
            if d:
                prog.update(float(d.get("fraction") or 0.0),
                            f"{label.get(d.get('phase'), '')} {d.get('done', 0)}/{d.get('total', 0)}".strip())

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    prog.update(0.0, "MOSS-TTS 불러오는 중")
    try:
        rc = run_streaming(cmd, env=env)
    finally:
        stop.set()
        t.join(timeout=5)
    res = read_json(out / "result.json") or {}
    rows = {int(r["segment_id"]): r for r in res.get("lines") or []}
    if (
        rc != 0
        or any(
            s["segment_id"] not in rows or not Path(str(rows[s["segment_id"]].get("path") or "")).is_file()
            for s in manifest
        )
    ):
        raise StageError(f"MOSS-TTS 합성이 실패했습니다(exit {rc}). 로그를 확인하세요.")
    for seg in manifest:
        r = rows[seg["segment_id"]]
        seg.update(
            raw_tts_path=r["path"],
            raw_tts_duration_sec=r["duration_sec"],
            duration_ratio=r["duration_ratio"],
            guided_tokens=r.get("guided_tokens"),
            seed=r.get("seed"),
            ref_mode=r.get("ref_mode"),
            ref_rms=r.get("ref_rms"),
            seg_snr_db=r.get("seg_snr_db"),
            tts_engine=res.get("engine"),
        )
    failed = [sid for sid, r in rows.items() if r.get("failed") and sid in {s["segment_id"] for s in manifest}]
    if manifest and len(failed) == len(manifest):
        raise StageError("MOSS-TTS 가 모든 줄에서 빈 소리를 냈습니다.")
    st["tts_failed"] = failed  # 세 번 다 빈 소리가 나온 줄(짧은 무음으로 채움)
    save_manifest(work, "tts", manifest)


def stage_mix(work: Path, st: dict, prog: Progress) -> None:
    from pipeline.mix import stage5_postprocess_and_mux

    manifest = load_manifest(work, "tts")
    mix_wav, dubbed_mp4, manifest_json = stage5_postprocess_and_mux(
        manifest, Path(st["bgm_wav"]), Path(st["silent_video"]), work)
    save_manifest(work, "mix", manifest)
    st.update(final_mix_wav=str(mix_wav), dubbed_mp4=str(dubbed_mp4))
    dub_vocals = work / "s5_post_mix" / "dub_vocals.wav"
    if dub_vocals.is_file():
        st["dub_vocals_wav"] = str(dub_vocals)


def build_dub_vocals(work: Path, st: dict) -> Path:
    """입모양은 배경음 없이 더빙 목소리만으로 움직입니다.

    Stage 5 가 48kHz 타임라인 배치·페이드·라우드니스 정규화를 마쳐 둔 순수 더빙 보컬 스템(s5_post_mix/dub_vocals.wav)이
    있으면 그대로 사용해 마스터 오디오와 타임라인이 100% 일치하게 합니다. 구 작업 폴더에는 세그먼트 합산 폴백을 둡니다.
    """
    out = work / "s6_lipsync" / "dub_vocals.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    stem_str = st.get("dub_vocals_wav")
    stem = Path(stem_str) if stem_str else (work / "s5_post_mix" / "dub_vocals.wav")
    if stem.is_file() and stem.stat().st_size > 44:
        shutil.copyfile(stem, out)
        return out

    import librosa
    import numpy as np
    import soundfile as sf

    bgm_info = sf.info(st["bgm_wav"])
    sr, n = bgm_info.samplerate, bgm_info.frames
    canvas = np.zeros(n, dtype=np.float32)
    for seg in load_manifest(work, "mix"):
        p = work / "s5_post_mix" / f"seg_{seg['segment_id']:04d}_synced.wav"
        y, ysr = sf.read(str(p), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if ysr != sr:
            y = librosa.resample(y, orig_sr=ysr, target_sr=sr)
        start_pos = seg.get("effective_start_sec", seg["start_sec"])
        s = max(0, int(float(start_pos) * sr))
        e = min(n, s + len(y))
        if e > s:
            canvas[s:e] += y[: e - s]
    sf.write(str(out), np.clip(canvas, -0.99, 0.99), sr)
    return out


def make_video25(src: Path, dst: Path) -> Path:
    """입모양 합성에 넣을 25fps 무음 영상."""
    from pipeline.utils import run_ffmpeg

    run_ffmpeg(["-i", str(src), "-map", "0:v:0", "-an", "-r", "25", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(dst)],
               error_context="25fps 영상 만들기", timeout=None)
    return dst


class ShotProgress:
    """VidDub infer_shots.py 의 출력에서 지금까지 만든 프레임 수를 읽습니다(창 번호는 장면마다 0 부터 다시 셉니다)."""

    def __init__(self) -> None:
        self.cuts: list[int] = []
        self.base = self.done = 0

    def feed(self, line: str) -> bool:
        if m := re.match(r"Shot boundaries \[([\d, ]+)\]", line):
            self.cuts = [int(x) for x in m.group(1).split(",")]
        elif m := re.match(r"Finished shot \d+\.\.(\d+)", line):
            self.base = self.done = int(m.group(1))
        elif (m := re.match(r"window \d+: \d+-(\d+)", line)) and self.cuts:
            # 얼굴이 없는 장면은 출력 없이 넘어가므로 실제보다 적게 잡힐 수 있습니다. 다음 장면이 끝나면 맞춰집니다
            stop = next((c for c in self.cuts if c > self.base), self.cuts[-1])
            self.done = max(self.done, min(self.base + int(m.group(1)), stop))
        else:
            return False
        return bool(self.cuts)


def stage_lipsync(work: Path, st: dict, prog: Progress) -> None:
    """VidDub 2스텝으로 장면마다 입모양을 만듭니다(VidDub 환경에서 scripts/infer_shots.py 를 띄움).

    얼굴이 잡히지 않은 프레임은 원본 그대로 둡니다. 화자가 한 명이면 --single-speaker, 둘 이상이면 얼굴이 하나인 프레임만 합성합니다."""
    lack = viddub_missing()
    if lack:
        raise StageError("입모양(VidDub) 준비가 안 됐습니다(가중치를 받거나 입모양을 끄고 만드세요. "
                         "도커는 docker compose logs dub 에서 모델 받기 오류를 봅니다). "
                         "없음: " + "; ".join(lack))
    prog.update(0.0, "더빙 목소리 트랙 만드는 중")
    vocals = build_dub_vocals(work, st)
    out_dir = work / "s6_lipsync"
    prog.update(0.01, "25fps 영상 만드는 중")
    video = make_video25(Path(st["input_video"]), out_dir / "video25.mp4")
    ls_out = out_dir / "lipsync_raw.mp4"
    ls_out.unlink(missing_ok=True)  # 실패했을 때 지난번 결과를 이번 것으로 여기지 않게
    cmd = [str(VIDDUB_PY), "-X", "utf8", "-u", str(VIDDUB_SCRIPT),
           "--model", str(VIDDUB_WEIGHTS / "VidDub"), "--weight-root", str(VIDDUB_WEIGHTS),
           "--video", str(video.resolve()), "--audio", str(vocals.resolve()),
           "--out", str(ls_out.resolve())]
    # 한 사람이면 얼굴이 여럿 잡힌 프레임도 합성(--single-speaker). 화자가 둘 이상이면 얼굴이 하나인 프레임만 합성하고
    # 여럿인 프레임은 원본으로 둡니다(누가 말하는 얼굴인지 고르는 기능은 아직 없음)
    if len(st.get("speakers") or ["SPEAKER_00"]) <= 1:
        cmd.append("--single-speaker")
    env = _non_llm_env(strip_hf=True, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    shots = ShotProgress()

    def on_line(line: str) -> None:
        if shots.feed(line):
            total = shots.cuts[-1]
            prog.update(0.05 + 0.95 * shots.done / total, f"프레임 {shots.done}/{total}")

    prog.update(0.02, "VidDub 불러오는 중")
    rc = run_streaming(cmd, on_line=on_line, cwd=str(VIDDUB_DIR), env=env)
    if rc != 0 or not ls_out.is_file():
        raise StageError(f"VidDub 이 실패했습니다(exit {rc}). 로그를 확인하세요.")
    report = read_json(ls_out.with_suffix(".shots.json")) or {}
    st["lipsync_stats"] = {"frames_total": report.get("frames"), "shots": len(report.get("shots") or []),
                           "frames_with_face": sum(s.get("valid") or 0 for s in report.get("shots") or [])}
    st["lipsync_video"] = str(ls_out)
    video.unlink(missing_ok=True)


def stage_finish(job_dir: Path, st: dict, lipsync: bool) -> str:
    from pipeline.utils import run_ffmpeg

    name = result_name(lipsync)
    part = job_dir / (name + ".part.mp4")
    dst = job_dir / name
    try:
        if lipsync:
            run_ffmpeg(["-i", st["lipsync_video"], "-i", st["final_mix_wav"], "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                        "-shortest", "-movflags", "+faststart",
                        str(part)], error_context="립싱크 영상에 더빙 소리 붙이기")
        else:
            run_ffmpeg(["-i", st["dubbed_mp4"], "-c:v", "copy", "-c:a", "copy", "-movflags", "+faststart",
                        str(part)], error_context="결과 영상 정리")
        replace_file_retry(part, dst)
        return name
    except BaseException:
        part.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------- 상태 파일

def save_manifest(work: Path, key: str, manifest: list) -> None:
    write_json_atomic(work / f"manifest_{key}.json", {"segments": manifest})


def load_manifest(work: Path, key: str) -> list:
    data = read_json(work / f"manifest_{key}.json")
    if data is None or "segments" not in data:
        raise StageError(f"대본 파일(manifest_{key}.json)을 읽지 못했습니다.")
    return data["segments"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", required=True, type=Path)
    ap.add_argument("--lipsync", action="store_true")
    ap.add_argument("--from", dest="from_stage", choices=STAGE_KEYS, default=None)
    args = ap.parse_args()

    from pipeline.utils import configure_windows_console

    configure_windows_console()
    job_dir = args.job_dir.resolve()
    lock = lock_job_dir(job_dir)
    if lock is None:
        print(f"다른 실행기가 {job_dir.name} 를 쓰고 있어서 끝냅니다.", flush=True)
        return EXIT_LOCKED
    write_owner(job_dir, args.lipsync)
    try:
        return run_job(args, job_dir)
    finally:
        clear_owner(job_dir)
        lock.close()


def run_stages(args, job: dict, job_dir: Path, st: dict, prog: Progress, gen: int) -> None:
    """단계를 순서대로 돌립니다. 끝난 단계는 state.json 의 done 으로 건너뛰고, 단계가 끝날 때마다 적어 둡니다."""
    import pipeline.utils

    work = job_dir / "work"
    done: list[str] = st["done"]
    device: str | None = None
    for key in STAGE_KEYS:
        if key == "lipsync" and not args.lipsync:
            continue
        if key in done and key != "finish":
            prog.end(key, skipped=True)
            continue
        prog.begin(key)
        t0 = time.time()
        if key in ("separate", "asr", "tts") and device is None:
            device = pipeline.utils.resolve_device("auto")
            print(f"연산 장치: {device}", flush=True)
        if key == "download":
            stage_download(job, work, st, prog, force=args.from_stage == "download")
        elif key == "separate":
            stage_separate(work, st, device, prog)
        elif key == "asr":
            stage_asr(work, st, device, prog)
        elif key == "translate":
            stage_translate(job, work, st, prog, gen)
        elif key == "dubsel":
            stage_dubsel(work, st, prog)
        elif key == "tts":
            stage_tts(work, st, device, prog)
        elif key == "mix":
            stage_mix(work, st, prog)
        elif key == "lipsync":
            stage_lipsync(work, st, prog)
        elif key == "finish":
            st["result"] = stage_finish(job_dir, st, args.lipsync)
        if key not in done:
            done.append(key)
        write_json_atomic(job_dir / "state.json", st)
        prog.end(key)
        print(f"[{key}] 끝({time.time() - t0:.1f}초)", flush=True)


def run_job(args, job_dir: Path) -> int:
    from pipeline.utils import prepare_directories

    job = read_json(job_dir / "job.json")
    if not job:
        raise RuntimeError(f"job.json 을 읽지 못했습니다: {job_dir / 'job.json'}")
    work = job_dir / "work"
    prepare_directories(MODELS_DIR, work)
    state_path = job_dir / "state.json"
    st = (read_json(state_path) or {}) if state_path.is_file() else {}
    done: list[str] = st.setdefault("done", [])
    if not done:
        # 상태가 없는(처음이거나 상태 파일을 잃은) 작업: 남아 있는 결과 영상은 어떤 설정으로 만든 것인지 알 수 없어 지웁니다
        for lip in (True, False):
            try:
                (job_dir / result_name(lip)).unlink(missing_ok=True)
            except PermissionError:
                print(f"[경고] {result_name(lip)} 가 재생 중이라 지우지 못했습니다(옛 결과로 남음).", flush=True)
    # 화자 설정(켬/끔·모델·규칙 판)이 이 작업을 만든 때와 다르면 받아쓰기부터 다시 합니다
    from config import diar_restart_from, diar_signature, diar_stale

    if "asr" in done and diar_stale(st):
        restart = diar_restart_from(st)
        if not args.from_stage or STAGE_KEYS.index(args.from_stage) > STAGE_KEYS.index(restart):
            print(f"화자 설정이 바뀌어 '{restart}' 단계부터 다시 합니다: {st.get('diarization')} → {diar_signature()}",
                  flush=True)
            args.from_stage = restart
            try:  # 이 쪽(립싱크 켬/끔) 옛 결과도 지웁니다(다른 쪽은 아래 --from 처리에서 지움)
                (job_dir / result_name(args.lipsync)).unlink(missing_ok=True)
            except PermissionError:
                print(f"[경고] {result_name(args.lipsync)} 가 재생 중이라 지우지 못했습니다(옛 결과로 남음).", flush=True)
    if args.from_stage:
        cut = STAGE_KEYS.index(args.from_stage)
        if cut < STAGE_KEYS.index("finish"):
            # 이 쪽 결과도 다시 만들 것이므로 지웁니다(서버를 거치지 않고 --from 으로 직접 돌릴 때도 옛 영상이 남지 않게)
            try:
                (job_dir / result_name(args.lipsync)).unlink(missing_ok=True)
            except PermissionError:
                print(f"[경고] {result_name(args.lipsync)} 가 재생 중이라 지우지 못했습니다(옛 결과로 남음).", flush=True)
        st["done"] = done = [k for k in done if k in STAGE_KEYS and STAGE_KEYS.index(k) < cut]
        if cut < STAGE_KEYS.index("lipsync"):
            # 공용 단계를 다시 하니 다른 쪽(립싱크 켬/끔) 결과는 옛것이 됩니다
            other = not args.lipsync
            try:
                (job_dir / result_name(other)).unlink(missing_ok=True)
                (job_dir / progress_name(other)).unlink(missing_ok=True)
            except PermissionError:
                print(f"[경고] {result_name(other)} 가 재생 중이라 지우지 못했습니다(옛 결과로 남음).", flush=True)
        if cut <= STAGE_KEYS.index("translate"):
            new_gen = max(int(st.get("translate_gen", 0)), int(st.get("gen_max", 0))) + 1
            st["translate_gen"] = st["gen_max"] = new_gen
        # --from 이 어느 단계든 줄어든 done 목록을 디스크에 바로 남겨 중간 실패·취소 후 재시도 시 건너뛰기를 막습니다
        write_json_atomic(state_path, st)
    gen = int(st.get("translate_gen", 0))

    prog = Progress(job_dir, args.lipsync)
    print(f"작업 {job_dir.name} 시작 | {job['url']} | 구간 {job.get('start')}~{job.get('end')} | "
          f"립싱크 {args.lipsync} | 이미 끝난 단계 {done}", flush=True)

    try:
        todo = {s["key"] for s in prog.stages if s["key"] not in done}
        used = gpu_used_mib() if todo & GPU_STAGES else None
        if used is not None and used > GPU_BUSY_MIB:
            raise StageError(f"다른 작업이 GPU 를 쓰고 있습니다(사용 중 {used / 1024:.1f}GB). 끝난 뒤 다시 눌러 주세요.")

        run_stages(args, job, job_dir, st, prog, gen)
        prog.finish(st["result"])
        print(f"\n끝: {job_dir / st['result']} ({time.time() - prog.started:.0f}초)", flush=True)
        return 0
    except Exception as e:  # 사용자에게는 한 줄, 로그에는 전체
        traceback.print_exc()
        msg = str(e) if isinstance(e, StageError) else f"{type(e).__name__}: {e}"
        key = prog.current
        label = prog.label(key) if key else "준비"
        prog.fail(f"{label} 단계 실패: {msg.strip()[:400]}")
        write_json_atomic(state_path, st)
        return 1


if __name__ == "__main__":
    sys.exit(main())
