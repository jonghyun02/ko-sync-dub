"""더빙 작업 하나를 끝까지 돌리는 실행기. 저장소 가상환경(.venv, 도커는 conda 환경 dub) 파이썬으로 실행한다.

    python worker.py --job-dir jobs/<작업 id> [--lipsync] [--from translate]

단계마다 결과를 state.json 에 적어 두고, 다시 돌리면 끝난 단계는 건너뛴다.
`--from <단계>` 를 주면 그 단계부터 다시 한다(예: 번역 스타일만 바꿔 translate 부터).
진행 상황은 progress.json 에 쓰고, 서버와 확장이 이 파일을 읽는다.
단계의 순서·병렬 가지·대본 확인 멈춤은 LangGraph 그래프(job_graph.py)가 정한다.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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
    LATENTSYNC_CKPT,
    LATENTSYNC_CONFIG,
    LATENTSYNC_PY,
    LATENTSYNC_RUNNER,
    STAGE_KEYS,
    STAGES,
    YTDLP_CMD,
    YTDLP_FORMAT,
    YTDLP_SORT,
    latentsync_missing,
    progress_name,
    result_name,
)

from jsonio import read_json, replace_file_retry, write_json_atomic  # noqa: E402
from winproc import clear_owner, gpu_used_mib, process_start_time, write_owner  # noqa: E402


# 실행기가 띄우는 다른 환경(앞단·MOSS·LatentSync, 저마다 다른 torch·CUDA)에는 이 프로세스가 도중에 바꾼 환경변수
# (DLL 폴더를 붙인 PATH 등)를 물려주지 않으려고 시작할 때의 환경을 따로 둔다.
BASE_ENV = dict(os.environ)
GPU_STAGES = {"separate", "asr", "tts", "lipsync"}
EXIT_LOCKED = 3


_LLM_SECRET_KEYS = ("VIRTUAL_ENV", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "LANGSMITH_API_KEY")
_HF_SECRET_KEYS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def _non_llm_env(*, strip_hf: bool = False, **extra: str) -> dict[str, str]:
    """LLM 을 부르지 않는 하위 프로세스(yt-dlp·분리·전사·TTS·립싱크)용 환경: 불필요한 API 키와 VIRTUAL_ENV 를 제거한다."""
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
    """작업 폴더를 잠근다. 다른 worker 가 잡고 있으면 None. 잡은 파일은 프로세스가 끝날 때까지 쥐고 있는다."""
    f = open(job_dir / ".lock", "a+b")
    if os.name == "nt":
        import msvcrt

        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            f.close()
            return None
        return f
    import fcntl  # 도커 컨테이너(리눅스)

    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    except OSError:
        # 잠금을 못 쓰는 파일시스템(윈도 폴더를 그대로 붙인 경우 등)은 '다른 실행기가 씀'으로 숨기지 않고 원인을 그대로 올린다
        f.close()
        raise
    return f


# ---------------------------------------------------------------- 진행 상황

class Progress:
    def __init__(self, job_dir: Path, lipsync: bool, until: str | None = None):
        self.path = job_dir / progress_name(lipsync)
        self.stages = [
            {"key": k, "label": label, "weight": w, "status": "pending"}
            for k, label, w in STAGES
            if lipsync or k != "lipsync"
        ]
        keys = [s["key"] for s in self.stages]
        # 대본까지만 하는 실행은 그 단계까지를 100% 로 보여 준다
        self.counted = keys[: keys.index(until) + 1] if until in keys else keys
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
        counted = [s for s in self.stages if s["key"] in self.counted]
        total = sum(s["weight"] for s in counted) or 1
        acc = sum(s["weight"] for s in counted if s["status"] in ("done", "skipped"))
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

    def pause(self) -> None:
        """대본이 나온 뒤 멈춤: 사용자가 대화로 대본을 다듬고 '이어서'를 누르면 이어서 한다."""
        with self._lock:
            self.state, self.current, self.detail = "script", None, "대본 확인 대기"
            self.write()


# ---------------------------------------------------------------- 도우미

def run_streaming(cmd: list[str], on_line=None, cwd: str | None = None, env: dict | None = None) -> int:
    """하위 프로세스 출력을 로그로 흘리면서 줄마다 on_line 을 부른다."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", cwd=cwd, env=env, bufsize=1)
    assert proc.stdout is not None
    finished = False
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
    return proc.wait()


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
    """영상 전체를 받아 영상별로 한 번만 보관한다.

    유튜브(일반·쇼츠) 모두 job["url"] 로 받는다(서버가 영상 id 로 만든 주소).
    yt-dlp 의 --download-sections 는 ffmpeg 가 유튜브 주소를 중간부터 읽다가 영상 쪽이
    HTTP 400 으로 끊겨 소리만 남는 일이 있어(2026-12-06 확인) 쓰지 않는다.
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
    # 이전 SIGKILL 취소 등으로 남은 죽은 .dl_<pid> 임시 폴더를 정리한다
    for stale in src_dir.glob(".dl_*"):
        if stale.is_dir():
            try:
                old_pid = int(stale.name.removeprefix(".dl_"))
            except ValueError:
                old_pid = None
            if old_pid is None or process_start_time(old_pid) is None:
                shutil.rmtree(stale, ignore_errors=True)
    # 중간 취소·병합 실패 때 손상된 source.mp4 가 캐시에 남지 않도록 임시 폴더에 내려받고 검증 뒤 원자적으로 옮긴다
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
    # 영상과 소리를 따로 받으므로 두 번째 파일은 뒤쪽 절반으로 센다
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
    import face_prep
    from pipeline.utils import run_ffmpeg

    # 전체 영상·구간 영상 모두 --from download 로 원본을 다시 받기 전 기존 얼굴 전처리를 먼저 정리한다
    face_prep.kill(work)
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
    """앞단 환경(RoFormer·WhisperX, torch 2.8)의 파이썬으로 분리·받아쓰기 도구를 띄운다.
    reasons 는 도구가 일부러 내는 종료 코드별 사용자 안내(예: 받아쓴 문장 없음)."""
    from config import FRONT_PY

    need_front(what)
    cmd = [str(FRONT_PY), "-X", "utf8", "-u", str(script), *args, "--device", device]
    env = _non_llm_env(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""  # 분리 도구는 GPU 가 보이면 스스로 쓰므로 가린다
    rc = run_streaming(cmd, env=env)
    if rc != 0:
        raise StageError((reasons or {}).get(rc) or f"{what} 단계가 실패했습니다(exit {rc}). 로그를 확인하세요.")


def stage_separate(work: Path, st: dict, device: str, prog: Progress) -> None:
    """원본 소리를 뽑고 Mel-Band RoFormer 로 목소리·배경음을 나눈다(pipeline/separate.py, 앞단 환경)."""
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


def stage_asr(work: Path, st: dict, device: str, prog: Progress) -> None:
    """WhisperX large-v3-turbo 받아쓰기 + 낱말 정렬로 줄 시각을 잡고 참고 목소리를 고른다(pipeline/transcribe.py, 앞단 환경).
    받아쓰기는 분리 전 원본 소리로(측정한 설정), 참고 목소리는 분리한 목소리에서 자른다."""
    from config import ASR_SCRIPT

    out = work / "s2_asr"
    (out / "asr.json").unlink(missing_ok=True)
    prog.update(0.1, "WhisperX 로 받아쓰고 낱말 시각 맞추는 중")
    run_front(ASR_SCRIPT, ["--audio", str(Path(st.get("raw_44k_wav") or st["vocals_wav"]).resolve()),
                           "--vocals", str(Path(st["vocals_wav"]).resolve()), "--work", str(work.resolve())],
              device, "받아쓰기", {3: "받아쓴 영어 문장이 없습니다. 이 구간에 말소리가 있는지 확인해 주세요."})
    res = read_json(out / "asr.json") or {}
    manifest, ref = res.get("segments") or [], Path(res.get("ref_wav") or "")
    if not manifest or not ref.is_file():
        raise StageError("받아쓰기 결과(s2_asr/asr.json)나 참고 목소리가 없습니다. 로그를 확인하세요.")
    st["asr_engine"] = res.get("engine")
    save_manifest(work, "asr", manifest)
    st["ref_wav"] = str(ref)
    st["segments"] = len(manifest)


# 번역 단계 안의 진행 표시: 번역단이 대본 전체를 한 번에 옮기는 데 시간이 가장 오래 걸린다
TRANSLATE_STEPS = {
    "translate": (0.05, "대본 전체 번역 중"),
    "ced": (0.60, "검사: 오류가 있는 줄 찾는 중"),
    "cetc": (0.75, "검사: 오류 유형 확인 중"),
    "fix": (0.88, "검사에서 확인된 줄 고치는 중"),
}


def stage_translate(job: dict, work: Path, st: dict, prog: Progress, gen: int) -> None:
    """번역(pipeline/translate): 번역단이 대본 전체를 한 번에 옮기고, 검사단(CED → CETC → 수정)이 치명적 오류만 고친다.

    원문 언어는 앞단(전사)이 쓴 언어(pipeline/config.py 의 ASR_LANGUAGE)를 따른다. 대사는 다음 단계가 읽는 translated_ko 에 넣고, 검사단 기록(cetc·
    translation_before_revision·asr_suspect)은 그 줄에 같이 남긴다. 모델에 보낸 프롬프트·답 전문과 토큰·비용은
    work/s3_translate/log.json. 번역은 늘 새로 묻는다(gen 은 쓰지 않음)."""
    import anthropic

    from llm import KEY_HELP, NO_KEY_HELP
    from pipeline.config import ASR_LANGUAGE
    from pipeline.translate.translator import Claude, TranslateError, run

    manifest = load_manifest(work, "asr")
    if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        raise StageError(NO_KEY_HELP)

    def say(msg: str) -> None:
        print(f"[번역] {msg.strip()}", flush=True)

    def on_step(step: str) -> None:
        frac, text = TRANSLATE_STEPS[step]
        prog.update(frac, f"{len(manifest)}문장 {text}" if step == "translate" else text)

    try:
        llm = Claude(model=CLAUDE_MODEL, say=say)
        rows, log = run(llm, manifest, lang=ASR_LANGUAGE, say=say, on_step=on_step)  # 앞단(전사)의 언어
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
    say(f"원문 {log['lang']}, 검사단이 고른 줄 {len(log.get('ced', []))}개 → 오류로 확인 {len(log.get('cetc', []))}개 "
        f"→ 고친 줄 {len(log.get('before_fix', {}))}개, 비용 약 ${llm.cost():.4f}")


def stage_tts(work: Path, st: dict, device: str, prog: Progress, *, lipsync: bool = True) -> None:
    """MOSS-TTS 4B 로 대본 전체를 합성한다(pipeline/tts.py 를 MOSS 가상환경에서 띄움).

    합성 캐시(work/s4_moss)가 있으면 같은 줄은 다시 생성하지 않는다. device 는 다른 단계와 맞춘 자리(MOSS 는 GPU 만)."""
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
    # 대본 확인 동안 띄워 둔 얼굴 전처리가 아직 GPU 를 쓰고 있으면:
    # lipsync=False 면 불필요하므로 즉시 끄고, lipsync=True 면 끝나길 기다리거나(running) 오래된 전처리(stale)를 끈다.
    if st.get("input_video"):
        import face_prep

        if not lipsync:
            face_prep.kill(work)
        else:
            fp = face_prep.state(work, st["input_video"])
            if fp.get("status") == "running":
                st["face_prep"] = face_prep_wait(work, st, prog)
            elif fp.get("status") == "stale" and fp.get("pid"):
                face_prep.kill(work)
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


def face_prep_launch(work: Path, st: dict) -> dict:
    """얼굴 전처리를 따로 띄운다(face_prep.py, 이미 됐거나 돌고 있으면 그대로). 그래프의 face_prep_start·face_prep 가 부른다."""
    import face_prep

    env = _non_llm_env(HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    return face_prep.launch(work, st, env)


def face_prep_wait(work: Path, st: dict, prog: Progress | None = None) -> dict:
    """립싱크 직전: 전처리가 돌고 있으면 끝나기를 기다린다(안 돌았으면 기다리지 않고 립싱크가 직접 계산)."""
    import face_prep

    if not st.get("input_video"):
        return {"status": "off"}
    timeout = max(900.0, 4.0 * float(st.get("duration") or 0))

    def tick(s: dict) -> None:
        if prog is not None and s.get("frames_total"):
            prog.update(0.0, f"얼굴 전처리 마무리 기다리는 중 {s.get('frames_done') or 0}/{s['frames_total']}")

    return face_prep.wait(work, st["input_video"], timeout, on_tick=tick)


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
    """입모양은 배경음 없이 더빙 목소리만으로 움직인다.

    Stage 5 가 48kHz 타임라인 배치·페이드·라우드니스 정규화를 마쳐 둔 순수 더빙 보컬 스템(s5_post_mix/dub_vocals.wav)이
    있으면 그대로 사용해 마스터 오디오와 타임라인이 100% 일치하게 한다. 구 작업 폴더에는 세그먼트 합산 폴백을 둔다.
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


def stage_lipsync(work: Path, st: dict, prog: Progress) -> None:
    lack = latentsync_missing() + ([] if LATENTSYNC_RUNNER.is_file() else [f"립싱크 실행 도구: {LATENTSYNC_RUNNER}"])
    if lack:
        raise StageError("입모양(LatentSync) 준비가 안 됐습니다(가중치를 받거나 입모양을 끄고 만드세요. "
                         "도커는 docker compose logs dub 에서 모델 받기 오류를 봅니다). "
                         "없음: " + "; ".join(lack))
    # 대본 확인 동안(또는 목소리 합성과 나란히) 따로 돌던 얼굴 전처리가 아직이면 끝나기를 기다린다
    st["face_prep"] = face_prep_wait(work, st, prog)
    print(f"[얼굴 전처리] {st['face_prep']}", flush=True)
    prog.update(0.0, "더빙 목소리 트랙 만드는 중")
    vocals = build_dub_vocals(work, st)
    ls_work = work / "s6_lipsync" / "latentsync"
    if ls_work.exists():
        shutil.rmtree(ls_work)
    ls_work.mkdir(parents=True)
    ls_out = work / "s6_lipsync" / "lipsync_raw.mp4"
    import face_prep

    # 얼굴 전처리 캐시가 있으면 --face-cache 로 넘긴다(맞지 않으면 실행기가 그 자리에서 계산한다)
    cache = face_prep.cache_dir(work)
    use_cache = (cache / "done.json").is_file()
    cmd = [str(LATENTSYNC_PY), "-u", str(LATENTSYNC_RUNNER),
           "--video", str(Path(st["input_video"]).resolve()), "--audio", str(vocals.resolve()),
           "--out", str(ls_out.resolve()), "--work", str(ls_work.resolve()),
           "--config", LATENTSYNC_CONFIG, "--ckpt", LATENTSYNC_CKPT]
    if use_cache:
        cmd += ["--face-cache", str(cache.resolve())]
    # 작은 화면은 얼굴도 작아서 기준을 낮춘다(360p 강연에서 38%→78%). 세로 영상(쇼츠)은 가로 폭이 짧은 변
    cmd += face_prep.min_face_args(st)
    env = _non_llm_env(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1")

    stop = threading.Event()

    def watch() -> None:
        p = ls_work / "progress.json"
        while not stop.wait(2.0):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            tot, done = d.get("frames_total") or 0, d.get("frames_done") or 0
            if tot:
                eta = d.get("eta_s")
                left = f", 남은 시간 약 {max(1, round(eta / 60))}분" if eta else ""
                prog.update(0.05 + 0.95 * done / tot, f"프레임 {done}/{tot}{left}")

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    prog.update(0.02, "LatentSync 1.5 불러오는 중")
    try:
        rc = run_streaming(cmd, env=env)
    finally:
        stop.set()
        t.join(timeout=5)
    if rc != 0 or not ls_out.is_file():
        raise StageError(f"LatentSync 가 실패했습니다(exit {rc}). 로그를 확인하세요.")
    try:
        d = json.loads((ls_work / "progress.json").read_text(encoding="utf-8"))
        st["lipsync_stats"] = {k: d.get(k) for k in ("frames_total", "frames_synced", "frames_passthrough",
                                                      "face_cache")}
    except Exception:
        pass
    st["lipsync_video"] = str(ls_out)
    shutil.rmtree(ls_work, ignore_errors=True)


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
    ap.add_argument("--until", dest="until_stage", choices=["translate"], default=None,
                    help="이 단계까지 하고 멈춤(대본 확인용, translate 만 지원)")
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
    if args.from_stage:
        cut = STAGE_KEYS.index(args.from_stage)
        st["done"] = done = [k for k in done if k in STAGE_KEYS and STAGE_KEYS.index(k) < cut]
        if cut < STAGE_KEYS.index("lipsync"):
            # 공용 단계를 다시 하니 다른 쪽(립싱크 켬/끔) 결과는 옛것이 된다
            other = not args.lipsync
            try:
                (job_dir / result_name(other)).unlink(missing_ok=True)
                (job_dir / progress_name(other)).unlink(missing_ok=True)
            except PermissionError:
                print(f"[경고] {result_name(other)} 가 재생 중이라 지우지 못했습니다(옛 결과로 남음).", flush=True)
        if cut <= STAGE_KEYS.index("translate"):
            new_gen = max(int(st.get("translate_gen", 0)), int(st.get("gen_max", 0))) + 1
            st["translate_gen"] = st["gen_max"] = new_gen
        # --from 이 어느 단계든 줄어든 done 목록을 디스크에 바로 남겨 중간 실패·취소 후 재시도 시 건너뛰기를 막는다
        write_json_atomic(state_path, st)
    gen = int(st.get("translate_gen", 0))

    prog = Progress(job_dir, args.lipsync, args.until_stage)
    print(f"작업 {job_dir.name} 시작 | {job['url']} | 구간 {job.get('start')}~{job.get('end')} | "
          f"립싱크 {args.lipsync} | 이미 끝난 단계 {done}", flush=True)

    import job_graph
    import tracing

    tracing.set_sink(work / "trace.jsonl")
    ctx = job_graph.JobCtx(ns=sys.modules[__name__], job=job, job_dir=job_dir, st=st, prog=prog, gen=gen)
    try:
        keys = [s["key"] for s in prog.stages]
        if args.until_stage in keys:  # 멈출 단계까지만 할 일로 본다(대본까지는 GPU 를 짧게만 씀)
            keys = keys[: keys.index(args.until_stage) + 1]
        todo = {k for k in keys if k not in done}
        used = gpu_used_mib() if todo & GPU_STAGES else None
        if used is not None and used > GPU_BUSY_MIB:
            raise StageError(f"다른 작업이 GPU 를 쓰고 있습니다(사용 중 {used / 1024:.1f}GB). 끝난 뒤 다시 눌러 주세요.")

        out = job_graph.run(ctx, lipsync=args.lipsync, until=args.until_stage, from_stage=args.from_stage)
        print(f"[그래프] 지나간 노드: {' → '.join(out['log'])}", flush=True)
        if out["paused"]:
            return 0
        prog.finish(st["result"])
        print(f"\n끝: {job_dir / st['result']} ({time.time() - prog.started:.0f}초)", flush=True)
        return 0
    except Exception as e:  # 사용자에게는 한 줄, 로그에는 전체
        traceback.print_exc()
        try:
            import face_prep

            face_prep.kill(work)  # 실패 시 분리 실행된 얼굴 전처리가 GPU/CPU 를 붙잡지 않게 정리
        except Exception:
            pass
        msg = str(e) if isinstance(e, StageError) else f"{type(e).__name__}: {e}"
        key = ctx.current
        label = prog.label(key) if key else "준비"
        prog.fail(f"{label} 단계 실패: {msg.strip()[:400]}")
        ctx.save()
        return 1


if __name__ == "__main__":
    sys.exit(main())
