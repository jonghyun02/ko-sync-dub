"""더빙 작업 하나를 끝까지 돌리는 실행기. dubpipe 가상환경 파이썬으로 실행한다.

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
    DUBPIPE_DIR,
    GPU_BUSY_MIB,
    JOBS_DIR,
    LATENTSYNC_CKPT,
    LATENTSYNC_CONFIG,
    LATENTSYNC_PY,
    LATENTSYNC_RUNNER,
    LATENTSYNC_RUNNER_CACHED,
    STAGE_KEYS,
    STAGES,
    IG_COOKIES,
    YTDLP_CMD,
    YTDLP_FORMAT,
    YTDLP_SORT,
    latentsync_missing,
    progress_name,
    result_name,
)

from jsonio import write_json_atomic  # noqa: E402
from winproc import clear_owner, write_owner  # noqa: E402

sys.path.insert(0, str(DUBPIPE_DIR))

# dubpipe 2단계가 PATH 앞에 자기 CUDA DLL 폴더를 끼워 넣는다. LatentSync(다른 torch·CUDA)에는
# 그 PATH 를 물려주지 않으려고 시작할 때의 환경을 따로 둔다.
BASE_ENV = dict(os.environ)
GPU_STAGES = {"separate", "asr", "tts", "tts_qa", "lipsync"}
EXIT_LOCKED = 3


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
        self._lock = threading.Lock()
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
        self.current, self.frac, self.detail = key, 0.0, detail
        self._stage(key)["status"] = "running"
        print(f"\n===== [{key}] {self.label(key)} =====", flush=True)
        self.write()

    def update(self, frac: float | None = None, detail: str | None = None) -> None:
        if frac is not None:
            self.frac = frac
        if detail is not None:
            self.detail = detail
        self.write()

    def end(self, key: str, skipped: bool = False) -> None:
        self._stage(key)["status"] = "skipped" if skipped else "done"
        self.frac, self.detail = 0.0, ""
        self.write()

    def fail(self, msg: str) -> None:
        self.state, self.error = "error", msg
        if self.current:
            self._stage(self.current)["status"] = "error"
        self.write()

    def finish(self, result_name: str) -> None:
        self.state, self.result, self.current, self.detail = "done", result_name, None, ""
        self.write()

    def pause(self) -> None:
        """대본이 나온 뒤 멈춤: 사용자가 대화로 대본을 다듬고 '만들기'를 누르면 이어서 한다."""
        self.state, self.current, self.detail = "script", None, "대본 확인 대기"
        self.write()


# ---------------------------------------------------------------- 도우미

def run_streaming(cmd: list[str], on_line=None, cwd: str | None = None, env: dict | None = None) -> int:
    """하위 프로세스 출력을 로그로 흘리면서 줄마다 on_line 을 부른다."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", cwd=cwd, env=env, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line.rstrip(), flush=True)
        if on_line:
            try:
                on_line(line)
            except Exception:
                pass
    return proc.wait()


def ffprobe_json(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    return json.loads(out.stdout or "{}")


def gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


# ---------------------------------------------------------------- 단계

def fetch_full_video(job: dict, prog: Progress) -> Path:
    """영상 전체를 받아 영상별로 한 번만 보관한다.

    유튜브(일반·쇼츠)와 인스타그램 릴스 모두 job["url"] 로 받는다(서버가 영상 id 로 만든 주소).
    yt-dlp 의 --download-sections 는 ffmpeg 가 유튜브 주소를 중간부터 읽다가 영상 쪽이
    HTTP 400 으로 끊겨 소리만 남는 일이 있어(2026-12-06 확인) 쓰지 않는다.
    """
    src_dir = JOBS_DIR / "_src" / job["video_id"]
    full = src_dir / "source.mp4"
    if full.is_file():
        prog.update(0.9, "받아 둔 영상 다시 씀")
        return full
    src_dir.mkdir(parents=True, exist_ok=True)
    instagram = str(job["video_id"]).startswith("ig.")
    cmd = [*YTDLP_CMD, "--no-playlist", "--newline", "-f", YTDLP_FORMAT, "-S", YTDLP_SORT,
           "--merge-output-format", "mp4", "--remux-video", "mp4", "--match-filter", "!is_live",
           "--write-info-json", "-o", str(src_dir / "source.%(ext)s")]
    cookie_note = ""
    if instagram:
        # 여러 장 게시물은 받은 뒤 막는다(아래). 그 전에 같은 파일 이름으로 여러 개를 겹쳐 받지 않게 첫 장만
        cmd += ["--playlist-items", "1"]
        if IG_COOKIES and Path(IG_COOKIES).is_file():
            cmd += ["--cookies", IG_COOKIES]
        elif IG_COOKIES:
            cookie_note = f" (DUBAPP_IG_COOKIES 에 적은 파일이 없습니다: {IG_COOKIES})"
    if shutil.which("node"):
        cmd += ["--js-runtimes", "node"]
    cmd.append(job["url"])
    # 영상과 소리를 따로 받으므로 두 번째 파일은 뒤쪽 절반으로 센다
    part = {"n": 0, "live": False, "login": False, "playlist": False, "error": ""}

    def on_line(line: str) -> None:
        if "does not pass filter" in line:  # --match-filter !is_live 에 걸리면 받지 않고 exit 0
            part["live"] = True
        if line.startswith("[download] Downloading playlist:"):  # 인스타 여러 장(사진·영상 묶음) 게시물
            part["playlist"] = True
        if line.startswith("ERROR:"):
            part["error"] = line
            # 인스타가 로그인을 요구하면 yt-dlp 오류 끝에 '--cookies' 안내가 붙는다(비공개 계정, 익명 접근 한도 등)
            low = line.lower()
            if "--cookies" in line or "rate-limit" in low or "log in" in low or "login" in low or "registered users" in low:
                part["login"] = True
        if line.startswith("[download] Destination:"):
            part["n"] += 1
        elif line.startswith("[download]") and "%" in line:
            pct = float(line.split("%")[0].split()[-1])
            base = 0.0 if part["n"] <= 1 else 0.85
            span = 0.85 if part["n"] <= 1 else 0.1
            prog.update(base + span * pct / 100.0, f"받는 중 {pct:.0f}%")

    rc = run_streaming(cmd, on_line)
    if part["live"]:
        raise StageError("라이브 방송은 더빙할 수 없습니다.")
    if instagram and part["playlist"]:
        # 첫 장만 받았으므로 사용자가 보던 장과 다를 수 있고, 첫 장이 사진이면 받기부터 실패한다. 받은 것은 남기지 않는다.
        for p in src_dir.glob("source.*"):
            p.unlink(missing_ok=True)
        raise StageError("여러 장(사진·영상 묶음) 게시물은 아직 더빙할 수 없습니다. 릴스나 영상 하나만 있는 게시물에서 해 주세요.")
    if rc != 0 and instagram and part["login"]:
        raise StageError("인스타그램이 로그인을 요구해서 받지 못했습니다(비공개 계정이거나 익명 접근 한도). 잠시 뒤 다시 시도하거나, "
                         "브라우저에서 cookies.txt 를 내보내 환경변수 DUBAPP_IG_COOKIES 에 경로를 넣고 서버를 다시 켜세요."
                         + cookie_note)
    if rc != 0:
        why = part["error"].removeprefix("ERROR:").strip()[:200]
        raise StageError(f"yt-dlp 로 영상을 받지 못했습니다(exit {rc}){': ' + why if why else ''}. 로그를 확인하세요.")
    if not full.is_file():
        got = [p.name for p in src_dir.glob("source.*") if not p.name.endswith(".json")]
        raise StageError(f"받은 파일이 mp4 가 아닙니다: {got or '없음'}")
    return full


def stage_download(job: dict, work: Path, st: dict, prog: Progress) -> None:
    from libs.utils import run_ffmpeg

    full = fetch_full_video(job, prog)
    info_path = full.with_name("source.info.json")
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        st["title"] = info.get("title") or ""
        st["channel"] = info.get("channel") or ""
        caption = (info.get("description") or "").strip().splitlines()
        if str(job["video_id"]).startswith("ig.") and caption:  # 인스타 제목은 'Video by <계정>' 뿐이라 글 첫 줄을 쓴다
            who = info.get("channel") or info.get("uploader") or ""
            st["title"] = f"{who} · {caption[0][:80]}" if who else caption[0][:80]

    start, end = job.get("start") or 0, job.get("end")
    if start > 0 or end:
        prog.update(0.95, "구간 자르는 중")
        out_dir = work / "input"
        out_dir.mkdir(parents=True, exist_ok=True)
        src = out_dir / "source.mp4"
        trim = ["-ss", str(start)] + (["-t", str(end - start)] if end else [])
        run_ffmpeg([*trim, "-i", str(full), "-map", "0:v:0", "-map", "0:a:0",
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
    print(f"받기 끝: {st.get('title')} | {st['height']}p | {st['duration']:.1f}초", flush=True)


def stage_separate(work: Path, st: dict, device: str, prog: Progress) -> None:
    from libs.stage0_media import stage0_extract_media
    from libs.stage1_vocals import stage1_separate_vocals

    prog.update(0.05, "소리와 영상 나누는 중")
    raw, silent = stage0_extract_media(Path(st["input_video"]), work)
    prog.update(0.2, "Demucs 로 목소리 분리 중")
    vocals, bgm = stage1_separate_vocals(raw, work, device)
    st.update(raw_44k_wav=str(raw), silent_video=str(silent), vocals_wav=str(vocals), bgm_wav=str(bgm))


def stage_asr(work: Path, st: dict, device: str, prog: Progress) -> None:
    from libs.stage2_asr import stage2_transcribe_and_select_ref

    prog.update(0.1, "Whisper 로 받아쓰는 중")
    manifest, ref = stage2_transcribe_and_select_ref(Path(st["vocals_wav"]), work, device)
    save_manifest(work, "asr", manifest)
    st["ref_wav"] = str(ref)
    st["segments"] = len(manifest)


def stage_translate(job: dict, work: Path, st: dict, prog: Progress, gen: int) -> None:
    """번역. 스타일 요청이 있으면 스타일 에이전트(지침 만들기 → 번역 → 점검·고치기)가 맡는다."""
    import libs.stage3_translate as s3
    from claude_translate import make_cli_translator

    manifest = load_manifest(work, "asr")
    style = (job.get("style") or "").strip()
    # 대본을 새로 번역하므로 사이드 패널 대화의 되돌리기 기록은 더 이상 이 대본의 이전 단계가 아니다
    shutil.rmtree(work / "chat_snap", ignore_errors=True)
    user_glossary = job.get("glossary") or {}
    import fewshot

    # 같은 채널에서 사용자가 대화로 확정한 예시·용어를 이어받는다(애니메이션 다음 화의 캐릭터 이름 등)
    known = fewshot.seed_from_channel(work, st.get("channel", ""), work.parent.name)
    if known:
        print(f"[예시] 채널 기억: 용어 {len(known)}개, 예시 {len(fewshot.load(work))}개", flush=True)

    def rerank(segs: list, translator, terms: dict) -> None:
        # dubpipe 가 부르는 번역 함수를 claude CLI 판으로 바꿔 끼우고, 후보 생성·재순위는 dubpipe 그대로
        s3.translate_all_segments_with_claude = translator
        s3.stage3_translate_and_rerank(segs, anthropic_api_key="", claude_model_id=CLAUDE_MODEL,
                                       max_concurrency=3, glossary=terms, k_candidates=3)

    if style:
        import style_agent

        prev = load_manifest(work, "translate") if (work / "manifest_translate.json").is_file() else None
        st["style_agent"] = style_agent.run(style, manifest, prev, st.get("title", ""), user_glossary, work, gen,
                                            rerank, prog.update, known_terms=known)
    else:
        st.pop("style_agent", None)

        def on_progress(done: int, total: int) -> None:
            prog.update(done / total, f"묶음 {done}/{total}")

        prog.update(0.02, f"{len(manifest)}문장 번역 중")
        strict = {g["en"]: g["ko"] for g in known if not g.get("note")}
        strict.update(user_glossary)
        if known:  # 이어받은 용어(note 포함)를 기본 지침으로 남긴다: 대화·전체 다시 쓰기·다음 번역이 이어받게
            import style_agent

            style_agent.save_plan(work, {"request": "", "gen": gen, "summary": "같은 채널에서 확정한 용어를 이어받음",
                                         "speech_level": "", "rules": [], "glossary": known})
        rerank(manifest, make_cli_translator(title=st.get("title", ""), log_dir=work / "s3_claude",
                                             on_progress=on_progress, model=CLAUDE_MODEL, salt=str(gen),
                                             term_notes=[g for g in known if g.get("note")],
                                             examples=fewshot.load(work)),
               strict)
    save_manifest(work, "translate", manifest)


def stage_tts(work: Path, st: dict, device: str, prog: Progress) -> None:
    import libs.stage4_tts as s4

    manifest = load_manifest(work, "translate")
    total = len(manifest)
    count = {"n": 0}
    orig_select = s4.select_segment_reference

    def counting_select(*a, **kw):  # 문장마다 한 번 불리므로 진행률로 쓴다
        count["n"] += 1
        prog.update((count["n"] - 1) / total, f"문장 {count['n']}/{total}")
        return orig_select(*a, **kw)

    s4.select_segment_reference = counting_select
    prog.update(0.0, "VoxCPM2 불러오는 중")
    try:
        s4.stage4_synthesize_tts(manifest, Path(st["vocals_wav"]), Path(st["ref_wav"]),
                                 models_dir=DUBPIPE_DIR / "models", work_dir=work, device_str=device)
    finally:
        s4.select_segment_reference = orig_select
    save_manifest(work, "tts", manifest)


def stage_tts_qa(job_dir: Path, work: Path, st: dict, device: str, prog: Progress) -> None:
    """목소리 점검 고리(tts_qa.py): 다시 받아써서 재고, 길거나 흐린 줄만 줄이기·다시 합성.

    점검은 덤이라 여기서 실패해도 작업을 멈추지 않는다(그때까지 고친 것은 기록하고 다음 단계로)."""
    import libs.stage4_tts as s4
    from libs.config import DEFAULT_WHISPER_MODEL

    import tts_qa

    manifest = load_manifest(work, "tts")
    asr: dict = {"fn": None, "close": None}

    def drop_asr() -> None:  # 다시 합성할 때는 받아쓰기 모델을 내려 그래픽카드 자리를 비운다
        if asr["fn"] is not None:
            asr["close"]()
            asr["fn"] = asr["close"] = None

    def transcribe(segs: list) -> dict:
        if asr["fn"] is None:
            prog.update(None, "받아쓰기 모델 불러오는 중")
            asr["fn"], asr["close"] = tts_qa.make_whisper_transcriber(device, DEFAULT_WHISPER_MODEL)
        return asr["fn"](segs)

    def synthesize(segs: list) -> None:
        drop_asr()
        try:
            s4.stage4_synthesize_tts(segs, Path(st["vocals_wav"]), Path(st["ref_wav"]),
                                     models_dir=DUBPIPE_DIR / "models", work_dir=work, device_str=device)
        finally:
            save_manifest(work, "tts", manifest)  # 다시 합성한 줄(seg 값이 바로 바뀜)은 곧바로 기록

    use_asr = os.environ.get("DUBAPP_TTS_QA_ASR", "1") != "0"
    try:
        rep = tts_qa.run(manifest, transcribe=transcribe if use_asr else None, synthesize=synthesize,
                         shorten=tts_qa.make_llm_shortener(st.get("title", "")),
                         on_progress=lambda f, d: prog.update(f, d))
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        rep = {"checked": len(manifest), "error": f"{type(e).__name__}: {e}"[:300], "shortened": []}
    finally:
        drop_asr()
    save_manifest(work, "tts", manifest)
    if rep.get("shortened"):
        tts_qa.save_shortened_to_script(work, st, rep["shortened"])
    st["tts_qa"] = rep
    print(f"[점검] {tts_qa.summary_text(rep) or rep.get('error', '')}", flush=True)


def face_prep_launch(work: Path, st: dict) -> dict:
    """얼굴 전처리를 따로 띄운다(face_prep.py, 이미 됐거나 돌고 있으면 그대로). 그래프의 face_prep_start·face_prep 가 부른다."""
    import face_prep

    env = dict(BASE_ENV, HF_HUB_DISABLE_SYMLINKS_WARNING="1")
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
    from libs.stage5_postprocess import stage5_postprocess_and_mux

    manifest = load_manifest(work, "tts")
    mix_wav, dubbed_mp4, manifest_json = stage5_postprocess_and_mux(
        manifest, Path(st["bgm_wav"]), Path(st["silent_video"]), work)
    save_manifest(work, "mix", manifest)
    st.update(final_mix_wav=str(mix_wav), dubbed_mp4=str(dubbed_mp4))


def build_dub_vocals(work: Path, st: dict) -> Path:
    """입모양은 배경음 없이 더빙 목소리만으로 움직인다(stage5 와 같은 자리에 문장을 놓음)."""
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
            raise StageError(f"문장 소리 표본율이 다릅니다: {p.name} {ysr} != {sr}")
        s = max(0, int(seg["start_sec"] * sr))
        e = min(n, s + len(y))
        if e > s:
            canvas[s:e] += y[: e - s]
    out = work / "s6_lipsync" / "dub_vocals.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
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

    # 얼굴 전처리 캐시가 있으면 그것을 받아 쓰는 실행기로(맞지 않으면 실행기가 그 자리에서 계산한다)
    cache = face_prep.cache_dir(work)
    use_cache = LATENTSYNC_RUNNER_CACHED.is_file() and (cache / "done.json").is_file()
    runner = LATENTSYNC_RUNNER_CACHED if use_cache else LATENTSYNC_RUNNER
    cmd = [str(LATENTSYNC_PY), "-u", str(runner),
           "--video", str(Path(st["input_video"]).resolve()), "--audio", str(vocals.resolve()),
           "--out", str(ls_out.resolve()), "--work", str(ls_work.resolve()),
           "--config", LATENTSYNC_CONFIG, "--ckpt", LATENTSYNC_CKPT]
    if use_cache:
        cmd += ["--face-cache", str(cache.resolve())]
    # 작은 화면은 얼굴도 작아서 기준을 낮춘다(360p 강연에서 38%→78%). 세로 영상(쇼츠·릴스)은 가로 폭이 짧은 변
    cmd += face_prep.min_face_args(st)
    env = dict(BASE_ENV, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    env.pop("VIRTUAL_ENV", None)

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


def stage_finish(job_dir: Path, st: dict, lipsync: bool) -> str:
    from libs.utils import run_ffmpeg

    name = result_name(lipsync)
    if lipsync:
        run_ffmpeg(["-i", st["lipsync_video"], "-i", st["final_mix_wav"], "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
                    str(job_dir / (name + ".part.mp4"))], error_context="립싱크 영상에 더빙 소리 붙이기")
    else:
        run_ffmpeg(["-i", st["dubbed_mp4"], "-c", "copy", "-movflags", "+faststart",
                    str(job_dir / (name + ".part.mp4"))], error_context="결과 영상 정리")
    os.replace(job_dir / (name + ".part.mp4"), job_dir / name)
    return name


# ---------------------------------------------------------------- 상태 파일

def save_manifest(work: Path, key: str, manifest: list) -> None:
    write_json_atomic(work / f"manifest_{key}.json", {"segments": manifest})


def load_manifest(work: Path, key: str) -> list:
    return json.loads((work / f"manifest_{key}.json").read_text(encoding="utf-8"))["segments"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", required=True, type=Path)
    ap.add_argument("--lipsync", action="store_true")
    ap.add_argument("--from", dest="from_stage", choices=STAGE_KEYS, default=None)
    ap.add_argument("--until", dest="until_stage", choices=STAGE_KEYS, default=None,
                    help="이 단계까지 하고 멈춤(대본 확인용, 보통 translate)")
    args = ap.parse_args()

    from libs.utils import configure_windows_console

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
    from libs.utils import prepare_directories

    job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    work = job_dir / "work"
    prepare_directories(DUBPIPE_DIR / "models", work)
    state_path = job_dir / "state.json"
    st = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    done: list[str] = st.setdefault("done", [])
    if args.from_stage:
        cut = STAGE_KEYS.index(args.from_stage)
        st["done"] = done = [k for k in done if STAGE_KEYS.index(k) < cut]
        if cut < STAGE_KEYS.index("lipsync"):
            # 공용 단계를 다시 하니 다른 쪽(립싱크 켬/끔) 결과는 옛것이 된다
            other = not args.lipsync
            try:
                (job_dir / result_name(other)).unlink(missing_ok=True)
                (job_dir / progress_name(other)).unlink(missing_ok=True)
            except PermissionError:
                print(f"[경고] {result_name(other)} 가 재생 중이라 지우지 못했습니다(옛 결과로 남음).", flush=True)
    # 번역부터(또는 그 앞부터) 다시 하라고 했으면 번역 세대를 올린다. 저장해 둔 claude 답은 세대별이라
    # 새 세대는 전부 새로 묻고, 중간에 끊겨 이어 할 때(--from 없음)는 같은 세대의 답을 다시 쓴다.
    if args.from_stage is not None and STAGE_KEYS.index(args.from_stage) <= STAGE_KEYS.index("translate"):
        # 되돌린 뒤 쓰지 않은 세대 번호를 다시 쓰지 않도록 지금까지 쓴 가장 큰 번호 다음으로
        new_gen = max(int(st.get("translate_gen", 0)), int(st.get("gen_max", 0))) + 1
        st["translate_gen"] = st["gen_max"] = new_gen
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
        msg = str(e) if isinstance(e, StageError) else f"{type(e).__name__}: {e}"
        key = ctx.current
        label = prog.label(key) if key else "준비"
        prog.fail(f"{label} 단계 실패: {msg.strip()[:400]}")
        ctx.save()
        return 1


if __name__ == "__main__":
    sys.exit(main())
