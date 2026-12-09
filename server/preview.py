"""대본 확인 중 줄별 미리듣기: 고친 줄만 MOSS-TTS 로 합성해 들려준다(pipeline/tts.py --only).

사용자는 뜻·말투만 고치고 길이는 대본 대화 에이전트가 맞추므로, 맞춘 대사가 실제로 어떻게 들리는지 여기서 확인한다.
모델을 올리는 데만 1분쯤 걸려서 실행기·서버와 따로 사는 프로세스로 띄우고(얼굴 전처리와 같은 방식), pid 와 생성 시각을
work/preview.json 에 적어 같은 프로세스인지 확인한다. 결과는 work/preview/line_XXXX.wav 와 result.json(줄마다 그때의
대사·구간·실패 여부). 대사나 구간이 다시 바뀐 줄의 소리는 맞지 않으므로 보여 주지 않는다. 합성 캐시(work/s4_moss)는
본 합성과 같이 써서, 미리 들은 줄은 '만들기' 때 다시 생성하지 않고 들은 그대로 쓴다.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from config import MOSS_CODEC, MOSS_MODEL, MOSS_PY, TTS_SCRIPT, moss_missing
from jsonio import read_json, write_json_atomic
from pipeline.utils import moss_source_key
from winproc import kill_tree, process_start_time, spawn_detached

INFO_FILE = "preview.json"
MAX_LINES = 8          # 한 번에 미리 듣는 줄 수(모델 올리는 시간이 대부분이라 몇 줄씩 묶음)


def preview_dir(work: Path) -> Path:
    return work / "preview"


def available() -> bool:
    return not moss_missing()


def _live(info: dict | None) -> bool:
    return bool(info and info.get("pid") and info.get("start") is not None
                and process_start_time(int(info["pid"])) == info["start"])


def state(work: Path) -> dict:
    """{"status": running|idle|failed, "ids": [...]}. 실패는 합성 프로세스가 끝 표시 없이 끝난 경우(줄별 빈 소리는 lines 가 알림)."""
    info = read_json(work / INFO_FILE)
    if not info:
        return {"status": "idle", "ids": []}
    ids = list(info.get("ids") or [])
    if _live(info):
        return {"status": "running", "ids": ids}
    if info.get("stopped"):  # 만들기·취소로 일부러 끈 것은 실패가 아님
        return {"status": "idle", "ids": []}
    prog = read_json(preview_dir(work) / "progress.json") or {}
    if prog.get("phase") == "done" and float(prog.get("finished_at") or 0) >= float(info.get("since") or 0):
        return {"status": "idle", "ids": []}
    return {"status": "failed", "ids": ids, "why": "목소리를 만들다 멈췄어요(work/preview/preview.log)"}


def source_key(work: Path) -> str | None:
    """지금 원본 목소리·참고 음성·모델로 합성하면 붙을 지문(pipeline/tts.py 와 같은 계산). 원본이 없으면 None."""
    st = read_json(work.parent / "state.json") or {}
    vocals, ref = st.get("vocals_wav"), st.get("ref_wav")
    if not (vocals and ref and Path(vocals).is_file() and Path(ref).is_file()):
        return None
    return moss_source_key(Path(vocals).resolve(), Path(ref).resolve(), MOSS_MODEL, MOSS_CODEC)


def lines(work: Path, script: list[dict]) -> dict[int, dict]:
    """지금 대사·구간·원본 지문과 같은 것으로 합성해 둔 줄: {줄 번호: {"file": 이름} 또는 {"failed": True}}.
    분리를 다시 돌렸거나 모델을 바꿨으면 지문이 달라 옛 소리를 보여 주지 않는다."""
    source = source_key(work)
    if source is None:
        return {}
    res = read_json(preview_dir(work) / "result.json") or {}
    now = {s["segment_id"]: s for s in script}
    out: dict[int, dict] = {}
    for x in res.get("lines") or []:
        sid = int(x.get("segment_id", -1))
        s = now.get(sid)
        if s is None or x.get("text") != s.get("translated_ko", "") or x.get("start_sec") != s.get("start_sec") \
                or x.get("end_sec") != s.get("end_sec") or x.get("source") != source:
            continue
        name = Path(str(x.get("path", ""))).name
        if x.get("failed"):
            out[sid] = {"failed": True}
        elif (preview_dir(work) / name).is_file():
            out[sid] = {"file": name}
    return out


def ready(work: Path, script: list[dict]) -> dict[int, str]:
    """들을 수 있는 줄: {줄 번호: 파일 이름}."""
    return {sid: x["file"] for sid, x in lines(work, script).items() if "file" in x}


def start(job_dir: Path, ids: list[int]) -> tuple[int, dict]:
    """미리듣기를 띄운다. 이미 돌고 있으면 409. 돌려주는 것은 (HTTP 코드, 내용)."""
    work = job_dir / "work"
    lack = moss_missing()
    if lack:
        return 503, {"error": "목소리 합성(MOSS-TTS)이 준비되지 않았습니다. 없음: " + "; ".join(lack)}
    st = read_json(job_dir / "state.json") or {}
    vocals, ref = st.get("vocals_wav"), st.get("ref_wav")
    if not (vocals and ref and Path(vocals).is_file() and Path(ref).is_file()):
        return 409, {"error": "원본 목소리가 아직 없습니다(받아쓰기 전)."}
    script = (read_json(work / "manifest_translate.json") or {}).get("segments") or []
    have = {s["segment_id"] for s in script}
    done = lines(work, script)  # 들을 수 있는 줄과 빈 소리로 끝난 줄(같은 대사로 다시 만들어도 같음)은 건너뜀
    todo = [i for i in dict.fromkeys(int(x) for x in ids) if i in have and i not in done]
    want, left = todo[:MAX_LINES], todo[MAX_LINES:]
    if not want:
        return 200, {"status": "ready", "ids": [i for i in ids if i in done]}
    if _live(read_json(work / INFO_FILE)):
        return 409, {"error": "앞의 미리듣기를 아직 만드는 중입니다.", "busy": "preview"}
    out = preview_dir(work)
    out.mkdir(parents=True, exist_ok=True)
    (out / "progress.json").unlink(missing_ok=True)
    cmd = [str(MOSS_PY), "-X", "utf8", "-u", str(TTS_SCRIPT), "--work", str(work.resolve()),
           "--vocals", str(Path(vocals).resolve()), "--ref", str(Path(ref).resolve()),
           "--model", MOSS_MODEL, "--codec", MOSS_CODEC, "--only", ",".join(map(str, want)), "--out", str(out.resolve())]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    env.pop("VIRTUAL_ENV", None)
    since = time.time()
    proc = spawn_detached(cmd, out / "preview.log", env)
    write_json_atomic(work / INFO_FILE, {"pid": proc.pid, "start": process_start_time(proc.pid), "since": since,
                                         "ids": want})
    print(f"[미리듣기] {want} pid={proc.pid}", flush=True)
    return 202, {"status": "running", "ids": want, "left": left}


def kill(work: Path, wait_s: float = 15.0) -> bool:
    """만들기·취소 전에: 돌고 있는 미리듣기를 끄고, 그래픽카드 메모리가 풀리도록 프로세스가 끝나기를 잠깐 기다린다."""
    info = read_json(work / INFO_FILE)
    if not _live(info):
        return False
    write_json_atomic(work / INFO_FILE, dict(info, stopped=True))  # 끝 표시 없이 끝나도 실패로 보이지 않게
    kill_tree(int(info["pid"]))
    t0 = time.time()
    while _live(info) and time.time() - t0 < wait_s:
        time.sleep(0.2)
    return True
