"""채팅 개발 모드 실행기: GPU·모델 없이 대화 에이전트(시작 전 대화·대본 대화·번역 스타일)를 고치고 시험한다.

진짜 실행기(worker.py)를 그대로 돌리되, GPU 와 모델을 쓰는 단계만 바꿔 끼운다.
  영상 받기·분리·받아쓰기  견본(sample/)의 받아쓰기 결과를 쓴다. 영상은 받지 않는다.
  번역                    진짜(claude -p + 파이프라인 재순위 + 스타일 에이전트).
                          DUBAPP_DEV_TRANSLATE=sample 이면 견본 번역을 복사한다(LLM 안 부름).
  목소리·점검·섞기·입모양  대본만 다음 단계로 넘기고 건너뛴다(얼굴 전처리도 띄우지 않음).
  마무리                  시험 화면 영상을 결과 자리에 둔다(ffmpeg 가 있으면 구간 길이, 없으면 placeholder.mp4).

서버는 DUBAPP_WORKER 로 이 파일을 가리키게 해서 켠다(Dockerfile 의 dev 대상이 그렇게 함). 사용법은 README.md.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEV_DIR = Path(__file__).resolve().parent
APP_DIR = DEV_DIR.parent
sys.path.insert(0, str(APP_DIR))

import worker  # noqa: E402  (pipeline 경로는 config 가 sys.path 에 넣는다)
import pipeline.utils  # noqa: E402

SAMPLE = DEV_DIR / "sample"
STAGE_S = float(os.environ.get("DUBAPP_DEV_STAGE_S", "0.6"))  # 가짜 단계마다 쉬는 시간(진행 화면 보기용)
TRANSLATE_MODE = os.environ.get("DUBAPP_DEV_TRANSLATE", "real").strip().lower()


def _sample(name: str) -> dict:
    return json.loads((SAMPLE / name).read_text(encoding="utf-8"))


def _wait(prog: worker.Progress, text: str) -> None:
    prog.update(0.5, text)
    time.sleep(STAGE_S)


def stage_download(job: dict, work: Path, st: dict, prog: worker.Progress) -> None:
    _wait(prog, "개발 모드: 영상은 받지 않음")
    info = _sample("info.json")
    st["title"] = info["title"]
    st["channel"] = info.get("channel", "")
    start, end = job.get("start") or 0, job.get("end")
    st["duration"] = float(end - start) if end else float(info["duration"])
    st["dev_mode"] = True


def stage_separate(work: Path, st: dict, device: str, prog: worker.Progress) -> None:
    _wait(prog, "개발 모드: 분리 건너뜀")


def stage_asr(work: Path, st: dict, device: str, prog: worker.Progress) -> None:
    _wait(prog, "개발 모드: 견본 받아쓰기를 씀")
    segs = _sample("manifest_asr.json")["segments"]
    worker.save_manifest(work, "asr", segs)
    st["segments"] = len(segs)


def stage_translate_sample(job: dict, work: Path, st: dict, prog: worker.Progress, gen: int) -> None:
    """DUBAPP_DEV_TRANSLATE=sample: LLM 없이 견본 번역을 대본으로 둔다(말투 요청은 반영 안 됨)."""
    _wait(prog, "개발 모드: 견본 번역을 씀")
    shutil.rmtree(work / "chat_snap", ignore_errors=True)  # 진짜 번역처럼 옛 되돌리기 기록은 버린다
    style = (job.get("style") or "").strip()
    if style:  # 진짜 실행기처럼 번역 요구를 남겨야 시작 전 대화가 같은 요구인지 견줄 수 있다
        st["style_agent"] = {"request": style, "summary": "(개발 모드 견본 번역: 말투 요청은 반영 안 됨)",
                             "speech_level": "", "rules": [], "glossary": {}}
    else:
        st.pop("style_agent", None)
    worker.save_manifest(work, "translate", _sample("manifest_translate.json")["segments"])


def stage_tts(work: Path, st: dict, device: str, prog: worker.Progress) -> None:
    _wait(prog, "개발 모드: 목소리 합성 건너뜀")
    worker.save_manifest(work, "tts", worker.load_manifest(work, "translate"))


def stage_tts_qa(job_dir: Path, work: Path, st: dict, device: str, prog: worker.Progress) -> None:
    _wait(prog, "개발 모드: 목소리 점검 건너뜀")
    st["tts_qa"] = {"skipped": "dev"}


def face_prep_launch(work: Path, st: dict) -> dict:
    return {"status": "off", "why": "개발 모드"}


def face_prep_wait(work: Path, st: dict, prog=None) -> dict:
    return {"status": "off", "why": "개발 모드"}


def stage_mix(work: Path, st: dict, prog: worker.Progress) -> None:
    _wait(prog, "개발 모드: 소리 섞기 건너뜀")
    worker.save_manifest(work, "mix", worker.load_manifest(work, "tts"))


def stage_lipsync(work: Path, st: dict, prog: worker.Progress) -> None:
    _wait(prog, "개발 모드: 입모양 건너뜀")


def stage_finish(job_dir: Path, st: dict, lipsync: bool) -> str:
    name = worker.result_name(lipsync)
    part = job_dir / (name + ".part.mp4")
    dur = max(1.0, float(st.get("duration") or 10.0))
    ffmpeg = shutil.which("ffmpeg")
    made = False
    if ffmpeg:  # 소리 없는 시험 화면, 구간 길이만큼
        cmd = [ffmpeg, "-y", "-loglevel", "error",
               "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=25:duration={dur:.2f}",
               "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
               "-t", f"{dur:.2f}", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-shortest", "-movflags", "+faststart", str(part)]
        made = subprocess.run(cmd, check=False).returncode == 0 and part.is_file()
    if not made:
        shutil.copyfile(DEV_DIR / "placeholder.mp4", part)
    os.replace(part, job_dir / name)
    return name


def _real_job(argv: list[str]) -> Path | None:
    """진짜 실행기가 만든 작업 폴더면 그 폴더(가짜 단계가 진짜 결과를 덮지 않게 막는다)."""
    if "--job-dir" not in argv or argv.index("--job-dir") + 1 >= len(argv):
        return None
    job_dir = Path(argv[argv.index("--job-dir") + 1])
    try:
        st = json.loads((job_dir / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return job_dir if "input_video" in st and not st.get("dev_mode") else None


def main() -> int:
    real = _real_job(sys.argv[1:])
    if real is not None:
        print(f"[개발 모드] {real} 는 진짜 실행기가 만든 작업이라 건드리지 않습니다. "
              "개발 모드 작업 폴더(devkit\\jobs)를 따로 쓰세요.", flush=True)
        return 1
    worker.gpu_used_mib = lambda: None
    pipeline.utils.resolve_device = lambda *_a, **_k: "cpu"  # worker 가 부를 때마다 pipeline.utils 에서 가져가므로 여기서 바꾼다
    worker.stage_download = stage_download
    worker.stage_separate = stage_separate
    worker.stage_asr = stage_asr
    worker.stage_tts = stage_tts
    worker.stage_tts_qa = stage_tts_qa
    worker.face_prep_launch = face_prep_launch
    worker.face_prep_wait = face_prep_wait
    worker.stage_mix = stage_mix
    worker.stage_lipsync = stage_lipsync
    worker.stage_finish = stage_finish
    if TRANSLATE_MODE == "sample":
        worker.stage_translate = stage_translate_sample
    print(f"[개발 모드] GPU 단계는 견본·건너뛰기, 번역은 {'견본' if TRANSLATE_MODE == 'sample' else '진짜(claude)'}",
          flush=True)
    return worker.main()


if __name__ == "__main__":
    sys.exit(main())
