"""시험용 실행기: 진짜 실행기(worker.py)를 그대로 돌리되, GPU·모델·LLM 을 쓰는 단계만 바꿔 끼운다.

test_offline.py 의 작업 그래프 시험(관문에서 멈추고 이어 가기)이 이 파일을 띄운다.
  영상 받기·분리·받아쓰기  견본(sample/)의 받아쓰기 결과를 쓴다. 영상은 받지 않는다.
  번역                    견본 번역을 대본으로 둔다(LLM 안 부름, 말투 요청은 반영 안 됨).
  목소리·섞기·입모양      대본만 다음 단계로 넘기고 건너뛴다(얼굴 전처리도 띄우지 않음).
  마무리                  빈 결과 파일을 둔다.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

SAMPLE = Path(__file__).resolve().parent / "sample"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

import worker  # noqa: E402  (pipeline 경로는 config 가 sys.path 에 넣는다)
import pipeline.utils  # noqa: E402


def _sample(name: str) -> dict:
    return json.loads((SAMPLE / name).read_text(encoding="utf-8"))


def stage_download(job: dict, work: Path, st: dict, prog: worker.Progress) -> None:
    info = _sample("info.json")
    st["title"] = info["title"]
    st["channel"] = info.get("channel", "")
    start, end = job.get("start") or 0, job.get("end")
    st["duration"] = float(end - start) if end else float(info["duration"])


def stage_separate(work: Path, st: dict, device: str, prog: worker.Progress) -> None:
    pass


def stage_asr(work: Path, st: dict, device: str, prog: worker.Progress) -> None:
    segs = _sample("manifest_asr.json")["segments"]
    worker.save_manifest(work, "asr", segs)
    st["segments"] = len(segs)


def stage_translate(job: dict, work: Path, st: dict, prog: worker.Progress, gen: int) -> None:
    shutil.rmtree(work / "chat_snap", ignore_errors=True)  # 진짜 번역처럼 옛 되돌리기 기록은 버린다
    style = (job.get("style") or "").strip()
    if style:  # 진짜 실행기처럼 번역 요구를 남겨야 시작 전 대화가 같은 요구인지 견줄 수 있다
        st["style_agent"] = {"request": style, "summary": "(견본 번역: 말투 요청은 반영 안 됨)",
                             "speech_level": "", "rules": [], "glossary": {}}
    else:
        st.pop("style_agent", None)
    worker.save_manifest(work, "translate", _sample("manifest_translate.json")["segments"])


def stage_tts(work: Path, st: dict, device: str, prog: worker.Progress) -> None:
    worker.save_manifest(work, "tts", worker.load_manifest(work, "translate"))


def face_prep_launch(work: Path, st: dict) -> dict:
    return {"status": "off", "why": "시험"}


def face_prep_wait(work: Path, st: dict, prog=None) -> dict:
    return {"status": "off", "why": "시험"}


def stage_mix(work: Path, st: dict, prog: worker.Progress) -> None:
    worker.save_manifest(work, "mix", worker.load_manifest(work, "tts"))


def stage_lipsync(work: Path, st: dict, prog: worker.Progress) -> None:
    pass


def stage_finish(job_dir: Path, st: dict, lipsync: bool) -> str:
    name = worker.result_name(lipsync)
    (job_dir / name).write_bytes(b"")
    return name


def main() -> int:
    worker.gpu_used_mib = lambda: None
    pipeline.utils.resolve_device = lambda *_a, **_k: "cpu"  # worker 가 부를 때마다 pipeline.utils 에서 가져가므로 여기서 바꾼다
    worker.stage_download = stage_download
    worker.stage_separate = stage_separate
    worker.stage_asr = stage_asr
    worker.stage_translate = stage_translate
    worker.stage_tts = stage_tts
    worker.face_prep_launch = face_prep_launch
    worker.face_prep_wait = face_prep_wait
    worker.stage_mix = stage_mix
    worker.stage_lipsync = stage_lipsync
    worker.stage_finish = stage_finish
    return worker.main()


if __name__ == "__main__":
    sys.exit(main())
