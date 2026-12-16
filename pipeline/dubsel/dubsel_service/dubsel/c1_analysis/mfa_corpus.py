"""MFA 입력 코퍼스 준비 (세그먼트 wav + .lab). MFA 는 별도 환경(colab/mfa_align.ipynb)에서 사람이 실행합니다."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import SR, load_wav_16k, seg_samples

MODEL_NAME = "english_us_arpa"


def mfa_commands(out_dir, tg_dir=None) -> list[str]:
    """실행할 mfa 명령 문자열 목록."""
    out_dir = Path(out_dir)
    tg_dir = Path(tg_dir) if tg_dir is not None else out_dir.parent / (out_dir.name + "_tg")
    return [f"mfa model download acoustic {MODEL_NAME}",
            f"mfa model download dictionary {MODEL_NAME}",
            f"mfa align {out_dir} {MODEL_NAME} {MODEL_NAME} {tg_dir}"]


def prepare(asr, wav, out_dir, tg_dir=None) -> list[str]:
    """세그먼트 [start_ms, end_ms] 를 16 kHz wav 로 잘라 <seg_id>.wav, 전사 <seg_id>.lab 저장.

    wav 는 파일 경로 또는 16 kHz mono 배열. 실행할 mfa 명령 문자열 목록을 돌려줍니다(출력은 호출자가).
    """
    import io as _io
    import soundfile as sf

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    x = wav if isinstance(wav, np.ndarray) else load_wav_16k(wav)
    for seg in asr.segments:
        audio = seg_samples(x, seg.start_ms, seg.end_ms)
        buf = _io.BytesIO()
        sf.write(buf, audio, SR, format="WAV", subtype="PCM_16")
        (out / f"{seg.seg_id}.wav").write_bytes(buf.getvalue())
        (out / f"{seg.seg_id}.lab").write_text(seg.text.strip() + "\n", encoding="utf-8", newline="\n")
    return mfa_commands(out, tg_dir)
