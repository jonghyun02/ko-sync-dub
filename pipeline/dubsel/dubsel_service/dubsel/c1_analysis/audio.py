"""wav 읽기·16 kHz mono 변환·구간 자르기 (C1 공용)."""
from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np

SR = 16000  # vocals 는 16 kHz mono 로 변환해서 씁니다.


def load_wav_16k(path) -> np.ndarray:
    """wav 파일 -> 16 kHz mono float32. 한글 경로 문제를 피하려고 바이트로 읽어서 디코딩합니다."""
    import io as _io
    import soundfile as sf

    data = Path(path).read_bytes()
    x, sr = sf.read(_io.BytesIO(data), dtype="float32", always_2d=True)
    x = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    if sr != SR:
        from scipy.signal import resample_poly
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def seg_samples(wav_16k: np.ndarray, start_ms: int, end_ms: int) -> np.ndarray:
    """[start_ms, end_ms) 구간 샘플. 파일 길이를 넘는 부분은 0 으로 채웁니다."""
    a, b = start_ms * SR // 1000, end_ms * SR // 1000
    out = np.zeros(max(b - a, 0), dtype=np.float32)
    lo, hi = max(a, 0), min(b, len(wav_16k))
    if hi > lo:
        out[lo - a:hi - a] = wav_16k[lo:hi]
    return out


def n_frames(start_ms: int, end_ms: int, frame_ms: int) -> int:
    """문장 구간의 프레임 수(구간 안에 완전히 들어가는 프레임)."""
    return max((end_ms - start_ms) // frame_ms, 0)
