"""Audio file IO, resampling, and the (proxy) speech/silence contrast metric."""
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal


def read_wav_mono(path) -> tuple[np.ndarray, int]:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1).astype(np.float32), int(sr)


def write_wav(path, x: np.ndarray, sr: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")


def resample(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return x.astype(np.float32)
    g = math.gcd(orig_sr, target_sr)
    return signal.resample_poly(x, target_sr // g, orig_sr // g).astype(np.float32)


def speech_silence_contrast_proxy_db(x: np.ndarray, sr: int) -> float:
    """PROXY metric (not SNR): 20*log10(P90 / P10) of 25 ms / 10 ms-hop frame RMS.
    Same definition as the v1 notebook's compute_speech_silence_contrast_db."""
    win, hop = max(1, int(0.025 * sr)), max(1, int(0.010 * sr))
    if len(x) < win:
        return 0.0
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-10)
    return float(20.0 * np.log10((np.percentile(rms, 90) + 1e-8) / (np.percentile(rms, 10) + 1e-8)))
