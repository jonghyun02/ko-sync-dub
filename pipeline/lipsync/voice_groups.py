"""Optional WeSpeaker grouping when a manifest contains only a placeholder label."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _filterbank():
    # Kaldi mel triangles from 20 Hz to Nyquist. 512 point FFT at 16 kHz.
    freq = 16000 * np.arange(257) / 512
    grid = np.linspace(np.log1p(20 / 700), np.log1p(8000 / 700), 82)
    distance = (np.log1p(freq[:, None] / 700) - grid[None, 1:-1]) / (grid[1] - grid[0])
    return np.maximum(0.0, 1.0 - np.abs(distance)).astype(np.float32)


def fbank(pcm):
    """16 kHz signed 16-bit PCM, 25 ms window, 10 ms shift and per-bin CMN."""
    wave = np.asarray(pcm, dtype=np.float32)
    x = np.lib.stride_tricks.sliding_window_view(wave, 400)[::160].copy()
    x -= x.mean(axis=1, keepdims=True)
    x[:, 1:] -= 0.97 * x[:, :-1].copy()
    x[:, 0] *= 0.03
    spec = np.abs(np.fft.rfft(x * np.hamming(400), 512)) ** 2
    bank = np.log(
        np.maximum(spec.astype(np.float32) @ _filterbank(), np.finfo(np.float32).eps)
    )
    return bank - bank.mean(axis=0, keepdims=True)


def voice_similarity(rows, pcm, session):
    """Return only similarities inside this clip. Skip unreliable short or silent excerpts."""
    vectors, keys = [], []
    for j, row in enumerate(rows):
        audio = pcm[row["start"] * 640 : row["end"] * 640]
        if len(audio) < 8000 or np.std(audio) < 60:
            continue
        x = fbank(audio)[None]
        vec = session.run(None, {session.get_inputs()[0].name: x})[0].ravel()
        norm = np.linalg.norm(vec)
        if norm > 1e-6 and np.isfinite(norm):
            vectors.append(vec / norm)
            keys.append(j)
    if not vectors:
        return [], np.empty((0, 0))
    vectors = np.stack(vectors)
    return keys, vectors @ vectors.T


def cluster(rows, keys, similarity, threshold=0.25):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    for j, row in enumerate(rows):
        row["speaker"] = f"single-{j}"
    if len(keys) < 2:
        return
    dist = np.clip(1.0 - np.asarray(similarity), 0.0, 2.0)
    tree = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(tree, 1.0 - threshold, criterion="distance")
    for j, k in zip(keys, labels):
        rows[j]["speaker"] = f"voice-{k}"


def estimate(rows, pcm, session):
    # Bound quadratic clustering and keep the time base of the original clip.
    blocks = {}
    for row in rows:
        blocks.setdefault(row["start"] // 1500, []).append(row)
    for batch in blocks.values():
        keys, similarity = voice_similarity(batch, pcm, session)
        cluster(batch, keys, similarity)
