"""Chunk planning + crossfade stitching for long files. numpy only (also imported by df_runner
inside the DF env, which has numpy<2)."""
import numpy as np


def plan_chunks(n_samples: int, sr: int, chunk_if_longer_sec: float, chunk_sec: float,
                overlap_sec: float) -> list[tuple[int, int]]:
    if n_samples <= chunk_if_longer_sec * sr:
        return [(0, n_samples)]
    size, ov = int(chunk_sec * sr), int(overlap_sec * sr)
    step = size - ov
    plan, start = [], 0
    while True:
        end = min(start + size, n_samples)
        plan.append((start, end))
        if end >= n_samples:
            return plan
        start += step


def stitch(chunks: list[np.ndarray], plan: list[tuple[int, int]], n_samples: int, overlap: int) -> np.ndarray:
    """Linear crossfade over `overlap` samples between consecutive chunks."""
    out = np.zeros(n_samples, dtype=np.float64)
    wsum = np.zeros(n_samples, dtype=np.float64)
    up = (np.arange(overlap) + 1.0) / (overlap + 1.0)
    last = len(plan) - 1
    for k, (c, (s, e)) in enumerate(zip(chunks, plan)):
        if len(c) != e - s:
            raise ValueError(f"chunk {k} has {len(c)} samples, expected {e - s}")
        w = np.ones(e - s)
        if k > 0:
            w[:overlap] = up
        if k < last:
            w[len(w) - overlap:] = 1.0 - up
        out[s:e] += c * w
        wsum[s:e] += w
    return (out / np.maximum(wsum, 1e-12)).astype(np.float32)
