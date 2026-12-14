"""C1 덩어리 분할."""
from __future__ import annotations

import numpy as np


class NoSpeechError(Exception):
    """마스크에 True 가 없음(skipped reason NO_SPEECH)."""


def _runs_false(mask: np.ndarray, lo: int, hi: int) -> list[tuple[int, int]]:
    """mask[lo:hi] 안의 False 연속 구간 [(시작 프레임, 끝 프레임(미포함))]."""
    runs, i = [], lo
    while i < hi:
        if mask[i]:
            i += 1
            continue
        j = i
        while j < hi and not mask[j]:
            j += 1
        runs.append((i, j))
        i = j
    return runs


def make_chunks(mask: np.ndarray, seg, cfg) -> tuple[int, int, list[tuple[int, int, int, int]]]:
    """-> (eff_start_ms, eff_end_ms, [(start_ms, end_ms, speech_ms, pause_after_ms), ...]).

    프레임 f 의 시작 = seg.start_ms + frame_ms * f. 유효 구간 = 첫 True ~ 마지막 True.
    쉼 = 유효 구간 안의 False 연속 >= ceil(min_pause_ms / frame_ms) 프레임.
    덩어리 target_ms = end_ms - start_ms. 쉼은 앞 덩어리의 pause_after_ms(마지막 덩어리는 0).
    """
    frame_ms = int(cfg.frame_ms)
    mask = np.asarray(mask, dtype=bool)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        raise NoSpeechError(f"{getattr(seg, 'seg_id', '?')}: 말소리 프레임 없음")
    first, last = int(idx[0]), int(idx[-1])
    min_pause_frames = -(-int(cfg.c1.min_pause_ms) // frame_ms)  # 올림
    pauses = [(a, b) for a, b in _runs_false(mask, first, last + 1) if b - a >= min_pause_frames]

    base = int(seg.start_ms)
    bounds = []  # (덩어리 시작 프레임, 끝 프레임(미포함), 뒤 쉼 프레임 수)
    cur = first
    for a, b in pauses:
        bounds.append((cur, a, b - a))
        cur = b
    bounds.append((cur, last + 1, 0))

    chunks = []
    for a, b, p in bounds:
        speech = int(mask[a:b].sum()) * frame_ms
        chunks.append((base + a * frame_ms, base + b * frame_ms, speech, p * frame_ms))
    return base + first * frame_ms, base + (last + 1) * frame_ms, chunks
