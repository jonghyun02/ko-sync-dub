"""문장 입모양 거리 d. 선택기가 호출합니다."""
from __future__ import annotations

from ..common import errors
from ..common.rounding import rhu
from ..common.types import FrameToken
from .coords import build_coord_tables
from .dtw import banded_dtw
from .timeline_ko import TooShort, build_ko_frames

_COORDS_CACHE: dict = {}


def get_coords(cfg) -> tuple:
    """build_coord_tables 결과를 설정(er_coord) 단위로 캐시합니다."""
    key = tuple(cfg.c5.en.er_coord)
    if key not in _COORDS_CACHE:
        _COORDS_CACHE[key] = build_coord_tables(cfg)
    return _COORDS_CACHE[key]


def flatten_frames(frames) -> list:
    """영어 덩어리 frames 를 프레임당 FrameToken 목록으로 폅니다.

    허용 형태: FrameToken 목록 / (FrameToken, n) 쌍 목록(EnChunk.frames) / [kind, o, r, n] 목록(03 JSON).
    """
    out: list = []
    for f in frames:
        if isinstance(f, FrameToken):
            out.append(f)
        elif isinstance(f, (tuple, list)) and len(f) == 2 and isinstance(f[0], FrameToken):
            out.extend([f[0]] * int(f[1]))
        elif isinstance(f, (tuple, list)) and len(f) == 4:
            out.extend([FrameToken(f[0], f[1], f[2])] * int(f[3]))
        else:
            raise TypeError(f"알 수 없는 프레임 표현: {f!r}")
    return out


def lip_distance(en_chunks_frames, ko_chunk_texts, chunk_target_ms, w_lip, g2p, cfg, warnings=None):
    """-> (d | None, d_chunks). w_lip 이 전부 0 이면 (None, [None...]).

    덩어리마다 G2P 발음 -> build_ko_frames -> banded_dtw. d = Σ target·d_j / Σ target (None 제외).
    L < 음절 수(또는 한글 없음)인 덩어리는 d_j = None, 경고 DTW_SHORT 를 warnings 목록에 추가합니다.
    """
    n = len(ko_chunk_texts)
    if not (len(en_chunks_frames) == n == len(chunk_target_ms)):
        raise ValueError(f"덩어리 수 불일치: en {len(en_chunks_frames)}, ko {n}, target {len(chunk_target_ms)}")
    if w_lip is not None and len(w_lip) not in (n, 1) and len(w_lip) != 0:
        raise ValueError(f"w_lip 길이 불일치: {len(w_lip)} (덩어리 {n})")
    if w_lip is not None and len(w_lip) > 0 and all(w == 0 for w in w_lip):
        return None, [None] * n
    coords = get_coords(cfg)
    d_chunks: list = []
    num = 0.0
    den = 0
    for j in range(n):
        x = flatten_frames(en_chunks_frames[j])
        target = chunk_target_ms[j]
        L = rhu(int(target), 10)
        if len(x) != L:
            raise ValueError(f"덩어리 {j}: 영어 프레임 수 {len(x)} != target_ms/10 = {L}")
        pron = g2p.pronounce(ko_chunk_texts[j]) if g2p is not None else ko_chunk_texts[j]
        try:
            y = build_ko_frames(pron, L, cfg, coords)
        except TooShort:
            d_chunks.append(None)
            if warnings is not None:
                warnings.append(errors.DTW_SHORT)
            continue
        d_j = banded_dtw(x, y, cfg)[0]
        d_chunks.append(d_j)
        num += target * d_j
        den += target
    d = (num / den) if den > 0 else None
    return d, d_chunks
