"""C1 말소리 마스크.

프레임 f 의 중심 시각 = seg.start_ms + 10 f + 5 (프레임 길이는 cfg.frame_ms).
VAD 와 RMS 모두 이 프레임 격자에 맞춥니다.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .audio import SR, n_frames, seg_samples

_vad_model: dict = {}


def _get_vad_model():
    """silero 모델(한 번만 로드)."""
    if "m" not in _vad_model:
        from silero_vad import load_silero_vad
        try:
            _vad_model["m"] = load_silero_vad()
        except RuntimeError:
            # 한글 경로(저장소 .venv)에서 torch.jit.load 가 실패 -> ASCII 임시 경로로 복사해서 읽습니다
            _vad_model["m"] = _load_via_ascii_copy()
    return _vad_model["m"]


def _load_via_ascii_copy():
    import os
    import shutil
    import tempfile
    from pathlib import Path

    import silero_vad
    import torch

    src = Path(silero_vad.__file__).parent / "data" / "silero_vad.jit"
    for base in (tempfile.gettempdir(), os.environ.get("PUBLIC", ""), "C:/ProgramData", "/tmp"):
        if base and base.isascii() and Path(base).is_dir():
            dst = Path(base) / "dubsel_silero_vad.jit"
            if not dst.exists():
                shutil.copyfile(src, dst)
            model = torch.jit.load(str(dst), map_location="cpu")
            model.eval()
            return model
    raise RuntimeError("silero-vad 모델을 읽을 ASCII 임시 경로를 찾지 못함")


def _samples_per_frame(cfg) -> int:
    return int(cfg.frame_ms) * SR // 1000


def vad_mask(wav_16k: np.ndarray, seg, cfg) -> np.ndarray:
    """silero-vad get_speech_timestamps(cfg.c1.vad) -> 문장 구간 기준 프레임 bool 마스크."""
    import torch
    from silero_vad import get_speech_timestamps

    v = cfg.c1.vad
    nf = n_frames(seg.start_ms, seg.end_ms, int(cfg.frame_ms))
    mask = np.zeros(nf, dtype=bool)
    if nf == 0:
        return mask
    audio = seg_samples(wav_16k, seg.start_ms, seg.end_ms)
    ts = get_speech_timestamps(
        torch.from_numpy(audio), _get_vad_model(), threshold=float(v.threshold),
        sampling_rate=SR, min_speech_duration_ms=int(v.min_speech_duration_ms),
        min_silence_duration_ms=int(v.min_silence_duration_ms), speech_pad_ms=int(v.speech_pad_ms),
        neg_threshold=float(v.neg_threshold), return_seconds=False)
    spf = _samples_per_frame(cfg)
    centers = np.arange(nf) * spf + spf // 2  # 프레임 중심 샘플
    for t in ts:
        mask |= (centers >= int(t["start"])) & (centers < int(t["end"]))
    return mask


def rms_db_frames(audio: np.ndarray, nf: int, cfg) -> np.ndarray:
    """프레임마다 RMS dB. 창(frame_length)의 중심을 마스크 프레임 중심에 맞춥니다(양끝은 0 패딩)."""
    r = cfg.c1.rms
    flen, hop = int(r.frame_length), int(r.hop_length)
    spf = _samples_per_frame(cfg)
    if hop != spf:
        raise ValueError(f"c1.rms.hop_length({hop}) 는 프레임 길이({spf} 샘플)와 같아야 한다")
    if nf == 0:
        return np.zeros(0)
    left = max(flen // 2 - spf // 2, 0)  # 프레임 f 창 시작 = spf*f + spf//2 - flen//2
    padded = np.pad(audio.astype(np.float64), (left, nf * spf + flen))
    idx = np.arange(nf)[:, None] * spf + np.arange(flen)[None, :]
    rms = np.sqrt(np.mean(padded[idx] ** 2, axis=1))
    return 20.0 * np.log10(rms + 1e-10)


def rms_mask(wav_16k: np.ndarray, seg, cfg) -> np.ndarray:
    """dB >= 잡음 바닥(문장 구간 dB 의 noise_pct 백분위) + rel_db 인 프레임."""
    nf = n_frames(seg.start_ms, seg.end_ms, int(cfg.frame_ms))
    if nf == 0:
        return np.zeros(0, dtype=bool)
    audio = seg_samples(wav_16k, seg.start_ms, seg.end_ms)
    db = rms_db_frames(audio, nf, cfg)
    floor = np.percentile(db, float(cfg.c1.rms.noise_pct))
    return db >= floor + float(cfg.c1.rms.rel_db)


def fuse(vad, rms, mode: str) -> np.ndarray:
    """combine: AND / OR / VAD / RMS."""
    if mode == "AND":
        return np.logical_and(vad, rms)
    if mode == "OR":
        return np.logical_or(vad, rms)
    if mode == "VAD":
        return np.asarray(vad, dtype=bool)
    if mode == "RMS":
        return np.asarray(rms, dtype=bool)
    raise ValueError(f"c1.combine 은 AND|OR|VAD|RMS 중 하나여야 함: {mode!r}")


def speech_mask(wav_16k: np.ndarray, seg, cfg) -> np.ndarray:
    """설정 c1.combine 에 따라 필요한 마스크만 계산해 결합합니다."""
    mode = str(cfg.c1.combine)
    vad = vad_mask(wav_16k, seg, cfg) if mode in ("AND", "OR", "VAD") else None
    rms = rms_mask(wav_16k, seg, cfg) if mode in ("AND", "OR", "RMS") else None
    if vad is None:
        vad = np.zeros_like(rms)
    if rms is None:
        rms = np.zeros_like(vad)
    return fuse(vad, rms, mode)


def speech_span_ms(wav_16k: np.ndarray, cfg) -> int:
    """음성 전체에서 첫 True ~ 마지막 True 프레임 길이(ms). True 가 없으면 0. 보정 단계가 재사용합니다."""
    frame_ms = int(cfg.frame_ms)
    dur_ms = len(wav_16k) * 1000 // SR
    seg = SimpleNamespace(start_ms=0, end_ms=dur_ms)
    idx = np.flatnonzero(speech_mask(wav_16k, seg, cfg))
    if idx.size == 0:
        return 0
    return int(idx[-1] - idx[0] + 1) * frame_ms
