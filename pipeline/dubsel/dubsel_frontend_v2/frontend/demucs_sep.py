"""S2 옵션: demucs htdemucs 보컬 분리 (주 환경, 파이썬 API).

최신 torchaudio 에서 torchaudio.save 가 깨지므로 demucs CLI/torchaudio 입출력을 쓰지 않습니다.
demucs.pretrained.get_model + demucs.apply.apply_model 을 직접 부르고 soundfile 로 저장합니다
(저장은 enhance.py 가 io_audio.write_wav 로 합니다). 시그니처는 demucs 4.1.0 소스에서 확인:
  get_model(name, repo=None) ; apply_model(model, mix[1,C,T], shifts, split, overlap, device, segment, ...)
  model.sources / model.samplerate / model.audio_channels
정규화((wav-mean)/std → 분리 → *std+mean)는 demucs.api.Separator.separate_tensor 와 같습니다.
실패는 SeparateError — 대체 필터로 몰래 넘어가지 않습니다.
"""
import inspect

import numpy as np

from . import io_audio


class SeparateError(RuntimeError):
    pass


class DemucsSeparator:
    """실제 모델 래퍼. apply(mix (1,C,T) float32) -> (1,S,C,T) float32 (numpy)."""

    def __init__(self, dcfg: dict, device: str):
        try:
            from demucs.pretrained import get_model
        except Exception as e:  # noqa: BLE001
            raise SeparateError(f"demucs import failed: {type(e).__name__}: {e}") from None
        try:
            self.model = get_model(dcfg["model"])
        except Exception as e:  # noqa: BLE001
            raise SeparateError(f"cannot load demucs model {dcfg['model']}: {type(e).__name__}: {e}") from None
        self.name = dcfg["model"]
        self.sources = list(self.model.sources)
        self.samplerate = int(self.model.samplerate)
        self.audio_channels = int(self.model.audio_channels)
        self.device = device
        self.dcfg = dcfg
        from demucs.apply import apply_model
        self.signature = str(inspect.signature(apply_model))

    def apply(self, mix: np.ndarray) -> np.ndarray:
        import torch
        from demucs.apply import apply_model
        seg = self.dcfg.get("segment_sec")
        with torch.no_grad():
            out = apply_model(self.model, torch.from_numpy(mix), shifts=int(self.dcfg["shifts"]),
                              split=bool(self.dcfg["split"]), overlap=float(self.dcfg["overlap"]),
                              device=self.device, progress=False,
                              segment=float(seg) if seg else None)
        return out.cpu().numpy().astype(np.float32)


def vocals_from_mixture(x: np.ndarray, sr: int, sep) -> tuple[np.ndarray, dict]:
    """모노 입력 x(sr) → 보컬 모노(같은 sr, 같은 길이). 배경음이 필요하면 separate_mixture 를 씁니다."""
    voc, _bgm, info = separate_mixture(x, sr, sep)
    return voc, info


def separate_mixture(x: np.ndarray, sr: int, sep) -> tuple[np.ndarray, np.ndarray, dict]:
    """모노 입력 x(sr) → (보컬, 배경음) 둘 다 모노·같은 sr·같은 길이.
    배경음 = vocals 를 뺀 나머지 소스(drums/bass/other)의 합 — 최종 리믹스에서 TTS 음성 아래에 깝니다.
    sep 은 sources/samplerate/audio_channels/apply 를 가진 객체."""
    if "vocals" not in sep.sources:
        raise SeparateError(f"model has no 'vocals' source: {sep.sources}")
    xm = io_audio.resample(x, sr, sep.samplerate)
    wav = np.tile(xm[None, :], (sep.audio_channels, 1)).astype(np.float32)
    ref = wav.mean(0)
    mean, std = float(ref.mean()), float(ref.std()) + 1e-8
    try:
        out = sep.apply(((wav - mean) / std)[None].astype(np.float32))
    except SeparateError:
        raise
    except Exception as e:  # noqa: BLE001
        raise SeparateError(f"demucs apply failed: {type(e).__name__}: {e}") from None
    out = out * std + mean
    vi = sep.sources.index("vocals")
    v = out[0, vi].mean(axis=0)
    others = [i for i in range(len(sep.sources)) if i != vi]
    b = out[0, others].sum(axis=0).mean(axis=0) if others else np.zeros_like(v)

    def _fit(a):
        y = io_audio.resample(a.astype(np.float32), sep.samplerate, sr)
        if len(y) < len(x):
            y = np.pad(y, (0, len(x) - len(y)))
        return y[:len(x)].astype(np.float32)

    return _fit(v), _fit(b), {"model": getattr(sep, "name", None), "sources": list(sep.sources),
                              "model_samplerate": sep.samplerate, "model_channels": sep.audio_channels,
                              "signature": getattr(sep, "signature", None)}
