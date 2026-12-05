"""Stage 1: Demucs(htdemucs) 보컬 / 배경음 분리."""

from __future__ import annotations

from pathlib import Path

from .utils import log_vram


def stage1_separate_vocals(
    raw_44k_wav: Path,
    work_dir: Path,
    device_str: str,
) -> tuple[Path, Path]:
    import numpy as np
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    s1_out_dir = work_dir / "s1_preprocess" / "htdemucs" / "raw_44k"
    s1_out_dir.mkdir(parents=True, exist_ok=True)
    vocals_wav = s1_out_dir / "vocals.wav"
    bgm_wav = s1_out_dir / "no_vocals.wav"

    device = torch.device(device_str)
    print(f"Demucs (htdemucs, segment=7.0s, shifts=0, device={device}) 보컬/배경음 분리 실행 중...")

    demucs_model = get_model("htdemucs")
    demucs_model.to(device)
    demucs_model.eval()
    log_vram("Loading Demucs")

    audio_np, sr = sf.read(str(raw_44k_wav), dtype="float32")
    if audio_np.ndim == 1:
        audio_np = np.column_stack([audio_np, audio_np])
    wav_tensor = torch.from_numpy(audio_np.T).unsqueeze(0).to(device)

    # 정규화 및 7.0초 청크 분할 추론 (htdemucs 최대 허용 segment <= 7.8초)
    ref = wav_tensor.mean(0)
    wav_norm = (wav_tensor - ref.mean()) / (ref.std() + 1e-8)

    with torch.no_grad():
        sources = apply_model(
            demucs_model,
            wav_norm,
            segment=7.0,
            shifts=0,
            overlap=0.25,
            device=device,
        )[0]
        sources = sources * (ref.std() + 1e-8) + ref.mean()

    vocal_idx = demucs_model.sources.index("vocals")
    vocals_np = sources[vocal_idx].cpu().numpy().T
    bgm_np = sum(
        sources[i] for i in range(len(demucs_model.sources)) if i != vocal_idx
    ).cpu().numpy().T

    sf.write(str(vocals_wav), np.clip(vocals_np, -0.99, 0.99), sr)
    sf.write(str(bgm_wav), np.clip(bgm_np, -0.99, 0.99), sr)

    demucs_model.to("cpu")
    del demucs_model, wav_tensor, wav_norm, sources, ref
    log_vram("Unloading Demucs")

    print("=" * 80)
    print(" INPUT  ) 혼합 오디오    :", raw_44k_wav.name)
    print("OUTPUT 1) 순수 영어 보컬 :", vocals_wav)
    print("OUTPUT 2) 분리된 배경음  :", bgm_wav)
    print("=" * 80)
    return vocals_wav, bgm_wav
