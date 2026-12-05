"""Stage 4: VoxCPM2 세그먼트별 동적 참조 음성 추출 & 조건부 음색 복제 TTS."""

from __future__ import annotations

import gc
import json
import os
import sys
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import CFG_VALUE, INFERENCE_TIMESTEPS, MIN_SEG_REF_SEC, MIN_SEG_SNR_DB
from .utils import estimate_snr_db, log_vram

if TYPE_CHECKING:
    import numpy as np


def _scan_local_voxcpm_dir(models_dir: Path) -> Path | None:
    for cfg_path in models_dir.rglob("config.json"):
        try:
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            if str(cfg_data.get("architecture", "")).lower().startswith("voxcpm"):
                return cfg_path.parent
        except Exception:
            continue
    return None


def find_local_voxcpm_dir(models_dir: Path) -> Path | None:
    """로컬 models 폴더에서 VoxCPM 체크포인트 탐색 (필요 시 zip 압축 해제)"""
    found = _scan_local_voxcpm_dir(models_dir)
    if found is not None:
        return found

    for z_path in models_dir.glob("*.zip"):
        print(f"[Stage 4] 모델 압축 파일 해제 중: {z_path.name}")
        with zipfile.ZipFile(z_path, "r") as zf:
            zf.extractall(models_dir)

    return _scan_local_voxcpm_dir(models_dir)


def load_voxcpm_direct_to_vram(
    hf_model_id: str,
    device: str = "cuda",
    load_denoiser: bool = False,
    optimize: bool = False,
    lora_weights_path: str | None = None,
) -> Any:
    """CPU RAM에 모델/가중치 사전을 적재하지 않고 바로 GPU VRAM에 생성·스트리밍 적재"""
    import torch
    from safetensors import safe_open
    from voxcpm import VoxCPM
    from voxcpm.model import voxcpm2 as voxcpm2_mod
    from voxcpm.model.voxcpm2 import VoxCPM2Model

    if not torch.cuda.is_available() or str(device).startswith("cpu"):
        return VoxCPM.from_pretrained(
            hf_model_id=hf_model_id,
            load_denoiser=load_denoiser,
            optimize=optimize,
            device=device,
            lora_weights_path=lora_weights_path,
        )

    orig_from_local = VoxCPM2Model.__dict__["from_local"]

    @classmethod
    def _direct_vram_from_local(
        cls,
        path: str,
        optimize: bool = True,
        training: bool = False,
        device: str | None = None,
        lora_config=None,
    ):
        cuda_idx = torch.cuda.current_device()
        cuda_dev = f"cuda:{cuda_idx}" if device in (None, "auto", "cuda") else str(device)

        with open(os.path.join(path, "config.json"), "r", encoding="utf-8") as cfg_f:
            config = voxcpm2_mod.VoxCPMConfig.model_validate_json(cfg_f.read())

        tokenizer = voxcpm2_mod.LlamaTokenizerFast.from_pretrained(path)
        audio_vae_config = getattr(config, "audio_vae_config", None)

        # 1) AudioVAEV2를 GPU VRAM에 float32로 직접 생성
        with torch.device(cuda_dev):
            audio_vae = (
                voxcpm2_mod.AudioVAEV2(config=audio_vae_config)
                if audio_vae_config is not None
                else voxcpm2_mod.AudioVAEV2()
            )
        audio_vae = audio_vae.to(device=cuda_dev, dtype=torch.float32)

        # 2) VoxCPM2Model 본체를 GPU VRAM에 설정 dtype(bfloat16 등)으로 직접 생성
        lm_dtype = voxcpm2_mod.get_dtype(config.dtype)
        orig_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(lm_dtype)
            with torch.device(cuda_dev):
                model = cls(config, tokenizer, audio_vae, lora_config, device=cuda_dev)
        finally:
            torch.set_default_dtype(orig_dtype)

        if not training:
            model = model.to(device=cuda_dev, dtype=lm_dtype)
        model.audio_vae = model.audio_vae.to(device=cuda_dev, dtype=torch.float32)

        # 3) AudioVAE 가중치를 GPU VRAM으로 직접 로드 (float32 정밀도 유지)
        audiovae_st_path = os.path.join(path, "audiovae.safetensors")
        audiovae_pth_path = os.path.join(path, "audiovae.pth")
        if os.path.exists(audiovae_st_path):
            print(f"Loading AudioVAE directly to {cuda_dev}: {audiovae_st_path}", file=sys.stderr)
            with safe_open(audiovae_st_path, framework="pt", device=cuda_dev) as f:
                vae_sd = {k: f.get_tensor(k) for k in f.keys()}
            model.audio_vae.load_state_dict(vae_sd, strict=False)
            del vae_sd
        elif os.path.exists(audiovae_pth_path):
            print(f"Loading AudioVAE directly to {cuda_dev}: {audiovae_pth_path}", file=sys.stderr)
            ckpt = torch.load(audiovae_pth_path, map_location=cuda_dev, weights_only=True)
            vae_sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            model.audio_vae.load_state_dict(vae_sd, strict=False)
            del ckpt, vae_sd
        else:
            raise FileNotFoundError(
                f"AudioVAE 체크포인트를 찾을 수 없습니다: {audiovae_st_path} 또는 {audiovae_pth_path}"
            )

        # 4) model.safetensors를 텐서 단위로 디스크에서 GPU VRAM 파라미터에 직접 스트리밍 복사
        safetensors_path = os.path.join(path, "model.safetensors")
        pytorch_model_path = os.path.join(path, "pytorch_model.bin")
        if os.path.exists(safetensors_path):
            print(f"Streaming model safetensors directly to {cuda_dev}: {safetensors_path}", file=sys.stderr)
            params = dict(model.named_parameters())
            buffers = dict(model.named_buffers())
            deferred = {}
            with safe_open(safetensors_path, framework="pt", device=cuda_dev) as f:
                for k in f.keys():
                    if k.startswith("audio_vae."):
                        continue
                    tensor = f.get_tensor(k)
                    if k in params:
                        with torch.no_grad():
                            params[k].copy_(tensor)
                    elif k in buffers:
                        with torch.no_grad():
                            buffers[k].copy_(tensor)
                    else:
                        deferred[k] = tensor
                    del tensor
            if deferred:
                model.load_state_dict(deferred, strict=False)
                del deferred
            del params, buffers
        elif os.path.exists(pytorch_model_path):
            print(f"Loading pytorch_model.bin directly to {cuda_dev}: {pytorch_model_path}", file=sys.stderr)
            ckpt = torch.load(pytorch_model_path, map_location=cuda_dev, weights_only=True)
            model_sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            model_sd = {k: v for k, v in model_sd.items() if not k.startswith("audio_vae.")}
            model.load_state_dict(model_sd, strict=False)
            del ckpt, model_sd
        else:
            raise FileNotFoundError(
                f"모델 가중치 파일을 찾을 수 없습니다: {safetensors_path} 또는 {pytorch_model_path}"
            )

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        if training:
            return model
        return model.to(model.device).eval().optimize(disable=not optimize)

    VoxCPM2Model.from_local = _direct_vram_from_local
    try:
        return VoxCPM.from_pretrained(
            hf_model_id=hf_model_id,
            load_denoiser=load_denoiser,
            optimize=optimize,
            device=device,
            lora_weights_path=lora_weights_path,
        )
    finally:
        VoxCPM2Model.from_local = orig_from_local


def select_segment_reference(
    vocal_full: np.ndarray,
    vocal_sr: int,
    seg: dict[str, Any],
    fallback_ref_path: Path,
    s2_refs_dir: Path,
) -> tuple[Path, str, float]:
    import soundfile as sf

    s_idx = max(0, int(seg["start_sec"] * vocal_sr))
    e_idx = min(len(vocal_full), int(seg["end_sec"] * vocal_sr))
    clip = vocal_full[s_idx:e_idx]
    dur_sec = len(clip) / float(vocal_sr) if vocal_sr > 0 else 0.0
    snr_db = estimate_snr_db(clip, vocal_sr)

    if dur_sec >= MIN_SEG_REF_SEC and snr_db >= MIN_SEG_SNR_DB:
        seg_ref_path = s2_refs_dir / f"seg_{seg['segment_id']:04d}_ref.wav"
        sf.write(str(seg_ref_path), clip, vocal_sr)
        return seg_ref_path, "FULL_SEG_REF", snr_db

    return fallback_ref_path, "GLOBAL_FALLBACK", snr_db


def stage4_synthesize_tts(
    segments_manifest: list[dict[str, Any]],
    vocals_wav: Path,
    fallback_ref_path: Path,
    models_dir: Path,
    work_dir: Path,
    device_str: str,
    voxcpm_model_override: str | None = None,
    voxcpm_lora_path: str | None = None,
) -> int:
    import librosa
    import numpy as np
    import soundfile as sf
    import torch

    s2_refs_dir = work_dir / "s2_refs"
    s4_tts_dir = work_dir / "s4_tts"
    s2_refs_dir.mkdir(parents=True, exist_ok=True)
    s4_tts_dir.mkdir(parents=True, exist_ok=True)

    if voxcpm_model_override:
        voxcpm_model_id = voxcpm_model_override
    else:
        local_voxcpm_dir = find_local_voxcpm_dir(models_dir)
        voxcpm_model_id = str(local_voxcpm_dir) if local_voxcpm_dir else "openbmb/VoxCPM2"

    full_vocal_wav, full_vocal_sr = sf.read(str(vocals_wav), dtype="float32")
    if full_vocal_wav.ndim > 1:
        full_vocal_wav = np.mean(full_vocal_wav, axis=1)

    print(f"[Stage 4] VoxCPM 직접 VRAM 로드 중: {voxcpm_model_id} (device={device_str})")
    voxcpm_model = load_voxcpm_direct_to_vram(
        hf_model_id=voxcpm_model_id,
        load_denoiser=False,
        optimize=False,
        device=device_str,
        lora_weights_path=voxcpm_lora_path,
    )
    out_sr = int(voxcpm_model.tts_model.sample_rate)
    log_vram("Stage 4 VoxCPM Loaded Directly to VRAM")

    try:
        for seg in segments_manifest:
            ref_wav_path, ref_mode, snr_db = select_segment_reference(
                full_vocal_wav, full_vocal_sr, seg, fallback_ref_path, s2_refs_dir
            )
            raw_wav = s4_tts_dir / f"seg_{seg['segment_id']:04d}_raw.wav"

            with torch.no_grad():
                wav = voxcpm_model.generate(
                    text=seg["translated_ko"],
                    reference_wav_path=str(ref_wav_path),
                    cfg_value=CFG_VALUE,
                    inference_timesteps=INFERENCE_TIMESTEPS,
                    normalize=False,
                    denoise=False,
                    retry_badcase=True,
                )

            if isinstance(wav, torch.Tensor):
                wav = wav.detach().cpu().numpy()
            wav = np.asarray(wav, dtype=np.float32).squeeze()

            trimmed, _ = librosa.effects.trim(wav, top_db=32)
            if len(trimmed) == 0:
                trimmed = wav
            peak = float(np.max(np.abs(trimmed)))
            if peak > 0.99:
                trimmed = (trimmed / peak * 0.95).astype(np.float32)

            pad_samples = int(0.03 * out_sr)
            padded = np.pad(trimmed, (pad_samples, pad_samples), mode="constant")
            sf.write(str(raw_wav), padded, out_sr)

            tts_dur = round(len(padded) / float(out_sr), 2)
            ratio = round(tts_dur / max(0.2, seg["allowed_duration_sec"]), 3)
            seg["raw_tts_path"] = str(raw_wav)
            seg["raw_tts_duration_sec"] = tts_dur
            seg["duration_ratio"] = ratio
            seg["ref_mode"] = ref_mode
            seg["ref_wav_used"] = ref_wav_path.name
            seg["seg_snr_db"] = snr_db
    finally:
        del voxcpm_model
        log_vram("Unloading VoxCPM TTS")

    print("=" * 100)
    print(f"[Stage 4 OUTPUT] VoxCPM 세그먼트별 동적 참조 TTS 합성 완료 (Sample Rate: {out_sr}Hz)")
    print("=" * 100)
    for seg in segments_manifest:
        status = "정상 통과" if seg["duration_ratio"] <= 1.25 else "길이 초과"
        print(
            f"  Seg #{seg['segment_id']} | "
            f"[{seg['ref_mode']} | Ref={seg['ref_wav_used']} | SNR={seg['seg_snr_db']}dB]"
        )
        print(f'         ├─ 한국어 대사: "{seg["translated_ko"]}"')
        print(
            f"         └─ 실제 TTS 길이: {seg['raw_tts_duration_sec']:.2f}s / "
            f"허용 시간: {seg['allowed_duration_sec']:.2f}s -> "
            f"R = {seg['duration_ratio']:.3f} [{status}] ({seg['raw_tts_path']})"
        )

    return out_sr
