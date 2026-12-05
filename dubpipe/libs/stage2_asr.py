"""Stage 2: Faster-Whisper 영어 음성 전사 & AutoRefSelector."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import DEFAULT_WHISPER_MODEL, KOREAN_SPS
from .utils import estimate_snr_db, log_vram, register_windows_cuda_dll_dirs


def stage2_transcribe_and_select_ref(
    vocals_wav: Path,
    work_dir: Path,
    device_str: str,
    whisper_model_name: str = DEFAULT_WHISPER_MODEL,
    compute_type_override: str | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    import librosa
    import numpy as np
    import soundfile as sf

    if device_str == "cuda":
        dll_dirs = register_windows_cuda_dll_dirs()
        if dll_dirs:
            print(f"[Stage 2] Windows CUDA DLL 경로 자동 등록 ({len(dll_dirs)}개): {'; '.join(dll_dirs)}")

    from faster_whisper import WhisperModel

    vocal_audio, v_sr = sf.read(str(vocals_wav), dtype="float32")
    if vocal_audio.ndim > 1:
        vocal_audio = np.mean(vocal_audio, axis=1)
    vocal_16k_np = (
        librosa.resample(vocal_audio, orig_sr=v_sr, target_sr=16000)
        if v_sr != 16000
        else vocal_audio
    )

    compute_type = compute_type_override or ("int8_float16" if device_str == "cuda" else "int8")
    print(
        f"[Stage 2] Faster-Whisper ({whisper_model_name}, device={device_str}, "
        f"compute_type={compute_type}, lang='en') 전사 시작..."
    )

    whisper_model = WhisperModel(whisper_model_name, device=device_str, compute_type=compute_type)
    try:
        segs, _ = whisper_model.transcribe(
            vocal_16k_np,
            language="en",
            beam_size=3,
            word_timestamps=True,
            vad_filter=True,
        )
        raw_stt = [
            {
                "start": round(float(s.start), 2),
                "end": round(float(s.end), 2),
                "text": s.text.strip(),
            }
            for s in segs
            if s.text and s.text.strip()
        ]
    finally:
        del whisper_model
        log_vram("Unloading Faster-Whisper")

    # 허용 시간(T_allow) 및 목표 한국어 음절 수(초당 4.9음절) 산출
    segments_manifest: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_stt):
        orig_dur = round(item["end"] - item["start"], 2)
        gap = (
            round(max(0.0, raw_stt[idx + 1]["start"] - item["end"]), 2)
            if idx + 1 < len(raw_stt)
            else 0.8
        )
        allowed_dur = round(orig_dur + min(gap * 0.5, 0.6), 2)
        target_ko_syllables = max(6, int(round(allowed_dur * KOREAN_SPS)))
        segments_manifest.append({
            "segment_id": idx + 1,
            "speaker_id": "SPEAKER_00",
            "start_sec": item["start"],
            "end_sec": item["end"],
            "orig_duration_sec": orig_dur,
            "allowed_duration_sec": allowed_dur,
            "source_en": item["text"],
            "target_ko_syllables": target_ko_syllables,
        })

    if not segments_manifest:
        raise RuntimeError("전사된 영어 문장(raw_stt)이 비어 있습니다. vocals.wav 음성을 확인해 주세요.")

    # AutoRefSelector: SNR이 가장 높은 원화자 참조 음성 자동 추출
    best_snr, best_seg = -999.0, segments_manifest[0]
    for seg in segments_manifest:
        clip = vocal_audio[int(seg["start_sec"] * v_sr) : int(seg["end_sec"] * v_sr)]
        snr = estimate_snr_db(clip, v_sr)
        if snr > best_snr:
            best_snr, best_seg = snr, seg

    ref_wav_path = work_dir / "s2_refs" / "ref_SPEAKER_00.wav"
    ref_clip = vocal_audio[int(best_seg["start_sec"] * v_sr) : int(best_seg["end_sec"] * v_sr)]
    sf.write(str(ref_wav_path), ref_clip, v_sr)

    print("=" * 95)
    print(f"OUTPUT 1) 문장 병합 및 한국어 음절 예산 산출 결과 (총 {len(segments_manifest)}문장):")
    print("-" * 95)
    for s in segments_manifest:
        print(
            f"  Seg #{s['segment_id']} | [{s['start_sec']:5.2f}s ~ {s['end_sec']:5.2f}s] "
            f"(원본 {s['orig_duration_sec']:.2f}s -> 허용 {s['allowed_duration_sec']:.2f}s "
            f"| 목표 한국어: {s['target_ko_syllables']}음절)"
        )
        print(f'         └─ EN 원문: "{s["source_en"]}"')
    print("-" * 95)
    print(
        f"OUTPUT 2) AutoRefSelector 최적 참조 음성: {ref_wav_path} "
        f"(Seg #{best_seg['segment_id']}, SNR={best_snr} dB)"
    )
    print("=" * 95)
    return segments_manifest, ref_wav_path
