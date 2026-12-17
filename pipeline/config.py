"""파이프라인 기본 경로 및 단계별 설정 상수."""

from __future__ import annotations


# 파이프라인 폴더(pipeline/)

WORKSPACE_SUBDIRS = [
    "input",
    "s0_media",
    "s1_preprocess",
    "s2_asr",
    "s2_refs",
    "s4_tts",
    "s4_moss",
    "s5_post_mix",
    "output",
]

KOREAN_SPS = 4.9

# 앞단(앞단 환경에서 실행): 분리 Mel-Band RoFormer, 받아쓰기 WhisperX large-v3-turbo + 낱말 정렬
SEPARATOR_MODEL = "vocals_mel_band_roformer.ckpt"   # Kimberley Jensen 의 보컬 모델(audio-separator 가 받음)
# dubsel(칸 정보·덩어리 나누기)이 쓰는 목소리만 따로 뽑는 모델. dubsel 설정값이 htdemucs 목소리에 맞춰져 있어서
# RoFormer 목소리(TTS 참고 음성·배경음)와 별도로 둡니다
DUBSEL_SEPARATOR_MODEL = "htdemucs.yaml"
ASR_MODEL = "large-v3-turbo"   # faster-whisper 가 mobiuslabsgmbh/faster-whisper-large-v3-turbo 로 받음
ASR_LANGUAGE = "en"
ASR_BATCH = 16

# MOSS-TTS v1.5 기본 샘플링·음색 통일 설정 (moss-tts-service A/B 검증값)
MOSS_DEFAULT_TEMPERATURE = 1.4
MOSS_DEFAULT_TOP_P = 0.8
MOSS_DEFAULT_TOP_K = 25
MOSS_DEFAULT_REPETITION_PENALTY = 1.0
MOSS_DEFAULT_REF_STRATEGY = "speaker_first"  # speaker_first | segment_first

# Stage 5 타임라인 정렬·리믹싱 기본 설정
MIX_OUTPUT_SAMPLE_RATE = 48000
MIX_BGM_VOLUME = 0.85
MIX_VOCAL_VOLUME = 1.15
MIX_TARGET_RMS_DB = -18.0
MIX_MAX_SPEED_CLAMP = 1.10
MIX_OVERFLOW_SPEED_CLAMP = 1.35  # 그대로 두면 끝부분이 잘릴 때만 쓰는 배속 상한
MIX_MIN_INTER_SEGMENT_PAUSE_SEC = 0.20
MIX_MAX_HEADROOM_BORROW_SEC = 1.20

# 번역에서 허용하는 영어 약어와 읽는 음절 수(pipeline/translate/translator.py)
ACRONYM_SYL = {"AI": 2, "LLM": 3, "GPU": 3, "CPU": 3, "VRAM": 3, "API": 3}
