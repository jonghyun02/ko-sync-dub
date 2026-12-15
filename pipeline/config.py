"""파이프라인 기본 경로 및 단계별 설정 상수."""

from __future__ import annotations

from pathlib import Path

# 파이프라인 폴더(pipeline/)
BASE_DIR = Path(__file__).resolve().parent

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

# 앞단(앞단 환경에서 실행): 분리 Mel-Band RoFormer(기본) 또는 htdemucs, 받아쓰기 WhisperX large-v3-turbo + 낱말 정렬
# 분리 방식 → (audio-separator 모델 파일, 화면 이름). 서버는 DUBAPP_SEPARATOR 로 고른다(server/config.py).
SEPARATORS = {
    "roformer": ("vocals_mel_band_roformer.ckpt", "Mel-Band RoFormer"),  # Kimberley Jensen 의 보컬 모델
    "htdemucs": ("htdemucs.yaml", "htdemucs"),  # Demucs v4(4갈래: 목소리·드럼·베이스·나머지), dubsel 이 쓰는 모델
}
DEFAULT_SEPARATOR = "roformer"
SEPARATOR_MODEL = SEPARATORS[DEFAULT_SEPARATOR][0]
ASR_MODEL = "large-v3-turbo"   # faster-whisper 가 mobiuslabsgmbh/faster-whisper-large-v3-turbo 로 받음
ASR_LANGUAGE = "en"
ASR_BATCH = 16

MIN_SEG_REF_SEC = 1.5
MIN_SEG_SNR_DB = 12.0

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
MIX_MIN_INTER_SEGMENT_PAUSE_SEC = 0.20
MIX_MAX_HEADROOM_BORROW_SEC = 1.20

# 한국어 발화 음절 세기(pipeline/translate 의 count_ko_syllables): 영어 약어를 읽는 음절 수
ACRONYM_SYL = {"AI": 2, "LLM": 3, "GPU": 3, "CPU": 3, "VRAM": 3, "API": 3}
