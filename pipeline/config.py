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

# 앞단(앞단 환경에서 실행): 분리 Mel-Band RoFormer, 받아쓰기 WhisperX large-v3-turbo + 낱말 정렬
SEPARATOR_MODEL = "vocals_mel_band_roformer.ckpt"   # Kimberley Jensen 의 보컬 모델(audio-separator 가 받음)
ASR_MODEL = "large-v3-turbo"   # faster-whisper 가 mobiuslabsgmbh/faster-whisper-large-v3-turbo 로 받음
ASR_LANGUAGE = "en"
ASR_BATCH = 16
DEFAULT_CLAUDE_MODEL_ID = "claude-haiku-5-5"
DEFAULT_MAX_CONCURRENCY = 10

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

# 한국어 발화 음절 계산기 & 영-한 모음 2D 조음 공간 DTW 상수
JUNGSUNG_LIST = [
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ", "ㅙ",
    "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
]
KO_VOWEL_2D = {
    "ㅏ": (0.95, 0.15), "ㅑ": (0.90, 0.15), "ㅐ": (0.80, 0.15), "ㅒ": (0.78, 0.15),
    "ㅘ": (0.85, 0.55), "ㅙ": (0.78, 0.50),
    "ㅓ": (0.65, 0.25), "ㅕ": (0.62, 0.25), "ㅔ": (0.55, 0.20), "ㅖ": (0.52, 0.20),
    "ㅞ": (0.58, 0.55),
    "ㅗ": (0.45, 0.92), "ㅛ": (0.42, 0.92), "ㅜ": (0.30, 0.95), "ㅠ": (0.28, 0.95),
    "ㅝ": (0.55, 0.75), "ㅚ": (0.45, 0.75), "ㅟ": (0.28, 0.75),
    "ㅡ": (0.20, 0.10), "ㅢ": (0.18, 0.08), "ㅣ": (0.15, 0.05),
}
EN_VOWEL_2D = {
    "a": (0.85, 0.15), "e": (0.58, 0.20), "i": (0.20, 0.08),
    "o": (0.48, 0.90), "u": (0.35, 0.85), "y": (0.15, 0.05),
}
ACRONYM_SYL = {"AI": 2, "LLM": 3, "GPU": 3, "CPU": 3, "VRAM": 3, "API": 3}

EN_TO_KO_SYSTEM_PROMPT = (
    "당신은 영어(EN) 영상을 한국어(KO)로 더빙하는 전문 더빙 작가입니다. "
    "눈으로 읽는 자막이 아니라 성우가 입으로 자연스럽게 발화할 '한국어 구어체 더빙 대본'을 작성하세요.\n"
    "[핵심 규칙]\n"
    "1. 어투 자율 선택: 특정 종결어미('~합니다' 등)로 고정하지 말고, 원문 대사의 맥락·감정·화자 분위기에 맞춰 "
    "반말, 해요체, 하십시오체, 감탄사 등 가장 자연스러운 구어체를 선택하세요. 번역투를 피하고 한국어로만 표기하세요.\n"
    "2. 발화 음절 수 엄수: 실제 소리 내어 읽을 때의 한국어 발화 음절 수가 목표 음절 수(target_syllables)를 "
    "넘지 않고 그 75% 이상이 되도록 문장 길이를 조절하세요. 넘으면 말이 빨라져 입모양이 어긋납니다.\n"
    "3. 출력 형식: 반드시 JSON 형식 {\"translation\": \"한국어 더빙 대사\"} 로만 응답하세요."
)
