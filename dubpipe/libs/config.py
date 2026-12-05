"""파이프라인 기본 경로 및 단계별 설정 상수."""

from __future__ import annotations

from pathlib import Path

# dubbing_pipeline/config.py 기준 상위 디렉토리(= Pipeline.py가 위치한 프로젝트 루트)
BASE_DIR = Path(__file__).resolve().parent.parent
ENTRY_SCRIPT = BASE_DIR / "Pipeline.py"

DEFAULT_VENV_DIR = BASE_DIR / ".venv"
DEFAULT_REQUIREMENTS_FILE = BASE_DIR / "requirements.txt"
DEFAULT_MODELS_DIR = BASE_DIR / "models"
DEFAULT_WORK_DIR = BASE_DIR / "dubbing_interactive_workspace"

DEFAULT_TORCH_CUDA_INDEX_URL = "https://download.pytorch.org/whl/cu128"
BOOTSTRAPPED_ENV_VAR = "_PIPELINE_VENV_BOOTSTRAPPED"
_BOOTSTRAPPED_ENV_VAR = BOOTSTRAPPED_ENV_VAR

# NVIDIA GPU 환경에서 별도 CUDA 휠 인덱스로 우선 설치할 PyTorch 패키지명
TORCH_PACKAGE_NAMES = {"torch", "torchaudio"}

# NVIDIA GPU 환경에서 Faster-Whisper GPU 실행용으로 함께 설치할 CUDA 12 런타임 패키지
CUDA_RUNTIME_PIP_PACKAGES: list[str] = [
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12",
    "nvidia-cuda-runtime-cu12",
]

WORKSPACE_SUBDIRS = [
    "input",
    "s0_media",
    "s1_preprocess",
    "s2_refs",
    "s4_tts",
    "s5_post_mix",
    "output",
]

KOREAN_SPS = 4.9

DEFAULT_WHISPER_MODEL = "large-v3-turbo"
DEFAULT_CLAUDE_MODEL_ID = "claude-sonnet-4-6"
DEFAULT_MAX_CONCURRENCY = 10

MIN_SEG_REF_SEC = 1.5
MIN_SEG_SNR_DB = 12.0
CFG_VALUE = 2.0
INFERENCE_TIMESTEPS = 10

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
    "2. 발화 음절 수 엄수: 실제 소리 내어 읽을 때의 한국어 발화 음절 수가 목표 음절 수(target_syllables, ±15%) "
    "이내에 들어오도록 문장 길이를 조절하세요.\n"
    "3. 출력 형식: 반드시 JSON 형식 {\"translation\": \"한국어 더빙 대사\"} 로만 응답하세요."
)
