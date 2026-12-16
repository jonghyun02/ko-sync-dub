"""더빙 서버 공통 경로와 설정. 환경변수로 바꿀 수 있다."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path


def _env_str(names: str | tuple[str, ...], default: str) -> str:
    keys = (names,) if isinstance(names, str) else names
    for k in keys:
        v = (os.environ.get(k) or "").strip()
        if v:
            return v
    return default


def _env_int(names: str | tuple[str, ...], default: int, *, min_val: int | None = None, max_val: int | None = None) -> int:
    keys = (names,) if isinstance(names, str) else names
    for k in keys:
        raw = (os.environ.get(k) or "").strip()
        if raw:
            try:
                val = int(raw)
                if (min_val is None or val >= min_val) and (max_val is None or val <= max_val):
                    return val
            except ValueError:
                continue
    return default


def _env_float_str(names: tuple[str, ...], default: str, *, gt: float | None = None, le: float | None = None) -> str:
    for k in names:
        raw = (os.environ.get(k) or "").strip()
        if raw:
            try:
                val = float(raw)
                if math.isfinite(val) and (gt is None or val > gt) and (le is None or val <= le):
                    return raw
            except ValueError:
                continue
    return default

APP_DIR = Path(__file__).resolve().parent          # server/
REPO_DIR = APP_DIR.parent
AGENTS_DIR = APP_DIR / "agents"                      # 시작 전 대화 에이전트·번역
PIPELINE_DIR = REPO_DIR / "pipeline"                 # 구조도 단계(import pipeline.xxx)
EXTENSION_DIR = REPO_DIR / "extension"               # 크롬 확장(/extension.zip 으로 내려 줌)
# 도커 없이 직접 돌릴 때 쓰는 저장소 가상환경. 도커는 conda 환경이라 없음.
VENV_DIR = REPO_DIR / ".venv"


def _repo_path(value: str | Path) -> Path:
    """환경변수로 받은 경로. 상대 경로는 저장소 루트 기준 절대 경로로 정규화한다."""
    p = Path(value)
    return p.resolve() if p.is_absolute() else (REPO_DIR / p).resolve()


# 모델 가중치를 받아 두는 자리(MOSS-TTS 등). 도커는 볼륨을 DUBAPP_MODELS_DIR 로 준다.
MODELS_DIR = _repo_path(_env_str("DUBAPP_MODELS_DIR", str(REPO_DIR / "models")))

# 서버 모듈은 서로를 이름으로 부른다(import intake_agent). 에이전트를 agents/ 에 나눠 두어도 같은 이름으로
# 찾도록 server/agents 를, pipeline 패키지를 찾도록 저장소 루트를 sys.path 에 넣는다.
for _p in (APP_DIR, AGENTS_DIR, REPO_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(1, str(_p))
JOBS_DIR = _repo_path(_env_str("DUBAPP_JOBS_DIR", str(APP_DIR / "jobs")))
WORKER_SCRIPT = APP_DIR / "worker.py"

HOST = "127.0.0.1"
PORT = _env_int("DUBAPP_PORT", 8765, min_val=1, max_val=65535)

# 도커 컨테이너 안에서 돌 때(compose.yaml 이 1 로 줌). 컨테이너의 0.0.0.0 에서 듣고, 바깥에는 compose 가
# 호스트의 127.0.0.1 로만 포트를 연다. PUBLIC_PORT 는 호스트 쪽 포트(결과 주소·Host 검사에 씀).
CONTAINER = _env_str("DUBAPP_CONTAINER", "0") == "1"
BIND = _env_str("DUBAPP_BIND", "0.0.0.0" if CONTAINER else HOST)
PUBLIC_PORT = _env_int("DUBAPP_PUBLIC_PORT", PORT, min_val=1, max_val=65535)
# compose.yaml 이 "포트를 호스트의 127.0.0.1 에만 열었다"는 표시로 1 을 준다. 없으면 컨테이너 밖 요청은 받지 않는다(remote.docker_client_ok).
LOOPBACK_PUBLISHED = _env_str("DUBAPP_LOOPBACK_PUBLISHED", "0") == "1"
# 도커 Tailscale 사이드카 모드(compose.tailscale.yaml): tailscaled LocalAPI 유닉스 소켓 경로.
TAILSCALE_SOCKET = _env_str("DUBAPP_TAILSCALE_SOCKET", "").strip()

# LLM 은 Claude API. 키는 환경변수(도커는 .env)의 ANTHROPIC_API_KEY(없으면 '키가 없다', llm.provider).
# 번역(pipeline/translate: 번역단 + 검사단)은 Claude Haiku 5.5 를 추론(thinking) 없이 부른다(수업 조건상 추론형 모델 금지).
CLAUDE_MODEL = _env_str("DUBAPP_CLAUDE_MODEL", "claude-haiku-5-5")
# 대화 에이전트(시작 전 대화)는 도구 고르기·판단이 필요해서 따로. 추론 수준은 low·medium·high·xhigh·max.
CLAUDE_AGENT_MODEL = _env_str("DUBAPP_CLAUDE_AGENT_MODEL", "claude-sonnet-5-5")
CLAUDE_AGENT_EFFORT = _env_str("DUBAPP_CLAUDE_AGENT_EFFORT", "medium")

# 영상 받기(yt-dlp). 립싱크 화질 때문에 1080p 까지, h264 우선.
# 세로 영상(쇼츠 1080x1920)도 있어서 높이가 아니라 짧은 변(res)으로 1080 까지 고른다.
# 직접 실행 때는 가상환경(.venv)에 늘 최신으로 넣은 것을 먼저 쓴다(PATH 의 오래된 yt-dlp 가 가리지 않게).
# 도커 이미지에는 그 가상환경이 없어서 PATH 의 yt-dlp(conda 환경 dub)를 쓴다.
# 가상환경의 yt-dlp.exe 는 파이썬 절대 경로가 박힌 실행기라 저장소를 옮기면 깨지므로 python -m yt_dlp 로 부른다.
# 명령 목록이라 부를 때는 [*YTDLP_CMD, 인자...].
def _ytdlp_cmd() -> list[str]:
    custom = _env_str("DUBAPP_YTDLP", "")
    if custom:
        return [custom]
    venv = VENV_DIR
    if (venv / "Scripts" / "python.exe").is_file() and (venv / "Lib" / "site-packages" / "yt_dlp").is_dir():
        return [str(venv / "Scripts" / "python.exe"), "-m", "yt_dlp"]
    return ["yt-dlp"]


YTDLP_CMD = _ytdlp_cmd()
YTDLP_FORMAT = "bv*[vcodec^=avc1]+ba[ext=m4a]/bv*+ba/b"
YTDLP_SORT = "res:1080"

# 받은 그대로 쓰는 외부 프로그램 자리(도커 없이 직접 돌릴 때 채움, git 에는 안 올라감)
THIRD_PARTY_DIR = REPO_DIR / "third_party"
FFMPEG_DIR = THIRD_PARTY_DIR / "ffmpeg" / "bin"

# 립싱크: VidDub (Wan2.1-VACE 1.3B 기반 2-step 전구간 립싱크 + 장면 분할·측면 보호)
# 도커 이미지는 /opt/VidDub 와 conda 환경 viddub 을 DUBAPP_VIDDUB_DIR·DUBAPP_VIDDUB_PY 로 준다.
# 아래 기본값은 도커 없이 직접 돌릴 때 third_party\VidDub 에 두는 자리.
VIDDUB_DIR = _repo_path(_env_str("DUBAPP_VIDDUB_DIR", str(THIRD_PARTY_DIR / "VidDub")))
VIDDUB_PY = _repo_path(_env_str("DUBAPP_VIDDUB_PY", str(VIDDUB_DIR / ".venv" / "Scripts" / "python.exe")))
VIDDUB_WEIGHTS = _repo_path(_env_str("DUBAPP_VIDDUB_WEIGHTS", str(VIDDUB_DIR / "weights")))
LIPSYNC_TOOLS = PIPELINE_DIR / "lipsync"
VIDDUB_RUNNER = _repo_path(_env_str("DUBAPP_VIDDUB_RUNNER", str(LIPSYNC_TOOLS / "run_viddub.py")))
_raw_viddub_mode = _env_str("DUBAPP_VIDDUB_MODE", "profile").lower()
VIDDUB_MODE = _raw_viddub_mode if _raw_viddub_mode in ("profile", "mouth", "jaw", "raw") else "profile"
os.environ["VIDDUB_DIR"] = str(VIDDUB_DIR)
os.environ["VIDDUB_WEIGHT_ROOT"] = str(VIDDUB_WEIGHTS)


# 앞단(분리·받아쓰기): Mel-Band RoFormer(audio-separator) + WhisperX large-v3-turbo·낱말 정렬. whisperx 가 torch 2.8 을
# 요구해서 앞단 가상환경의 파이썬으로 pipeline/separate.py·transcribe.py 를 띄운다. 도커 이미지는 conda 환경 front 를 준다.
FRONT_PY = _repo_path(_env_str("DUBAPP_FRONT_PY", str(THIRD_PARTY_DIR / "front" / ".venv" / "Scripts" / "python.exe")))
SEPARATE_SCRIPT = PIPELINE_DIR / "separate.py"
ASR_SCRIPT = PIPELINE_DIR / "transcribe.py"
# RoFormer 모델 파일을 받아 두는 곳(처음 분리할 때 약 0.9GB 받음)
SEPARATOR_MODEL_DIR = _repo_path(_env_str("DUBAPP_SEPARATOR_MODELS", str(REPO_DIR / "models" / "audio-separator")))


def front_missing() -> list[str]:
    """분리·받아쓰기에 필요한데 없는 것(없으면 그 단계에서 멈춤)."""
    need = {"앞단 가상환경 파이썬": FRONT_PY, "분리 도구": SEPARATE_SCRIPT, "받아쓰기 도구": ASR_SCRIPT}
    return [f"{name}: {path}" for name, path in need.items() if not Path(path).exists()]


# 목소리 합성: MOSS-TTS 4B(MOSS-TTS-Local-Transformer-v1.5, 12GB 카드에 들어가는 판). torch·transformers 판이
# 저장소 가상환경과 달라서 따로 만든 MOSS 가상환경의 파이썬으로 pipeline/tts.py 를 띄운다.
# 도커 이미지는 conda 환경 moss 를 DUBAPP_MOSS_PY 로 준다. 모델·코덱은 폴더 경로나 HuggingFace 이름(처음 쓸 때 받음).
MOSS_PY = _repo_path(_env_str("DUBAPP_MOSS_PY", str(THIRD_PARTY_DIR / "MOSS-TTS" / ".venv" / "Scripts" / "python.exe")))
def _model_ref(value: str | None, default: str) -> str:
    """모델 자리: 비어 있으면 기본값, HF 이름(조직/이름)은 그대로, 폴더 경로는 저장소 기준 절대 경로로."""
    val = (value or "").strip() or default
    p = Path(val)
    if p.is_absolute() or val.startswith(".") or "\\" in val or (REPO_DIR / p).exists():
        return str(_repo_path(val))
    return val


MOSS_MODEL = _model_ref(os.environ.get("DUBAPP_MOSS_MODEL"), "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5")
MOSS_CODEC = _model_ref(os.environ.get("DUBAPP_MOSS_CODEC"), "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2")
TTS_SCRIPT = PIPELINE_DIR / "tts.py"
_raw_tts_strategy = _env_str(("DUBAPP_TTS_REF_STRATEGY", "MOSS_TTS_REF_STRATEGY"), "speaker_first")
TTS_REF_STRATEGY = _raw_tts_strategy if _raw_tts_strategy in ("speaker_first", "segment_first") else "speaker_first"
TTS_TEMPERATURE = _env_float_str(("DUBAPP_TTS_TEMPERATURE", "MOSS_TTS_TEMPERATURE"), "1.4", gt=0.0)
TTS_TOP_P = _env_float_str(("DUBAPP_TTS_TOP_P", "MOSS_TTS_TOP_P"), "0.8", gt=0.0, le=1.0)
TTS_TOP_K = str(_env_int(("DUBAPP_TTS_TOP_K", "MOSS_TTS_TOP_K"), 25, min_val=1))
TTS_REPETITION_PENALTY = _env_float_str(("DUBAPP_TTS_REPETITION_PENALTY", "MOSS_TTS_REPETITION_PENALTY"), "1.0", gt=0.0)


def moss_missing() -> list[str]:
    """목소리 합성에 필요한데 없는 것(없으면 목소리 단계에서 멈춤)."""
    need = {"MOSS-TTS 가상환경 파이썬": MOSS_PY, "합성 도구": TTS_SCRIPT}
    for name, value in (("MOSS-TTS 모델", MOSS_MODEL), ("MOSS 소리 코덱", MOSS_CODEC)):
        if Path(value).is_absolute():  # 폴더 경로로 준 것만 있는지 본다(HF 이름은 처음 쓸 때 받음)
            need[name] = Path(value)
    return [f"{name}: {path}" for name, path in need.items() if not Path(path).exists()]


def viddub_missing() -> list[str]:
    """립싱크(VidDub)에 필요한데 없는 것(없으면 입모양 단계에서 멈춤). 도커는 컨테이너 시작 때 가중치를 받는다."""
    need = {
        "VidDub 가상환경 파이썬": VIDDUB_PY,
        "VidDub 코드": VIDDUB_DIR / "scripts" / "infer.py",
        "VidDub 장면 합성 패치": VIDDUB_DIR / "viddub" / "full_context" / "shot_composite.py",
        "VidDub 설정(config.json)": VIDDUB_WEIGHTS / "VidDub" / "config.json",
        "VidDub DiT 가중치": VIDDUB_WEIGHTS / "VidDub" / "dit" / "diffusion_pytorch_model.safetensors",
        "VidDub VACE 가중치": VIDDUB_WEIGHTS / "VidDub" / "vace" / "diffusion_pytorch_model.safetensors",
        "VidDub 오디오 어댑터": VIDDUB_WEIGHTS / "VidDub" / "audio_adapter" / "model.safetensors",
        "Wan2.1-VACE 기본 가중치": VIDDUB_WEIGHTS / "Wan2.1-VACE-1.3B" / "diffusion_pytorch_model.safetensors",
        "Wan2.1 VAE 가중치": VIDDUB_WEIGHTS / "Wan2.1-VACE-1.3B" / "Wan2.1_VAE.pth",
        "Wan2.1 T5 인코더": VIDDUB_WEIGHTS / "Wan2.1-VACE-1.3B" / "models_t5_umt5-xxl-enc-bf16.pth",
        "Wan2.1 T5 토크나이저": VIDDUB_WEIGHTS / "Wan2.1-VACE-1.3B" / "google" / "umt5-xxl",
        "Whisper-small 가중치": VIDDUB_WEIGHTS / "whisper-small" / "model.safetensors",
    }
    return [f"{name}: {path}" for name, path in need.items() if not path.exists()]


def _extend_path() -> None:
    """윈도 직접 실행 때 받아 둔 ffmpeg 와 가상환경(.venv)의 yt-dlp·deno 를 PATH 맨 뒤에 붙인다(도커에는 그 폴더가 없어 아무것도 안 함).
    이 PC 에 이미 깔린 것이 있으면 그것이 먼저다. 실행 파일(.cmd)을 거치지 않고 server.py 를 켜도 같게 하려고 여기서 한다."""
    parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    seen = {os.path.normcase(os.path.normpath(p)) for p in parts}
    add = [str(p) for p in (FFMPEG_DIR, VENV_DIR / "Scripts")
           if p.is_dir() and os.path.normcase(os.path.normpath(str(p))) not in seen]
    if add:
        os.environ["PATH"] = os.pathsep.join([*parts, *add])


_extend_path()

# 다른 작업이 GPU 를 이만큼 넘게 쓰고 있으면 시작하지 않는다(MiB).
GPU_BUSY_MIB = _env_int("DUBAPP_GPU_BUSY_MIB", 5000, min_val=0)

# 단계: (키, 화면 이름, 진행률 무게)
STAGES = [
    ("download", "영상 받기", 6),
    ("separate", "목소리·배경음 분리(RoFormer)", 8),
    ("asr", "영어 받아쓰기(WhisperX)", 10),
    ("translate", "한국어 대사 만들기", 10),
    ("tts", "한국어 목소리 합성(MOSS-TTS)", 32),
    ("mix", "길이 맞추기·소리 섞기", 4),
    ("lipsync", "입모양 맞추기", 30),
    ("finish", "마무리", 2),
]
STAGE_KEYS = [k for k, _, _ in STAGES]


def progress_name(lipsync: bool) -> str:
    """립싱크 켬/끔 결과는 진행 파일과 결과 파일을 따로 둔다(앞 단계는 같이 씀)."""
    return "progress_ls.json" if lipsync else "progress.json"


def result_name(lipsync: bool) -> str:
    return "result_ls.mp4" if lipsync else "result.mp4"
