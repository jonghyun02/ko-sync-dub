"""더빙 서버 공통 경로와 설정. 환경변수로 바꿀 수 있습니다."""

from __future__ import annotations

import math
import os
import re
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
PIPELINE_DIR = REPO_DIR / "pipeline"                 # 구조도 단계(import pipeline.xxx)


def _repo_path(value: str | Path) -> Path:
    """환경변수로 받은 경로. 상대 경로는 저장소 루트 기준 절대 경로로 정규화합니다."""
    p = Path(value)
    return p.resolve() if p.is_absolute() else (REPO_DIR / p).resolve()


def _repo_path_preserve_symlink(value: str | Path) -> Path:
    """실행 파일 경로를 심볼릭 링크를 풀지 않고 절대 경로로 정규화합니다."""
    p = Path(value)
    return Path(os.path.abspath(str(p if p.is_absolute() else (REPO_DIR / p))))


# 모델 가중치를 받아 두는 자리(MOSS-TTS 등). 도커는 볼륨을 DUBAPP_MODELS_DIR 로 줍니다.
MODELS_DIR = _repo_path(_env_str("DUBAPP_MODELS_DIR", str(REPO_DIR / "models")))

# 서버 모듈은 서로를 이름으로 부르고(import jsonio), pipeline 패키지는 저장소 루트에서 찾습니다.
for _p in (APP_DIR, REPO_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(1, str(_p))
JOBS_DIR = _repo_path(_env_str("DUBAPP_JOBS_DIR", str(APP_DIR / "jobs")))
# 헬스체크(/api/health)가 '아픔'(503)으로 보는 작업 폴더 남은 공간(MB). 더빙 한 번에 원본·분리·합성 소리로 수 GB 를 씁니다
HEALTH_MIN_FREE_MB = _env_int("DUBAPP_HEALTH_MIN_FREE_MB", 2048, min_val=0)
WORKER_SCRIPT = APP_DIR / "worker.py"

HOST = "127.0.0.1"
PORT = _env_int("DUBAPP_PORT", 8765, min_val=1, max_val=65535)

# 컨테이너 안에서는 0.0.0.0 에서 듣고, 바깥에는 compose.yaml 이 호스트의 127.0.0.1 로만 포트를 엽니다.
# PUBLIC_PORT 는 호스트 쪽 포트(결과 주소·Host 검사에 씀).
BIND = _env_str("DUBAPP_BIND", "0.0.0.0")
PUBLIC_PORT = _env_int("DUBAPP_PUBLIC_PORT", PORT, min_val=1, max_val=65535)
# compose.yaml 이 "포트를 호스트의 127.0.0.1 에만 열었다"는 표시로 1 을 줍니다. 없으면 컨테이너 밖 요청은 받지 않습니다(access.docker_client_ok).
LOOPBACK_PUBLISHED = _env_str("DUBAPP_LOOPBACK_PUBLISHED", "0") == "1"
# 시연판: 도커 Tailscale 사이드카 모드(compose.tailscale.yaml)의 tailscaled LocalAPI 유닉스 소켓 경로. 비면 이 PC 전용.
TAILSCALE_SOCKET = _env_str("DUBAPP_TAILSCALE_SOCKET", "").strip()
EXTENSION_DIR = REPO_DIR / "extension"               # 크롬 확장(/extension.zip 으로 노트북에 내려 줌)

# LLM 은 Claude API. 키는 환경변수(도커는 .env)의 ANTHROPIC_API_KEY(없으면 번역 단계가 멈추고 알립니다).
# 번역(pipeline/translate: 번역단 + 검사단)은 Claude Haiku 5.5 를 추론(thinking) 없이 부릅니다(수업 조건상 추론형 모델 금지).
CLAUDE_MODEL = _env_str("DUBAPP_CLAUDE_MODEL", "claude-haiku-5-5")

# 영상 받기(yt-dlp). 립싱크 화질 때문에 1080p 까지, h264 우선.
# 세로 영상(쇼츠 1080x1920)도 있어서 높이가 아니라 짧은 변(res)으로 1080 까지 고릅니다.
# 명령 목록이라 부를 때는 [*YTDLP_CMD, 인자...].
YTDLP_CMD = [_env_str("DUBAPP_YTDLP", "yt-dlp")]
YTDLP_FORMAT = "bv*[vcodec^=avc1]+ba[ext=m4a]/bv*+ba/b"
YTDLP_SORT = "res:1080"

# 립싱크: VidDub 2스텝(공개 모델의 스텝 수가 2로 고정돼 있어 따로 정하지 않습니다). 장면별로 도는 scripts/infer_shots.py 는
# pipeline/lipsync/viddub/ko-sync-dub.patch 로 더한 것입니다. 도커 이미지는 /opt/VidDub, conda 환경 viddub, 볼륨의 가중치 폴더를
# DUBAPP_VIDDUB_* 로 줍니다.
VIDDUB_DIR = _repo_path(_env_str("DUBAPP_VIDDUB_DIR", "/opt/VidDub"))
VIDDUB_PY = _repo_path_preserve_symlink(_env_str("DUBAPP_VIDDUB_PY", "/usr/local/bin/viddub-python"))
VIDDUB_WEIGHTS = _repo_path(_env_str("DUBAPP_VIDDUB_WEIGHTS", str(VIDDUB_DIR / "weights")))
VIDDUB_SCRIPT = VIDDUB_DIR / "scripts" / "infer_shots.py"


# 앞단(분리·받아쓰기): Mel-Band RoFormer(audio-separator) + WhisperX large-v3-turbo·낱말 정렬. whisperx 가 torch 2.8 을
# 요구해서 conda 환경 front 의 파이썬으로 pipeline/separate.py·transcribe.py 를 띄웁니다.
FRONT_PY = _repo_path_preserve_symlink(_env_str("DUBAPP_FRONT_PY", "/usr/local/bin/front-python"))
SEPARATE_SCRIPT = PIPELINE_DIR / "separate.py"
ASR_SCRIPT = PIPELINE_DIR / "transcribe.py"
# 받아쓰기 직후 칸 정보(01_asr_slot.json: 문장마다 말한 시간·쉼 자리·한국어 음절 수 범위)를 만드는 dubsel 도구. 앞단 환경에서 돕니다
SLOT_SCRIPT = PIPELINE_DIR / "dubsel" / "dubsel_service" / "integration" / "make_slot.py"
# RoFormer 모델 파일을 받아 두는 곳(처음 분리할 때 약 0.9GB 받음)
SEPARATOR_MODEL_DIR = _repo_path(_env_str("DUBAPP_SEPARATOR_MODELS", str(REPO_DIR / "models" / "audio-separator")))


# 화자 분리(main-nemon 판): NVIDIA Nemotron 3 Diarization 을 conda 환경 diar(Python 3.12 + NeMo Speech 고정 커밋)의
# 파이썬으로 띄웁니다(pipeline/diarize.py). 받아쓰기 단계 안에서 받아쓰기 전에 돌고, 결과는 받아쓰기가 줄마다 화자를 붙이는 데 씁니다.
# DUBAPP_DIARIZE=0 이면 예전처럼 한 사람(SPEAKER_00)으로 봅니다. DUBAPP_DIAR_AUDIO 는 화자 분리에 넣을 소리
# (roformer: 분리한 목소리, 기본 / raw: 분리 전 원본).
DIARIZE = _env_str("DUBAPP_DIARIZE", "1").lower() in ("1", "true", "yes", "on")
DIAR_PY = _repo_path_preserve_symlink(_env_str("DUBAPP_DIAR_PY", "/usr/local/bin/diar-python"))
DIAR_SCRIPT = PIPELINE_DIR / "diarize.py"
DIAR_AUDIO = _env_str("DUBAPP_DIAR_AUDIO", "roformer").lower()
if DIAR_AUDIO not in ("roformer", "raw"):
    DIAR_AUDIO = "roformer"
DIAR_MAX_SPEAKERS = _env_int("DUBAPP_DIAR_MAX_SPEAKERS", 2, min_val=1)


def diar_model() -> str:
    """화자 분리 모델: DUBAPP_DIAR_MODEL(HF 이름이나 .nemo 경로) > 받아 둔 고정 판 .nemo(모델 폴더/diar) > HF 이름."""
    from pipeline.config import DIAR_MODEL, DIAR_NEMO_FILE, DIAR_REVISION

    env = _env_str("DUBAPP_DIAR_MODEL", "")
    if env:
        return env
    local = MODELS_DIR / "diar" / DIAR_REVISION[:12] / DIAR_NEMO_FILE
    return str(local) if local.is_file() else DIAR_MODEL  # HF 이름이면 diarize.py 가 고정 판을 받아 씁니다


def diar_missing() -> list[str]:
    """화자 분리에 필요한데 없는 것(DIARIZE 가 켜져 있을 때만 검사)."""
    if not DIARIZE:
        return []
    need = {"화자 분리 환경 파이썬": DIAR_PY, "화자 분리 도구": DIAR_SCRIPT}
    return [f"{name}: {path}" for name, path in need.items() if not Path(path).exists()]


def diar_signature() -> dict:
    """작업 결과가 어떤 화자 설정으로 만들어졌는지. 바뀌면 받아쓰기부터 다시 돌립니다(server/worker.py)."""
    from pipeline.config import DIAR_ASSIGN_VERSION, DIAR_MODEL, DIAR_NEMO_COMMIT, DIAR_REVISION

    if not DIARIZE:
        return {"enabled": False}
    model = _env_str("DUBAPP_DIAR_MODEL", "")
    if model and Path(model).is_file():  # 직접 준 .nemo 는 파일 크기·수정 시각까지 넣어 바뀌면 알아챕니다
        stt = Path(model).stat()
        model = f"{model}|{stt.st_size}|{int(stt.st_mtime)}"
    return {"enabled": True, "model": model or f"{DIAR_MODEL}@{DIAR_REVISION[:12]}", "nemo": DIAR_NEMO_COMMIT[:12],
            "audio": DIAR_AUDIO,
            "max_speakers": DIAR_MAX_SPEAKERS, "assign_version": DIAR_ASSIGN_VERSION}


def diar_restart_from(st: dict) -> str:
    """화자 설정이 바뀐 작업을 다시 시작할 단계. 받아쓰기부터가 기본이지만, 분리 결과(dubsel 용 목소리 포함)가 없으면
    분리부터, 받은 영상도 없으면 받기부터."""
    done = st.get("done") or []

    def _ok(key: str) -> bool:
        return bool(st.get(key)) and Path(str(st[key])).is_file()

    if "separate" in done and all(_ok(k) for k in ("vocals_wav", "bgm_wav", "dubsel_vocals_wav", "raw_44k_wav")):
        return "asr"
    return "separate" if "download" in done and _ok("input_video") else "download"


def diar_stale(st: dict) -> bool:
    """이 작업 상태가 지금 화자 설정으로 만든 받아쓰기 결과가 아니면 True(상태 파일이 없거나 깨진 경우 포함)."""
    if "asr" not in (st.get("done") or []):
        return True
    return (st.get("diarization") or {"enabled": False}) != diar_signature()


def front_missing() -> list[str]:
    """분리·받아쓰기에 필요한데 없는 것(없으면 그 단계에서 멈춤)."""
    need = {"앞단 환경 파이썬": FRONT_PY, "분리 도구": SEPARATE_SCRIPT, "받아쓰기 도구": ASR_SCRIPT,
            "칸 정보 도구": SLOT_SCRIPT}
    return [f"{name}: {path}" for name, path in need.items() if not Path(path).exists()]


# 발화 덩어리 나누기(dubsel): 번역 대본을 원본 쉼 자리에 맞춰 덩어리로 나누고 덩어리마다 시작 시점·목표 길이를 정합니다.
# dubsel 은 Python 3.10·numpy 2 미만이라 conda 환경 dubsel 의 파이썬으로 run_dubsel.py 를 띄웁니다(앞뒤 파일 변환은
# pipeline/dubsel_bridge.py 가 이 서버 환경에서 합니다). Gemini(C2)와 CometKiwi(C4, Hugging Face 약관 동의 필요)를 씁니다.
DUBSEL_PY = _repo_path_preserve_symlink(_env_str(("DUBAPP_DUBSEL_PY", "DUBSEL_PY"), "/usr/local/bin/dubsel-python"))
DUBSEL_SERVICE_DIR = PIPELINE_DIR / "dubsel" / "dubsel_service"
DUBSEL_SCRIPT = DUBSEL_SERVICE_DIR / "integration" / "run_dubsel.py"
# dubsel 한 번에 줄 시간(초). 넘기면 끄고, 실패와 똑같이 원래 번역으로 목소리를 만듭니다(Gemini 응답이 멈춰도 대기열이 막히지 않게)
DUBSEL_TIMEOUT_SEC = _env_int("DUBAPP_DUBSEL_TIMEOUT", 1800, min_val=60)
# 1 이면 dubsel 이 실패할 때 원래 번역으로 넘어가지 않고 작업을 멈춥니다(기본 0: 경고만 남기고 계속)
DUBSEL_REQUIRED = _env_str("DUBAPP_DUBSEL_REQUIRED", "0") in ("1", "true", "yes")


def dubsel_missing() -> list[str]:
    """덩어리 나누기에 필요한데 없는 것(없으면 그 단계에서 멈춤)."""
    need = {"dubsel 환경 파이썬": DUBSEL_PY, "dubsel 실행기": DUBSEL_SCRIPT}
    return [f"{name}: {path}" for name, path in need.items() if not Path(path).exists()]


# 목소리 합성: MOSS-TTS 4B(MOSS-TTS-Local-Transformer-v1.5, 12GB 카드에 들어가는 판). torch·transformers 판이
# 서버 환경(dub)과 달라서 conda 환경 moss 의 파이썬으로 pipeline/tts.py 를 띄웁니다.
# 모델·코덱은 폴더 경로나 HuggingFace 이름(처음 쓸 때 받음).
MOSS_PY = _repo_path_preserve_symlink(_env_str("DUBAPP_MOSS_PY", "/usr/local/bin/moss-python"))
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
    need = {"MOSS-TTS 환경 파이썬": MOSS_PY, "합성 도구": TTS_SCRIPT}
    for name, value in (("MOSS-TTS 모델", MOSS_MODEL), ("MOSS 소리 코덱", MOSS_CODEC)):
        if Path(value).is_absolute():  # 폴더 경로로 준 것만 있는지 봅니다(HF 이름은 처음 쓸 때 받음)
            need[name] = Path(value)
    return [f"{name}: {path}" for name, path in need.items() if not Path(path).exists()]


def viddub_missing() -> list[str]:
    """립싱크에 필요한데 없는 것(없으면 입모양 단계에서 멈춤). 도커는 컨테이너 시작 때 가중치를 받습니다."""
    vace = VIDDUB_WEIGHTS / "Wan2.1-VACE-1.3B"
    need = {
        "VidDub 환경 파이썬": VIDDUB_PY,
        "VidDub 코드(패치 적용)": VIDDUB_SCRIPT,
        "VidDub 가중치": VIDDUB_WEIGHTS / "VidDub" / "dit" / "diffusion_pytorch_model.safetensors",
        "Wan2.1-VACE 가중치": vace / "diffusion_pytorch_model.safetensors",
        "Wan2.1 VAE 가중치": vace / "Wan2.1_VAE.pth",
        "umt5-xxl 가중치": vace / "models_t5_umt5-xxl-enc-bf16.pth",
        "Whisper small 가중치": VIDDUB_WEIGHTS / "whisper-small" / "model.safetensors",
    }
    return [f"{name}: {path}" for name, path in need.items() if not path.exists()]


# 다른 작업이 GPU 를 이만큼 넘게 쓰고 있으면 시작하지 않습니다(MiB).
GPU_BUSY_MIB = _env_int("DUBAPP_GPU_BUSY_MIB", 5000, min_val=0)

# 단계: (키, 화면 이름, 진행률 무게)
STAGES = [
    ("download", "영상 받기", 6),
    ("separate", "목소리·배경음 분리(RoFormer·htdemucs)", 9),
    ("asr", "영어 받아쓰기(WhisperX)", 10),
    ("translate", "한국어 대사 만들기", 10),
    ("dubsel", "발화 덩어리 나누기(dubsel)", 8),
    ("tts", "한국어 목소리 합성(MOSS-TTS)", 32),
    ("mix", "길이 맞추기·소리 섞기", 4),
    ("lipsync", "입모양 맞추기", 30),
    ("finish", "마무리", 2),
]
STAGE_KEYS = [k for k, _, _ in STAGES]


def progress_name(lipsync: bool) -> str:
    """립싱크 켬/끔 결과는 진행 파일과 결과 파일을 따로 둡니다(앞 단계는 같이 씀)."""
    return "progress_ls.json" if lipsync else "progress.json"


def result_name(lipsync: bool) -> str:
    return "result_ls.mp4" if lipsync else "result.mp4"


SUBS_FILE = "subs.vtt"  # 한국어 자막 주소의 파일 이름

# 영상 id: 유튜브(일반·쇼츠) 11자 id. 작업 id = <영상 id>_<시작초>-<끝초|end>.
# 유튜브 id 에도 '_' 가 들어가므로 영상 id 는 앞에서 자르지 않고 뒤의 구간을 떼어 얻습니다.
VID_PAT = r"[A-Za-z0-9_-]{11}"
JOB_ID_RE = re.compile(rf"\A(?P<vid>{VID_PAT})_\d{{1,7}}-(?:\d{{1,7}}|end)\Z")
VIDEO_ID_RE = re.compile(rf"\A{VID_PAT}\Z")


def video_url(vid: str) -> str:
    """영상 id → yt-dlp 에 줄 주소."""
    return f"https://www.youtube.com/watch?v={vid}"


def job_vid(job_id: str) -> str | None:
    m = JOB_ID_RE.match(job_id)
    return m.group("vid") if m else None
