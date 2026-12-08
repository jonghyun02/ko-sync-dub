"""dubapp 공통 경로와 설정. 환경변수로 바꿀 수 있다."""

from __future__ import annotations

import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
REPO_DIR = APP_DIR.parent
DUBPIPE_DIR = REPO_DIR / "dubpipe"
JOBS_DIR = Path(os.environ.get("DUBAPP_JOBS_DIR", APP_DIR / "jobs"))
WORKER_SCRIPT = Path(os.environ.get("DUBAPP_WORKER", APP_DIR / "worker.py"))  # 화면 시험 때만 바꿈

HOST = "127.0.0.1"
PORT = int(os.environ.get("DUBAPP_PORT", "8765"))

# 번역은 claude CLI(구독 로그인)로. ANTHROPIC_API_KEY 가 있어도 같은 길로 간다.
CLAUDE_MODEL = os.environ.get("DUBAPP_CLAUDE_MODEL", "sonnet")
CLAUDE_CHUNK = 25          # claude 한 번에 넘기는 문장 수
CLAUDE_PARALLEL = 3        # 동시에 띄우는 claude 수
CLAUDE_TIMEOUT_S = 600

# 영상 받기(yt-dlp). 립싱크 화질 때문에 1080p 까지, h264 우선.
# 세로 영상(쇼츠 1080x1920, 릴스 720x1280)도 있어서 높이가 아니라 짧은 변(res)으로 1080 까지 고른다.
YTDLP = os.environ.get("DUBAPP_YTDLP", "yt-dlp")
YTDLP_FORMAT = "bv*[vcodec^=avc1]+ba[ext=m4a]/bv*+ba/b"
YTDLP_SORT = "res:1080"
# 인스타그램이 로그인을 요구할 때만: 브라우저에서 내보낸 cookies.txt 경로(비우면 로그인 없이 받음)
IG_COOKIES = os.environ.get("DUBAPP_IG_COOKIES", "")

# 립싱크: LatentSync 1.5 (팀 비교 보고서에서 채택, VRAM 약 3.6GB)
LATENTSYNC_PY = Path(os.environ.get(
    "DUBAPP_LATENTSYNC_PY", r"D:\latensync\LatentSync\.venv\Scripts\python.exe"))
LATENTSYNC_RUNNER = Path(os.environ.get(
    "DUBAPP_LATENTSYNC_RUNNER", r"D:\latensync\tools\run_long.py"))
# 얼굴 전처리만 따로(대본 확인 동안 미리) 하는 도구와, 그 캐시를 받아 쓰는 립싱크 실행기
LATENTSYNC_PREP = Path(os.environ.get("DUBAPP_LATENTSYNC_PREP", r"D:\latensync\tools\prep_faces.py"))
LATENTSYNC_RUNNER_CACHED = Path(os.environ.get(
    "DUBAPP_LATENTSYNC_RUNNER_CACHED", r"D:\latensync\tools\run_long_facecache.py"))
LATENTSYNC_CONFIG = "configs/unet/stage2.yaml"
LATENTSYNC_CKPT = "checkpoints_v15/latentsync_unet.pt"

# 다른 작업이 GPU 를 이만큼 넘게 쓰고 있으면 시작하지 않는다(MiB).
GPU_BUSY_MIB = int(os.environ.get("DUBAPP_GPU_BUSY_MIB", "5000"))

# 단계: (키, 화면 이름, 진행률 무게)
STAGES = [
    ("download", "영상 받기", 6),
    ("separate", "목소리·배경음 분리", 8),
    ("asr", "영어 받아쓰기", 10),
    ("translate", "한국어 대사 만들기", 10),
    ("tts", "한국어 목소리 합성", 26),
    ("tts_qa", "목소리 점검", 6),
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
