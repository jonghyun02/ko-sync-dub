"""Windows 환경 설정, 시스템/오디오 유틸리티 및 공통 헬퍼 함수."""

from __future__ import annotations

import glob
import os
import site
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import WORKSPACE_SUBDIRS

if TYPE_CHECKING:
    import numpy as np

# os.add_dll_directory() 반환 핸들을 프로세스 종료 시까지 유지
_DLL_DIR_HANDLES: list[Any] = []


def moss_source_key(vocals: Path, ref: Path, model: str, codec: str) -> str:
    """MOSS 합성의 원본 지문(원본 목소리·참고 음성 파일의 경로·크기·수정 시각, 모델, 코덱).
    pipeline/tts.py 가 캐시를 비울지 정하고 결과 기록 줄에 남긴다."""
    import hashlib
    import json

    ids = []
    for p in (Path(vocals), Path(ref)):
        st = p.stat()
        ids.append([str(p.resolve()), st.st_size, st.st_mtime_ns])
    payload: list[Any] = [*ids, model, codec]
    moss_rev = (os.environ.get("DUBAPP_MOSS_REVISION") or "").strip()
    codec_rev = (os.environ.get("DUBAPP_MOSS_CODEC_REVISION") or "").strip()
    if moss_rev or codec_rev:
        payload.extend([moss_rev, codec_rev])
    return hashlib.sha1(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def configure_windows_console() -> None:
    """한국어 Windows(CP949) 콘솔에서도 UTF-8 문자 및 이모지 출력 시 오류가 나지 않도록 설정"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def register_windows_cuda_dll_dirs() -> list[str]:
    """Windows에서 pip로 설치된 NVIDIA/PyTorch CUDA DLL 디렉토리를 현재 프로세스에 등록"""
    if os.name != "nt":
        return []

    search_roots: list[str] = []
    try:
        search_roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            search_roots.append(user_site)
    except Exception:
        pass

    candidate_dirs: list[str] = []
    for root in dict.fromkeys(search_roots):
        for pattern in ("torch/lib", "nvidia/*/bin"):
            for matched in glob.glob(os.path.join(root, pattern)):
                norm_dir = os.path.normpath(matched)
                if os.path.isdir(norm_dir) and norm_dir not in candidate_dirs:
                    candidate_dirs.append(norm_dir)

    added_dirs: list[str] = []
    new_path_dirs: list[str] = []
    current_path_entries = {
        os.path.normcase(os.path.normpath(p))
        for p in os.environ.get("PATH", "").split(os.pathsep)
        if p
    }
    for d in candidate_dirs:
        if hasattr(os, "add_dll_directory"):
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(d))
            except OSError:
                continue
        if os.path.normcase(d) not in current_path_entries:
            new_path_dirs.append(d)
            current_path_entries.add(os.path.normcase(d))
        added_dirs.append(d)

    if new_path_dirs:
        existing_path = os.environ.get("PATH", "")
        os.environ["PATH"] = (
            os.pathsep.join(new_path_dirs) + (os.pathsep + existing_path if existing_path else "")
        )

    return added_dirs


def resolve_device(device_pref: str) -> str:
    """요청된 연산 장치(auto/cuda/cpu) 결정"""
    import torch

    if device_pref == "cpu":
        return "cpu"
    if device_pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "--device cuda가 지정되었지만 CUDA GPU를 사용할 수 없습니다. "
                "CUDA 지원 PyTorch가 설치되어 있는지 확인하거나 --device cpu로 실행하세요."
            )
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


_SECRET_ENV_KEYS = (
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "LANGSMITH_API_KEY",
)
_HF_ENV_KEYS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def clean_subprocess_env(*, strip_hf: bool = True) -> dict[str, str]:
    """외부 미디어 파서(ffmpeg/ffprobe 등) 하위 프로세스에 불필요한 API 키·토큰이 상속되지 않게 제거한다."""
    env = dict(os.environ)
    for key in _SECRET_ENV_KEYS:
        env.pop(key, None)
    if strip_hf:
        for key in _HF_ENV_KEYS:
            env.pop(key, None)
    return env


def run_ffmpeg(args: list[str], error_context: str, *, timeout: float | None = 1800.0) -> None:
    """FFmpeg 명령을 안전하게 실행하고 실패 시 stderr를 포함해 예외 발생"""
    cmd = ["ffmpeg", "-nostdin", "-y", *args]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=clean_subprocess_env(strip_hf=True),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg 실행 실패 ({error_context}, exit={proc.returncode}):\n"
            f"명령어: {' '.join(cmd)}\n"
            f"오류 로그:\n{proc.stderr.strip()}"
        )


def prepare_directories(models_dir: Path, work_dir: Path) -> None:
    """모델 디렉토리 및 작업 하위 디렉토리 생성"""
    models_dir.mkdir(parents=True, exist_ok=True)
    for sub in WORKSPACE_SUBDIRS:
        (work_dir / sub).mkdir(parents=True, exist_ok=True)


def estimate_snr_db(audio: np.ndarray, sr: int = 44100) -> float:
    """오디오 클립의 대략적인 SNR(dB) 추정 (클리핑·무음·비정상 입력 페널티 포함)"""
    import math
    import numpy as np

    arr = np.asarray(audio, dtype=np.float64).reshape(-1)
    if sr <= 0 or arr.size == 0 or not np.isfinite(arr).all():
        return -50.0
    abs_audio = np.abs(arr)
    if float(np.max(abs_audio)) < 1e-4 or float(np.mean(abs_audio >= 0.99)) > 0.005:
        return -50.0
    frame_len = max(1, int(0.025 * sr))
    hop_len = max(1, int(0.010 * sr))
    if arr.size < frame_len:
        return -50.0
    sq = arr * arr
    csum = np.empty(arr.size + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])
    starts = np.arange(0, arr.size - frame_len + 1, hop_len)
    energies = (csum[starts + frame_len] - csum[starts]) / frame_len + 1e-10
    val = float(10.0 * np.log10(np.percentile(energies, 75) / np.percentile(energies, 15)))
    return round(val, 2) if math.isfinite(val) else -50.0

