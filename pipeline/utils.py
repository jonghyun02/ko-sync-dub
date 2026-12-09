"""Windows 환경 설정, 시스템/오디오 유틸리티 및 공통 헬퍼 함수."""

from __future__ import annotations

import gc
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
    pipeline/tts.py 가 캐시를 비울지 정하고 결과 기록 줄에 남기며, 서버 미리듣기가 옛 소리를 가릴 때 같은 값을 다시 계산한다."""
    import hashlib
    import json

    ids = []
    for p in (Path(vocals), Path(ref)):
        st = p.stat()
        ids.append([str(p.resolve()), st.st_size, st.st_mtime_ns])
    return hashlib.sha1(json.dumps([*ids, model, codec], ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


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


def log_vram(stage_tag: str) -> None:
    """메모리 정리 및 현재 GPU VRAM 사용량 로깅"""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        alloc = torch.cuda.memory_allocated() / (1024 ** 2)
        res = torch.cuda.memory_reserved() / (1024 ** 2)
        print(f"[VRAMGuard | {stage_tag}] Allocated: {alloc:.1f} MB | Reserved: {res:.1f} MB")
    else:
        print(f"[VRAMGuard | {stage_tag}] CPU Mode")


def run_ffmpeg(args: list[str], error_context: str) -> None:
    """FFmpeg 명령을 안전하게 실행하고 실패 시 stderr를 포함해 예외 발생"""
    cmd = ["ffmpeg", "-y", *args]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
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
    """오디오 클립의 대략적인 SNR(dB) 추정 (클리핑 구간 페널티 포함)"""
    import numpy as np

    if len(audio) == 0 or float(np.mean(np.abs(audio) >= 0.99)) > 0.005:
        return -50.0
    frame_len, hop_len = int(0.025 * sr), int(0.010 * sr)
    if len(audio) < frame_len:
        return 0.0
    n_frames = 1 + (len(audio) - frame_len) // hop_len
    energies = np.array([
        np.mean(audio[i * hop_len : i * hop_len + frame_len] ** 2) + 1e-10
        for i in range(n_frames)
    ])
    return round(float(10.0 * np.log10(np.percentile(energies, 75) / np.percentile(energies, 15))), 2)

