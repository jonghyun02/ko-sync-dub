"""Windows 환경 설정, 시스템/오디오 유틸리티 및 공통 헬퍼 함수."""

from __future__ import annotations

import gc
import glob
import importlib.util
import json
import os
import shutil
import site
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import BASE_DIR, DEFAULT_REQUIREMENTS_FILE, WORKSPACE_SUBDIRS

if TYPE_CHECKING:
    import numpy as np

# os.add_dll_directory() 반환 핸들을 프로세스 종료 시까지 유지
_DLL_DIR_HANDLES: list[Any] = []


def configure_windows_console() -> None:
    """한국어 Windows(CP949) 콘솔에서도 UTF-8 문자 및 이모지 출력 시 오류가 나지 않도록 설정"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def load_dotenv_files(env_paths: list[Path]) -> None:
    """외부 의존성 없이 .env 파일에서 환경변수를 로드 (이미 설정된 환경변수는 덮어쓰지 않음)"""
    for env_path in env_paths:
        if not env_path.is_file():
            continue
        try:
            content = env_path.read_text(encoding="utf-8-sig")
        except OSError:
            continue
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            if key:
                os.environ.setdefault(key, val)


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


def check_runtime_dependencies(req_path: Path = DEFAULT_REQUIREMENTS_FILE) -> None:
    """실행 전 필수 외부 도구(FFmpeg) 및 Python 패키지 설치 여부를 일괄 점검"""
    if shutil.which("ffmpeg") is None:
        raise EnvironmentError(
            "시스템 PATH에서 'ffmpeg'를 찾을 수 없습니다.\n"
            "Windows에서 다음 명령으로 설치한 뒤 터미널을 재시작해 주세요:\n"
            "  winget install Gyan.FFmpeg"
        )

    required_modules = [
        ("numpy", "numpy"),
        ("torch", "torch"),
        ("torchaudio", "torchaudio"),
        ("demucs", "demucs"),
        ("faster_whisper", "faster-whisper"),
        ("anthropic", "anthropic>=1.0.0,<2.0.0"),
        ("voxcpm", "voxcpm"),
        ("safetensors", "safetensors"),
        ("pyloudnorm", "pyloudnorm"),
        ("soundfile", "soundfile"),
        ("librosa", "librosa"),
    ]
    missing_pkgs = [
        pip_name
        for mod_name, pip_name in required_modules
        if importlib.util.find_spec(mod_name) is None
    ]
    if missing_pkgs:
        raise ModuleNotFoundError(
            "필수 Python 패키지가 설치되어 있지 않습니다:\n"
            f"  누락 항목: {', '.join(missing_pkgs)}\n\n"
            "아래 명령으로 설치해 주세요 (CUDA GPU 사용 시 PyTorch CUDA 휠 우선 설치 권장):\n"
            f'  pip install -r "{req_path}"'
        )


def resolve_anthropic_api_key(cli_api_key: str | None) -> str:
    """CLI 인자 또는 환경변수(.env 포함)에서 Anthropic API 키 획득"""
    api_key = cli_api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "Anthropic API 키를 찾을 수 없습니다.\n"
            "다음 중 한 가지 방법으로 ANTHROPIC_API_KEY를 설정해 주세요:\n"
            '  1) PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-..."\n'
            "  2) CMD       : set ANTHROPIC_API_KEY=sk-ant-...\n"
            f"  3) .env 파일 : {BASE_DIR / '.env'} 에 ANTHROPIC_API_KEY=sk-ant-... 작성\n"
            '  4) CLI 인자  : --anthropic-api-key "sk-ant-..."'
        )
    return api_key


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


def select_input_video(cli_input: str | None) -> Path:
    """CLI 인자 -> Windows 파일 선택 대화상자 -> 콘솔 입력 순으로 입력 영상 경로 획득"""
    raw_path = cli_input

    if not raw_path:
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            try:
                root.attributes("-topmost", True)
            except Exception:
                pass
            selected = filedialog.askopenfilename(
                title="더빙할 원본 영어 영상 파일을 선택하세요",
                filetypes=[
                    ("동영상 파일", "*.mp4 *.mkv *.mov *.avi *.webm *.m4v"),
                    ("모든 파일", "*.*"),
                ],
            )
            root.destroy()
            raw_path = selected
        except Exception:
            raw_path = None

    if not raw_path:
        raw_path = input("입력 영상 파일 경로를 입력하세요: ").strip()

    cleaned = raw_path.strip().strip('"').strip("'")
    if not cleaned:
        raise ValueError("입력 영상 파일이 선택되지 않았습니다.")

    video_path = Path(cleaned).expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"입력 영상 파일을 찾을 수 없습니다: {video_path}")
    return video_path


def load_glossary(glossary_path: str | None) -> dict[str, str]:
    """선택적 JSON 용어집 파일 로드"""
    if not glossary_path:
        return {}
    path = Path(glossary_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"용어집 JSON 파일을 찾을 수 없습니다: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"용어집 JSON은 {{'영어': '한국어'}} 객체 형식이어야 합니다: {path}")
    return {str(k): str(v) for k, v in data.items()}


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


def archive_workspace(work_dir: Path) -> Path:
    """선택 옵션(--zip-output): 작업 폴더 전체를 ZIP 파일로 압축"""
    if not work_dir.is_dir():
        raise FileNotFoundError(f"대상 폴더가 존재하지 않습니다: {work_dir}")
    zip_path = Path(
        shutil.make_archive(
            base_name=str(work_dir),
            format="zip",
            root_dir=str(work_dir.parent),
            base_dir=work_dir.name,
        )
    )
    size_mb = zip_path.stat().st_size / (1024 ** 2)
    print(f"압축 완료: {zip_path} ({size_mb:.2f} MB) | 원본 폴더 유지: {work_dir.exists()}")
    return zip_path
