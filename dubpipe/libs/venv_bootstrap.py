"""가상환경(.venv) 자동 생성, 패키지 설치 및 재실행 부트스트랩 모듈."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import (
    BOOTSTRAPPED_ENV_VAR,
    CUDA_RUNTIME_PIP_PACKAGES,
    ENTRY_SCRIPT,
    TORCH_PACKAGE_NAMES,
)


def has_nvidia_gpu() -> bool:
    """nvidia-smi를 통해 시스템에 NVIDIA GPU가 있는지 확인"""
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except Exception:
        return False


def get_venv_python(venv_dir: Path) -> Path:
    """플랫폼에 맞는 가상환경 Python 실행 파일 경로 반환"""
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def is_running_in_venv(venv_dir: Path) -> bool:
    """현재 프로세스가 대상 가상환경(venv_dir) 내부에서 실행 중인지 판별"""
    cur_prefix = os.path.normcase(os.path.realpath(sys.prefix))
    target_prefix = os.path.normcase(os.path.realpath(str(venv_dir)))
    return cur_prefix == target_prefix


def ensure_venv_exists(venv_dir: Path) -> tuple[Path, bool]:
    """가상환경이 없으면 생성하고 (python 실행 파일 경로, 신규 생성 여부) 반환"""
    venv_python = get_venv_python(venv_dir)
    if venv_python.is_file():
        return venv_python, False

    print(f"[Setup] 가상환경을 생성하는 중입니다: {venv_dir}")
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)

    if not venv_python.is_file():
        raise RuntimeError(f"가상환경 생성 후 Python 실행 파일을 찾지 못했습니다: {venv_python}")

    pip_check = subprocess.run(
        [str(venv_python), "-m", "pip", "--version"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if pip_check.returncode != 0:
        print("[Setup] 가상환경 내 pip 초기화 중 (ensurepip)...")
        subprocess.run([str(venv_python), "-m", "ensurepip", "--upgrade"], check=True)

    print(f"[Setup] 가상환경 생성 완료: {venv_python}")
    return venv_python, True


def parse_requirements_file(req_path: Path) -> list[tuple[str, str]]:
    """requirements.txt에서 (패키지명, 원본 스펙 라인) 목록을 파싱"""
    if not req_path.is_file():
        raise FileNotFoundError(
            f"패키지 목록 파일(requirements.txt)을 찾을 수 없습니다: {req_path}"
        )

    entries: list[tuple[str, str]] = []
    for raw_line in req_path.read_text(encoding="utf-8-sig").splitlines():
        line = re.sub(r"(^|\s)#.*$", "", raw_line).strip()
        if not line or line.startswith("-"):
            continue
        match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)", line)
        if match:
            entries.append((match.group(1), line))
    return entries


def probe_venv_packages(
    venv_python: Path,
    req_path: Path,
    want_cuda: bool,
) -> dict[str, Any]:
    """requirements.txt 기준으로 가상환경 내부 누락 패키지 및 CUDA 지원 여부를 빠르게 점검"""
    req_entries = parse_requirements_file(req_path)
    torch_entries = [
        (name, spec)
        for name, spec in req_entries
        if name.lower().replace("_", "-") in TORCH_PACKAGE_NAMES
    ]
    other_entries = [
        (name, spec)
        for name, spec in req_entries
        if name.lower().replace("_", "-") not in TORCH_PACKAGE_NAMES
    ]

    probe_code = (
        "import importlib.metadata, json, sys\n"
        "cfg = json.loads(sys.argv[1])\n"
        "def has_dist(name):\n"
        "    try:\n"
        "        importlib.metadata.distribution(name)\n"
        "        return True\n"
        "    except importlib.metadata.PackageNotFoundError:\n"
        "        return False\n"
        "missing_torch = [spec for name, spec in cfg['torch_entries'] if not has_dist(name)]\n"
        "missing_other = [spec for name, spec in cfg['other_entries'] if not has_dist(name)]\n"
        "torch_needs_cuda = False\n"
        "if cfg['want_cuda'] and not missing_torch and has_dist('torch'):\n"
        "    try:\n"
        "        import torch\n"
        "        torch_needs_cuda = not bool(getattr(torch.version, 'cuda', None))\n"
        "    except Exception:\n"
        "        torch_needs_cuda = True\n"
        "missing_cuda_runtime = [\n"
        "    dist for dist in cfg['cuda_pkgs'] if not has_dist(dist)\n"
        "] if cfg['want_cuda'] else []\n"
        "print(json.dumps({\n"
        "    'missing_torch': missing_torch,\n"
        "    'torch_needs_cuda': torch_needs_cuda,\n"
        "    'missing_other': missing_other,\n"
        "    'missing_cuda_runtime': missing_cuda_runtime,\n"
        "}))\n"
    )
    payload = json.dumps({
        "torch_entries": torch_entries,
        "other_entries": other_entries,
        "cuda_pkgs": CUDA_RUNTIME_PIP_PACKAGES,
        "want_cuda": want_cuda,
    })
    proc = subprocess.run(
        [str(venv_python), "-c", probe_code, payload],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"가상환경 패키지 상태 점검 실패 (exit={proc.returncode}):\n{proc.stderr.strip()}"
        )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return json.loads(lines[-1])


def install_venv_packages(
    venv_python: Path,
    req_path: Path,
    want_cuda: bool,
    torch_index_url: str,
    reinstall: bool = False,
    upgrade_pip: bool = False,
) -> None:
    """requirements.txt를 기반으로 가상환경 내부에 필요한 패키지를 다운로드 및 설치"""
    req_entries = parse_requirements_file(req_path)
    torch_specs = [
        spec
        for name, spec in req_entries
        if name.lower().replace("_", "-") in TORCH_PACKAGE_NAMES
    ] or ["torch", "torchaudio"]

    if reinstall:
        missing_torch = list(torch_specs)
        torch_needs_cuda = want_cuda
        missing_cuda_runtime = list(CUDA_RUNTIME_PIP_PACKAGES) if want_cuda else []
        missing_other = [
            spec
            for name, spec in req_entries
            if name.lower().replace("_", "-") not in TORCH_PACKAGE_NAMES
        ]
    else:
        status = probe_venv_packages(venv_python, req_path=req_path, want_cuda=want_cuda)
        missing_torch = status["missing_torch"]
        torch_needs_cuda = status["torch_needs_cuda"]
        missing_cuda_runtime = status["missing_cuda_runtime"]
        missing_other = status["missing_other"]

    needs_install = bool(missing_torch or torch_needs_cuda or missing_cuda_runtime or missing_other)
    if not needs_install:
        print(f"[Setup] 가상환경 패키지 확인 완료 ({req_path.name} 모두 설치됨): {venv_python}")
        return

    print("=" * 80)
    print(f"[Setup] 가상환경 패키지 설치 시작 ({'NVIDIA CUDA GPU 모드' if want_cuda else 'CPU 모드'})")
    print(f"[Setup] 대상 Python   : {venv_python}")
    print(f"[Setup] 패키지 목록   : {req_path}")
    print("=" * 80)

    if upgrade_pip or reinstall:
        print("[Setup] pip 최신화 중...")
        subprocess.run([str(venv_python), "-m", "pip", "install", "--upgrade", "pip"], check=True)

    # 1) NVIDIA GPU 모드에서는 PyTorch CUDA 휠을 전용 인덱스에서 먼저 설치
    if want_cuda and (missing_torch or torch_needs_cuda):
        torch_cmd = [str(venv_python), "-m", "pip", "install"]
        if torch_needs_cuda or reinstall:
            torch_cmd.append("--force-reinstall")
        torch_cmd.extend(torch_specs)
        torch_cmd.extend(["--index-url", torch_index_url])
        print(f"[Setup] PyTorch CUDA 패키지 설치 중 ({torch_index_url})...")
        subprocess.run(torch_cmd, check=True)

    # 2) Faster-Whisper GPU 실행용 CUDA 12 런타임 라이브러리 설치
    if want_cuda and missing_cuda_runtime:
        cuda_cmd = [str(venv_python), "-m", "pip", "install"]
        if reinstall:
            cuda_cmd.append("--force-reinstall")
        cuda_cmd.extend(missing_cuda_runtime)
        print(f"[Setup] CUDA 12 런타임 패키지 설치 중: {', '.join(missing_cuda_runtime)}")
        subprocess.run(cuda_cmd, check=True)

    # 3) requirements.txt 전체 설치 (CUDA 모드에서는 extra-index-url 유지해 CUDA PyTorch 보호)
    if missing_other or (not want_cuda and missing_torch) or reinstall:
        print(f"[Setup] {req_path.name} 패키지 설치 중...")
        req_cmd = [str(venv_python), "-m", "pip", "install"]
        if want_cuda:
            req_cmd.extend(["--extra-index-url", torch_index_url])
        elif reinstall:
            req_cmd.append("--upgrade")
        req_cmd.extend(["-r", str(req_path)])
        subprocess.run(req_cmd, check=True)

    print("[Setup] 모든 가상환경 패키지 설치가 완료되었습니다!")


def bootstrap_venv_and_reexec(
    venv_dir: Path,
    req_path: Path,
    device_pref: str,
    torch_index_url: str,
    reinstall_deps: bool,
    setup_only: bool,
    forward_argv: list[str],
    entry_script: Path | None = None,
) -> int | None:
    """
    필요 시 가상환경을 생성하고 requirements.txt 패키지를 설치한 뒤, 가상환경 Python으로 재실행.
    - 외부 Python에서 재실행을 완료한 경우 자식 프로세스의 exit code(int) 반환.
    - 이미 대상 가상환경 내부에서 실행 중이면 None을 반환하여 본 파이프라인을 계속 진행.
    """
    want_cuda = (device_pref == "cuda") or (device_pref == "auto" and has_nvidia_gpu())

    if is_running_in_venv(venv_dir):
        venv_python = Path(sys.executable)
        if os.environ.get(BOOTSTRAPPED_ENV_VAR) != "1" or reinstall_deps or setup_only:
            install_venv_packages(
                venv_python=venv_python,
                req_path=req_path,
                want_cuda=want_cuda,
                torch_index_url=torch_index_url,
                reinstall=reinstall_deps,
                upgrade_pip=False,
            )
        if setup_only:
            print(f"[Setup] --setup-only 완료. 가상환경 경로: {venv_dir}")
            return 0
        return None

    if os.environ.get(BOOTSTRAPPED_ENV_VAR) == "1":
        raise RuntimeError(
            f"가상환경({venv_dir})으로 전환을 시도했으나 여전히 외부 Python({sys.executable})에서 실행 중입니다."
        )

    venv_python, created_new = ensure_venv_exists(venv_dir)
    install_venv_packages(
        venv_python=venv_python,
        req_path=req_path,
        want_cuda=want_cuda,
        torch_index_url=torch_index_url,
        reinstall=reinstall_deps,
        upgrade_pip=created_new,
    )

    if setup_only:
        print(f"[Setup] --setup-only 완료. 가상환경 경로: {venv_dir}")
        return 0

    target_script = (entry_script or ENTRY_SCRIPT).resolve()
    child_env = os.environ.copy()
    child_env[BOOTSTRAPPED_ENV_VAR] = "1"
    # 재실행 시 --reinstall-deps가 중복 수행되지 않도록 제거
    cleaned_argv = [arg for arg in forward_argv if arg != "--reinstall-deps"]
    cmd = [str(venv_python), str(target_script), *cleaned_argv]
    print(f"[Setup] 가상환경 Python으로 파이프라인 실행을 전환합니다: {venv_python}")
    try:
        proc = subprocess.run(cmd, env=child_env)
        return proc.returncode
    except KeyboardInterrupt:
        return 130
