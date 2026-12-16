"""VidDub 가상환경 파이썬으로 돌리는 설치 마무리: 가중치 받기와 불러오기 점검.

    <VidDub>\\.venv\\Scripts\\python.exe windows-local\\scripts\\setup_viddub.py <VidDub 폴더> [<weights 폴더>]

setup.ps1 이 코드·패치·가상환경·패키지를 넣은 뒤 부른다. 이미 있는 파일은 크기를 확인하고 건너뛴다.
  weights/VidDub              HF AIPeanutman/VidDub (약 5.5GB)
  weights/Wan2.1-VACE-1.3B    HF Wan-AI/Wan2.1-VACE-1.3B (약 19GB)
  weights/whisper-small       HF openai/whisper-small (약 1GB)
점검에서 CUDA 를 못 쓰는 torch 이면 실패(1)로 끝낸다.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

CV2_VERSION = "4.11.0"

REPOS = (
    (
        "AIPeanutman/VidDub",
        "VidDub",
        [
            ("config.json", 100),
            ("dit/diffusion_pytorch_model.safetensors", 2_000_000_000),
            ("vace/diffusion_pytorch_model.safetensors", 1_000_000_000),
            ("audio_adapter/model.safetensors", 900_000_000),
        ],
        ["*.json", "*.md", "*.safetensors", "dit/*", "vace/*", "audio_adapter/*"],
        "DUBAPP_VIDDUB_REVISION",
    ),
    (
        "Wan-AI/Wan2.1-VACE-1.3B",
        "Wan2.1-VACE-1.3B",
        [
            ("config.json", 50),
            ("diffusion_pytorch_model.safetensors", 6_000_000_000),
            ("Wan2.1_VAE.pth", 400_000_000),
            ("models_t5_umt5-xxl-enc-bf16.pth", 10_000_000_000),
            ("google/umt5-xxl", -1),
        ],
        [
            "config.json",
            "diffusion_pytorch_model.safetensors",
            "Wan2.1_VAE.pth",
            "models_t5_umt5-xxl-enc-bf16.pth",
            "google/umt5-xxl/*",
        ],
        "DUBAPP_WAN_VACE_REVISION",
    ),
    (
        "openai/whisper-small",
        "whisper-small",
        [
            ("config.json", 50),
            ("model.safetensors", 800_000_000),
        ],
        ["*.json", "*.txt", "model.safetensors"],
        "DUBAPP_WHISPER_SMALL_REVISION",
    ),
)


def _ready(local_dir: Path, required: list[tuple[str, int]]) -> bool:
    for rel, min_bytes in required:
        p = local_dir / rel
        if min_bytes < 0:
            if not p.is_dir():
                return False
        elif not (p.is_file() and p.stat().st_size >= min_bytes):
            return False
    return True


def fetch(weights_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    weights_dir.mkdir(parents=True, exist_ok=True)
    for repo_id, sub, required, patterns, rev_env in REPOS:
        dst = weights_dir / sub
        rev = (os.environ.get(rev_env) or "").strip() or None
        marker = dst / ".revision"
        saved_rev = marker.read_text(encoding="utf-8").strip() if marker.is_file() else ""
        if saved_rev == (rev or "") and _ready(dst, required):
            print(f"  [ok] {dst}")
            continue
        print(f"  받는 중: {repo_id} -> {dst}", flush=True)
        dst.mkdir(parents=True, exist_ok=True)
        kw = {"repo_id": repo_id, "local_dir": str(dst), "allow_patterns": patterns}
        if rev:
            kw["revision"] = rev
        snapshot_download(**kw)
        if not _ready(dst, required):
            missing = [rel for rel, _ in required if not (dst / rel).exists()]
            raise SystemExit(f"필수 파일이 없거나 크기가 비정상입니다: {dst} ({missing})")
        marker.write_text(rev or "", encoding="utf-8")


def check(viddub_dir: Path) -> int:
    os.chdir(viddub_dir)
    sys.path.insert(0, str(viddub_dir))
    import cv2
    import mediapipe  # noqa: F401
    import torch
    import transformers

    # torch·mediapipe 뒤에 decord 를 불러 VC++ 런타임 충돌을 피한다
    import decord  # noqa: F401
    from scripts import infer, infer_shots  # noqa: F401
    from viddub.full_context.shot_composite import paste_mouth, shot_boundaries  # noqa: F401

    if cv2.__version__ != CV2_VERSION:
        print(f"  [!] cv2 {cv2.__version__} (권장 판은 {CV2_VERSION})")
    if torch.version.cuda is None:
        print(f"  [실패] CUDA 판이 아닌 torch 가 깔려 있습니다({torch.__version__}). setup 을 다시 실행하세요.")
        return 1
    cuda = torch.cuda.is_available()
    name = torch.cuda.get_device_name(0) if cuda else "없음"
    print(f"  [ok] torch {torch.__version__}, CUDA {torch.version.cuda}, transformers {transformers.__version__}, GPU {name}, cv2 {cv2.__version__}")
    if not cuda:
        print("  [!] torch 가 GPU 를 쓰지 못합니다. 입모양 단계는 NVIDIA GPU 가 있어야 합니다.")
    return 0


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        return 2
    viddub_dir = Path(sys.argv[1]).resolve()
    weights_dir = Path(sys.argv[2]).resolve() if len(sys.argv) == 3 else (viddub_dir / "weights")
    fetch(weights_dir)
    return check(viddub_dir)


if __name__ == "__main__":
    sys.exit(main())
