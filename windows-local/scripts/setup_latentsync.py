"""LatentSync 가상환경 파이썬으로 돌리는 설치 마무리: 가중치 받기와 불러오기 점검.

    <LatentSync>\\.venv\\Scripts\\python.exe windows-local\\scripts\\setup_latentsync.py <LatentSync 폴더>

setup.ps1 이 코드·가상환경·패키지를 넣은 뒤 부른다. 이미 있는 파일은 크기만 보고 건너뛴다.
  checkpoints_v15/latentsync_unet.pt   HF ByteDance/LatentSync-1.5 (약 5.1GB)
  checkpoints/whisper/tiny.pt          HF ByteDance/LatentSync-1.5
  checkpoints/sd-vae-ft-mse            HF stabilityai/sd-vae-ft-mse(실행 도구가 이 폴더를 먼저 씀, 없으면 HF 에서)
  checkpoints/auxiliary/models/buffalo_l  InsightFace 얼굴 검출·랜드마크(GitHub 릴리스 v0.7, 다섯 파일 크기 확인)
HF 저장소는 커밋을 고정해 받는다. 점검에서 CUDA 를 못 쓰는 torch 이면 실패(1)로 끝낸다.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

LS_REPO, LS_REV = "ByteDance/LatentSync-1.5", "32a20d29aead0498e3e885e90dbbe8027da1b61b"
VAE_REPO, VAE_REV = "stabilityai/sd-vae-ft-mse", "31f26fdeee1355a5c34592e401dd41e45d25a493"
FILES = [  # (저장소 안 이름, 놓을 폴더, 바이트 수)
    ("latentsync_unet.pt", "checkpoints_v15", 5_072_348_184),
    ("whisper/tiny.pt", "checkpoints", 75_572_083),
]
VAE_FILES = ("config.json", "diffusion_pytorch_model.safetensors")
# FaceAnalysis 는 allowed_modules 를 줘도 폴더의 onnx 를 모두 열어 보므로 다섯 개 모두 온전해야 한다
BUFFALO_SIZES = {"1k3d68.onnx": 143_607_619, "2d106det.onnx": 5_030_888, "det_10g.onnx": 16_923_827,
                 "genderage.onnx": 1_322_532, "w600k_r50.onnx": 174_383_860}
CV2_VERSION = "4.11.0"  # 검증한 가상환경의 cv2(opencv-python-headless 4.11.0.86)


def fetch(ls_dir: Path) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    for name, folder, size in FILES:
        dst = ls_dir / folder / name
        if dst.is_file() and dst.stat().st_size == size:
            print(f"  [ok] {dst}")
            continue
        broken = dst.is_file()  # 크기가 다른 파일이 있으면 메타데이터를 믿지 않고 새로 받는다
        print(f"  받는 중: {LS_REPO}/{name} -> {dst}", flush=True)
        hf_hub_download(LS_REPO, name, revision=LS_REV, local_dir=str(ls_dir / folder), force_download=broken)
        if dst.stat().st_size != size:
            raise SystemExit(f"크기가 맞지 않습니다: {dst} ({dst.stat().st_size} != {size})")
    vae_dir = ls_dir / "checkpoints" / "sd-vae-ft-mse"
    if all((vae_dir / f).is_file() for f in VAE_FILES):
        print(f"  [ok] {vae_dir}")
    else:
        print(f"  받는 중: {VAE_REPO} -> {vae_dir}", flush=True)
        snapshot_download(VAE_REPO, revision=VAE_REV, allow_patterns=list(VAE_FILES), local_dir=str(vae_dir))
    print("  InsightFace buffalo_l 확인", flush=True)
    from insightface.utils import storage

    root = str(ls_dir / "checkpoints" / "auxiliary")
    model_dir = Path(root) / "models" / "buffalo_l"

    def bad() -> list[str]:
        return [f for f, n in BUFFALO_SIZES.items() if not (model_dir / f).is_file() or (model_dir / f).stat().st_size != n]

    # insightface 는 폴더만 있으면 건너뛰므로, 압축 풀기가 끊겨 파일이 빠지거나 잘렸으면 강제로 다시 받는다
    storage.download("models", "buffalo_l", force=model_dir.exists() and bool(bad()), root=root)
    if bad():
        raise SystemExit(f"buffalo_l 파일이 없거나 크기가 다릅니다: {bad()} ({model_dir})")


def check(ls_dir: Path) -> int:
    os.chdir(ls_dir)
    sys.path.insert(0, str(ls_dir))
    import cv2
    import onnxruntime
    import torch

    import decord  # noqa: F401
    import DeepCache  # noqa: F401
    import diffusers  # noqa: F401
    import insightface  # noqa: F401
    from latentsync.models.unet import UNet3DConditionModel  # noqa: F401
    from latentsync.utils.image_processor import ImageProcessor  # noqa: F401
    from latentsync.whisper.audio2feature import Audio2Feature  # noqa: F401

    if cv2.__version__ != CV2_VERSION:
        print(f"  [!] cv2 {cv2.__version__} (검증한 판은 {CV2_VERSION})")
    if torch.version.cuda is None:
        print(f"  [실패] CUDA 판이 아닌 torch 가 깔려 있습니다({torch.__version__}). setup 을 다시 실행하세요.")
        return 1
    cuda = torch.cuda.is_available()
    name = torch.cuda.get_device_name(0) if cuda else "없음"
    print(f"  [ok] torch {torch.__version__}, CUDA {torch.version.cuda}, GPU {name}, cv2 {cv2.__version__}")
    if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
        print("  [!] onnxruntime 에 CUDA 가 없어 얼굴 검출이 CPU 로 돕니다(느림).")
    if not cuda:
        print("  [!] torch 가 GPU 를 쓰지 못합니다. 입모양 단계는 NVIDIA GPU 가 있어야 합니다.")
    return 0


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    ls_dir = Path(sys.argv[1]).resolve()
    fetch(ls_dir)
    return check(ls_dir)


if __name__ == "__main__":
    sys.exit(main())
