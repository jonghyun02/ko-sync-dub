"""컨테이너 첫 실행 때 모델 가중치 받기. 이미 있으면 건너뛰고, 받은 것은 볼륨에 남는다.

    python docker/fetch_models.py --what lipsync   립싱크: LatentSync 1.5 UNet·whisper tiny, VAE, 얼굴 검출(buffalo_l)
    python docker/fetch_models.py --what all       위 + 분리(Demucs)·받아쓰기(Whisper)·목소리(MOSS-TTS 4B)·자막 검색(e5)

LatentSync 쪽은 그 환경의 파이썬(DUBAPP_LATENTSYNC_PY)으로 받아서, 실제로 쓰는 라이브러리와 같은 방식·같은 캐시에 둔다.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

LS_DIR = Path(os.environ.get("DUBAPP_LATENTSYNC_DIR", "/opt/LatentSync"))
LS_PY = os.environ.get("DUBAPP_LATENTSYNC_PY", "/usr/local/bin/latentsync-python")
LS_REPO = "ByteDance/LatentSync-1.5"
UNET_BYTES = 5_072_348_184  # latentsync_unet.pt (1.5) 크기


def log(msg: str) -> None:
    print(f"[모델] {msg}", flush=True)


def ls_python(code: str) -> None:
    """latentsync 환경 파이썬으로 짧은 코드를 돌린다(작업 폴더는 LatentSync 저장소: 원본이 상대 경로를 씀)."""
    subprocess.run([LS_PY, "-c", code], cwd=str(LS_DIR), check=True)


def fetch_latentsync() -> None:
    ck = LS_DIR / "checkpoints"  # 볼륨. checkpoints_v15 는 이미지 안에서 checkpoints/v15 를 가리키는 링크
    unet = ck / "v15" / "latentsync_unet.pt"
    tiny = ck / "whisper" / "tiny.pt"
    if unet.is_file() and unet.stat().st_size == UNET_BYTES and tiny.is_file():
        log("LatentSync 1.5 가중치 있음")
        return
    log("LatentSync 1.5 가중치 받는 중(약 5GB, 처음 한 번)")
    t = time.time()
    ls_python(
        "from huggingface_hub import hf_hub_download as d\n"
        f"d({LS_REPO!r}, 'latentsync_unet.pt', local_dir='checkpoints/v15')\n"
        f"d({LS_REPO!r}, 'whisper/tiny.pt', local_dir='checkpoints')\n")
    log(f"LatentSync 1.5 가중치 받음({time.time() - t:.0f}초)")


def fetch_vae() -> None:
    """입모양 합성이 쓰는 VAE. diffusers 가 HF 캐시(/root/.cache/huggingface, 볼륨)에서 찾는다.
    캐시에 있으면 네트워크에 묻지 않는다(오프라인으로 켜도 바로 지나감)."""
    ls_python(
        "from huggingface_hub import snapshot_download as s\n"
        "kw = dict(repo_id='stabilityai/sd-vae-ft-mse', allow_patterns=['config.json', 'diffusion_pytorch_model.safetensors'])\n"
        "try:\n"
        "    s(local_files_only=True, **kw)\n"
        "except Exception:\n"
        "    print('[모델] VAE(sd-vae-ft-mse) 받는 중', flush=True)\n"
        "    s(**kw)\n")
    log("VAE(sd-vae-ft-mse) 있음")


def fetch_buffalo() -> None:
    buffalo = LS_DIR / "checkpoints" / "auxiliary" / "models" / "buffalo_l"
    if (buffalo / "det_10g.onnx").is_file() and (buffalo / "2d106det.onnx").is_file():
        log("얼굴 검출(buffalo_l) 있음")
        return
    log("얼굴 검출 모델(buffalo_l) 받는 중")
    ls_python("from insightface.utils import ensure_available as e\n"
              "e('models', 'buffalo_l', root='checkpoints/auxiliary')\n")


def fetch_pipeline() -> None:
    """dub 환경 모델(첫 작업 때 저절로 받지만 미리 받아 두면 시연 때 기다리지 않음)."""
    from huggingface_hub import snapshot_download

    log("목소리 합성(MOSS-TTS 4B, 약 16GB) 받는 중")
    for repo in (os.environ.get("DUBAPP_MOSS_MODEL", "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"),
                 os.environ.get("DUBAPP_MOSS_CODEC", "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2")):
        if Path(repo).exists() or Path(repo).is_absolute() or repo.startswith("."):
            log(f"  폴더로 준 모델이라 받지 않음: {repo}")
        else:
            snapshot_download(repo)
    log("받아쓰기(Whisper large-v3-turbo) 받는 중")
    from faster_whisper import download_model

    download_model("large-v3-turbo")
    log("자막 검색(multilingual-e5-small) 받는 중")
    snapshot_download("intfloat/multilingual-e5-small")
    log("목소리 분리(Demucs htdemucs) 받는 중")
    from demucs.pretrained import get_model

    get_model("htdemucs")
    log("더빙 파이프라인 모델 준비 끝")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["lipsync", "all"], default="lipsync")
    args = ap.parse_args()
    steps = []
    if LS_DIR.is_dir():
        steps += [fetch_latentsync, fetch_vae, fetch_buffalo]
    else:
        log(f"LatentSync 가 없는 이미지라 립싱크 모델은 건너뜁니다({LS_DIR}).")
    if args.what == "all":
        steps.append(fetch_pipeline)
    ok = True
    for step in steps:
        try:
            step()
        except Exception as e:  # 하나가 실패해도 나머지는 받는다
            ok = False
            log(f"실패: {step.__name__}: {type(e).__name__}: {e}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
