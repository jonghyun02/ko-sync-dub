"""컨테이너 첫 실행 때 모델 가중치 받기. 이미 있으면 건너뛰고, 받은 것은 볼륨에 남는다.

    python docker/fetch_models.py --what lipsync   립싱크: VidDub (AIPeanutman/VidDub, Wan2.1-VACE-1.3B, whisper-small)
    python docker/fetch_models.py --what all       위 + 분리(Mel-Band RoFormer)·받아쓰기(WhisperX large-v3-turbo, 정렬 wav2vec2)·
                                                   목소리(MOSS-TTS 4B)·자막 검색(e5)

앞단(분리·받아쓰기) 모델은 그 환경의 파이썬(DUBAPP_FRONT_PY)으로 받아서,
실제로 쓰는 라이브러리와 같은 방식·같은 캐시에 둔다.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
VIDDUB_DIR = Path(os.environ.get("DUBAPP_VIDDUB_DIR", "/opt/VidDub"))
VIDDUB_WEIGHTS = Path(os.environ.get("DUBAPP_VIDDUB_WEIGHTS", str(VIDDUB_DIR / "weights")))
FRONT_PY = os.environ.get("DUBAPP_FRONT_PY", "/usr/local/bin/front-python")
SEPARATOR_MODELS = os.environ.get("DUBAPP_SEPARATOR_MODELS", "/data/cache/audio-separator")


def log(msg: str) -> None:
    print(f"[모델] {msg}", flush=True)


def _sub_env(**extra: str) -> dict[str, str]:
    env = dict(os.environ, **extra)
    env.pop("ANTHROPIC_API_KEY", None)
    return env


def _opt_rev(env_name: str) -> str | None:
    val = (os.environ.get(env_name) or "").strip()
    return val or None


def _snapshot_cached(repo_id: str, *, revision: str | None = None, allow_patterns: list[str] | None = None) -> None:
    """로컬 캐시에 있으면 네트워크에 묻지 않고 통과한다(오프라인 기동 지원)."""
    from huggingface_hub import snapshot_download

    kw: dict = {"repo_id": repo_id}
    if revision:
        kw["revision"] = revision
    if allow_patterns:
        kw["allow_patterns"] = allow_patterns
    try:
        snapshot_download(local_files_only=True, **kw)
    except Exception:  # noqa: BLE001
        snapshot_download(**kw)


def _download_local_repo(
    repo_id: str,
    local_dir: Path,
    *,
    required: list[tuple[str, int]],
    allow_patterns: list[str],
    rev_env: str,
    label: str,
) -> None:
    """HF 저장소를 local_dir 로 받고 필수 파일 크기와 리비전 표시를 확인한다."""
    from huggingface_hub import snapshot_download

    rev = _opt_rev(rev_env)
    marker = local_dir / ".revision"
    saved_rev = marker.read_text(encoding="utf-8").strip() if marker.is_file() else ""
    rev_ok = saved_rev == (rev or "")

    def ready() -> bool:
        for rel, min_bytes in required:
            p = local_dir / rel
            if min_bytes < 0:
                if not p.is_dir():
                    return False
            elif not (p.is_file() and p.stat().st_size >= min_bytes):
                return False
        return True

    if rev_ok and ready():
        log(f"{label} 있음")
        return

    log(f"{label} 받는 중(처음 한 번)")
    t = time.time()
    local_dir.mkdir(parents=True, exist_ok=True)
    kw: dict = {
        "repo_id": repo_id,
        "local_dir": str(local_dir),
        "allow_patterns": allow_patterns,
    }
    if rev:
        kw["revision"] = rev
    snapshot_download(**kw)
    if not ready():
        missing = [rel for rel, _ in required if not (local_dir / rel).exists()]
        raise RuntimeError(f"{label} 필수 파일이 없거나 크기가 비정상입니다: {missing}")
    marker.write_text(rev or "", encoding="utf-8")
    log(f"{label} 받음({time.time() - t:.0f}초)")


def fetch_viddub_model() -> None:
    _download_local_repo(
        "AIPeanutman/VidDub",
        VIDDUB_WEIGHTS / "VidDub",
        required=[
            ("config.json", 100),
            ("dit/diffusion_pytorch_model.safetensors", 2_000_000_000),
            ("vace/diffusion_pytorch_model.safetensors", 1_000_000_000),
            ("audio_adapter/model.safetensors", 900_000_000),
        ],
        allow_patterns=["*.json", "*.md", "*.safetensors", "dit/*", "vace/*", "audio_adapter/*"],
        rev_env="DUBAPP_VIDDUB_REVISION",
        label="VidDub 가중치(약 5.5GB)",
    )


def fetch_wan_vace() -> None:
    _download_local_repo(
        "Wan-AI/Wan2.1-VACE-1.3B",
        VIDDUB_WEIGHTS / "Wan2.1-VACE-1.3B",
        required=[
            ("config.json", 50),
            ("diffusion_pytorch_model.safetensors", 6_000_000_000),
            ("Wan2.1_VAE.pth", 400_000_000),
            ("models_t5_umt5-xxl-enc-bf16.pth", 10_000_000_000),
            ("google/umt5-xxl", -1),
        ],
        allow_patterns=[
            "config.json",
            "diffusion_pytorch_model.safetensors",
            "Wan2.1_VAE.pth",
            "models_t5_umt5-xxl-enc-bf16.pth",
            "google/umt5-xxl/*",
        ],
        rev_env="DUBAPP_WAN_VACE_REVISION",
        label="Wan2.1-VACE-1.3B 기반 가중치(약 19GB)",
    )


def fetch_whisper_small() -> None:
    _download_local_repo(
        "openai/whisper-small",
        VIDDUB_WEIGHTS / "whisper-small",
        required=[
            ("config.json", 50),
            ("model.safetensors", 800_000_000),
        ],
        allow_patterns=["*.json", "*.txt", "model.safetensors"],
        rev_env="DUBAPP_WHISPER_SMALL_REVISION",
        label="Whisper-small 가중치(약 1GB)",
    )


def fetch_moss() -> None:
    """목소리 합성 모델(MOSS-TTS 4B + Audio Tokenizer). 캐시가 있으면 오프라인 통과."""
    log("목소리 합성(MOSS-TTS 4B, 약 16GB) 확인/받는 중")
    moss_model = (os.environ.get("DUBAPP_MOSS_MODEL") or "").strip() or "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"
    moss_codec = (os.environ.get("DUBAPP_MOSS_CODEC") or "").strip() or "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
    specs = (
        (moss_model, _opt_rev("DUBAPP_MOSS_REVISION")),
        (moss_codec, _opt_rev("DUBAPP_MOSS_CODEC_REVISION")),
    )
    for repo, rev in specs:
        p = Path(repo)
        if p.is_absolute() or repo.startswith(".") or "\\" in repo or (REPO_ROOT / p).exists():
            log(f"  폴더로 준 모델이라 받지 않음: {repo}")
        else:
            _snapshot_cached(repo, revision=rev)


def fetch_embedder() -> None:
    """자막 의미 검색 임베딩 모델(multilingual-e5-small)."""
    log("자막 검색(multilingual-e5-small) 확인/받는 중")
    _snapshot_cached("intfloat/multilingual-e5-small", revision=_opt_rev("DUBAPP_EMBED_REVISION"))


def fetch_front_asr() -> None:
    """받아쓰기(WhisperX large-v3-turbo · VAD · wav2vec2 낱말 정렬 · nltk punkt_tab). 오프라인 캐시 우선."""
    log("받아쓰기(WhisperX large-v3-turbo · VAD · wav2vec2 · nltk) 확인/받는 중")
    nltk_dir = os.environ.get("NLTK_DATA", "/data/cache/nltk_data")
    torch_home = os.environ.get("TORCH_HOME", "/data/cache/torch")
    code = (
        f"import os, sys; from pathlib import Path; sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from pipeline.config import ASR_LANGUAGE, ASR_MODEL\n"
        "from faster_whisper.utils import download_model\n"
        "try:\n"
        "    download_model(ASR_MODEL, local_files_only=True)\n"
        "except Exception:\n"
        "    download_model(ASR_MODEL)\n"
        "ckpts = Path(" + repr(torch_home) + ") / 'hub' / 'checkpoints'\n"
        "has_align = ASR_LANGUAGE == 'en' and ckpts.is_dir() and any(p.stat().st_size > 10_000_000 for p in ckpts.glob('wav2vec2*.pth'))\n"
        "if not has_align:\n"
        "    import whisperx\n"
        "    whisperx.load_align_model(language_code=ASR_LANGUAGE, device='cpu')\n"
        "try:\n"
        "    import torch\n"
        "    from whisperx.vads.pyannote import load_vad_model\n"
        "    load_vad_model(torch.device('cpu'))\n"
        "except Exception as e:\n"
        "    print(f'[모델] WhisperX VAD 프리페치 건너뜀: {e}', flush=True)\n"
        "import nltk\n"
        f"nltk_dir = {nltk_dir!r}\n"
        "if nltk_dir not in nltk.data.path: nltk.data.path.insert(0, nltk_dir)\n"
        "try:\n"
        "    nltk.data.find('tokenizers/punkt_tab')\n"
        "except LookupError:\n"
        "    nltk.download('punkt_tab', download_dir=nltk_dir, quiet=True, raise_on_error=True)\n"
    )
    subprocess.run([FRONT_PY, "-c", code], check=True, env=_sub_env(CUDA_VISIBLE_DEVICES=""))


def fetch_front_separator() -> None:
    """분리 모델(Mel-Band RoFormer). 이미 받아 두었으면 네트워크 없이 통과한다."""
    log("분리(Mel-Band RoFormer) 확인/받는 중")
    code = (
        f"import sys; from pathlib import Path; sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from pipeline.config import SEPARATOR_MODEL\n"
        f"model_dir = Path({SEPARATOR_MODELS!r})\n"
        "target = model_dir / SEPARATOR_MODEL\n"
        "yaml_ok = (not SEPARATOR_MODEL.endswith('.ckpt')) or target.with_suffix('.yaml').is_file()\n"
        "checks_ok = (model_dir / 'download_checks.json').is_file()\n"
        "if target.is_file() and target.stat().st_size > 1_000_000 and yaml_ok and checks_ok:\n"
        "    print(f'[모델] 분리 모델 있음: {target.name}', flush=True)\n"
        "else:\n"
        "    from audio_separator.separator import Separator\n"
        "    Separator(model_file_dir=str(model_dir), output_dir='/tmp').download_model_files(SEPARATOR_MODEL)\n"
    )
    subprocess.run([FRONT_PY, "-c", code], check=True, env=_sub_env(CUDA_VISIBLE_DEVICES=""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["lipsync", "all"], default="lipsync")
    args = ap.parse_args()
    steps = []
    if VIDDUB_DIR.is_dir():
        steps += [fetch_viddub_model, fetch_wan_vace, fetch_whisper_small]
    else:
        log(f"VidDub 가 없는 이미지라 립싱크 모델은 건너뜁니다({VIDDUB_DIR}).")
    if args.what == "all":
        steps += [fetch_moss, fetch_embedder, fetch_front_asr, fetch_front_separator]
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
