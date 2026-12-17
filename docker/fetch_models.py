"""컨테이너를 처음 켤 때 모델 가중치를 받습니다. 이미 있으면 건너뛰고, 받은 것은 볼륨에 남습니다.


<실행 방법 정리>
    python docker/fetch_models.py --what lipsync   립싱크: VidDub 2스텝, Wan2.1-VACE 1.3B, whisper-small
    python docker/fetch_models.py --what all       위 + 분리(Mel-Band RoFormer)·받아쓰기(WhisperX large-v3-turbo, 정렬 wav2vec2)·
                                                   목소리(MOSS-TTS 4B)·dubsel 의미 검사(CometKiwi, HF_TOKEN·약관 동의 필요)·
                                                   화자 분리(Nemotron 3 Diarization .nemo, 고정 판)


<모델을 두는 곳 정리>
VidDub 가중치는 DUBAPP_VIDDUB_WEIGHTS 아래에 VidDub 이 찾는 폴더 이름 그대로 둡니다. 앞단(분리·받아쓰기) 모델은 그 환경의
파이썬(DUBAPP_FRONT_PY)으로 받아서, 실제로 쓰는 라이브러리와 같은 방식·같은 캐시에 둡니다.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def _env_or(name: str, default: str) -> str:
    return (os.environ.get(name) or "").strip() or default


REPO_ROOT = Path(__file__).resolve().parents[1]
VIDDUB_WEIGHTS = Path(_env_or("DUBAPP_VIDDUB_WEIGHTS", "/data/cache/viddub"))
# (폴더, HF 이름, 고정한 커밋, {받을 파일: 바이트 크기}, 함께 받을 작은 파일). 크기는 받다 끊긴 파일을 알아보는 데 씁니다
VIDDUB_MODELS = (
    ("VidDub", "AIPeanutman/VidDub", "1d0209596ba8babc185246b5067126ff687316f0",
     {"dit/diffusion_pytorch_model.safetensors": 2_838_077_384,
      "vace/diffusion_pytorch_model.safetensors": 1_469_996_840,
      "audio_adapter/model.safetensors": 1_147_967_620,
      "config.json": 1_050}, ["*.json", "LICENSE"]),
    ("Wan2.1-VACE-1.3B", "Wan-AI/Wan2.1-VACE-1.3B", "574e6a744642ce3bee319afc31496b88bde8aac4",
     {"diffusion_pytorch_model.safetensors": 7_146_067_848,
      "models_t5_umt5-xxl-enc-bf16.pth": 11_361_920_418,
      "Wan2.1_VAE.pth": 507_609_880,
      "google/umt5-xxl/spiece.model": 4_548_313,
      "google/umt5-xxl/tokenizer.json": 16_837_417}, ["google/umt5-xxl/*", "config.json", "LICENSE.txt"]),
    ("whisper-small", "openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d",
     {"model.safetensors": 966_995_080, "config.json": 1_967}, ["*.json", "merges.txt"]),
)
FRONT_PY = _env_or("DUBAPP_FRONT_PY", "/usr/local/bin/front-python")
DUBSEL_PY = _env_or("DUBAPP_DUBSEL_PY", _env_or("DUBSEL_PY", "/usr/local/bin/dubsel-python"))
DUBSEL_SERVICE_CFG = REPO_ROOT / "pipeline" / "dubsel" / "dubsel_service" / "integration" / "config" / "service.yaml"
SEPARATOR_MODELS = _env_or("DUBAPP_SEPARATOR_MODELS", "/data/cache/audio-separator")
_STRIP_SECRETS = ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "LANGSMITH_API_KEY")


def log(msg: str) -> None:
    print(f"[모델] {msg}", flush=True)


def _sub_env(**extra: str) -> dict[str, str]:
    env = dict(os.environ, **extra)
    for key in _STRIP_SECRETS:
        env.pop(key, None)
    return env


def _opt_rev(env_name: str) -> str | None:
    val = (os.environ.get(env_name) or "").strip()
    return val or None


def _snapshot_cached(repo_id: str, *, revision: str | None = None, allow_patterns: list[str] | None = None) -> None:
    """로컬 캐시에 있으면 네트워크에 묻지 않고 통과합니다(오프라인 기동 지원)."""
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


def _size_mismatch(folder: Path, files: dict[str, int]) -> list[str]:
    return [name for name, size in files.items()
            if not (folder / name).is_file() or (folder / name).stat().st_size != size]


def fetch_viddub() -> None:
    """립싱크(VidDub 2스텝) 가중치. 다 있으면 네트워크에 묻지 않고, 끊겼으면 빠진 파일만 이어 받습니다."""
    from huggingface_hub import snapshot_download

    for sub, repo, revision, files, extra in VIDDUB_MODELS:
        folder = VIDDUB_WEIGHTS / sub
        if not _size_mismatch(folder, files):
            log(f"{sub} 가중치 있음")
            continue
        log(f"{sub} 가중치 받는 중(약 {sum(files.values()) / 1e9:.1f}GB, 처음 한 번)")
        t = time.time()
        snapshot_download(repo, revision=revision, local_dir=folder, allow_patterns=[*files, *extra])
        bad = _size_mismatch(folder, files)
        if bad:
            raise RuntimeError(f"{folder} 의 파일이 없거나 크기가 다릅니다: {', '.join(bad)}")
        log(f"{sub} 가중치 받음({time.time() - t:.0f}초)")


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


def fetch_front_asr() -> None:
    """받아쓰기(WhisperX large-v3-turbo · VAD · wav2vec2 낱말 정렬 · nltk punkt_tab). 오프라인 캐시 우선."""
    log("받아쓰기(WhisperX large-v3-turbo · VAD · wav2vec2 · nltk) 확인/받는 중")
    nltk_dir = _env_or("NLTK_DATA", "/data/cache/nltk_data")
    torch_home = _env_or("TORCH_HOME", "/data/cache/torch")
    hf_home = _env_or("HF_HOME", "/data/cache/huggingface")
    code = (
        f"import os, sys; from pathlib import Path; sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from pipeline.config import ASR_LANGUAGE, ASR_MODEL\n"
        "from faster_whisper.utils import download_model\n"
        "try:\n"
        "    download_model(ASR_MODEL, local_files_only=True)\n"
        "except Exception:\n"
        "    download_model(ASR_MODEL)\n"
        "import nltk\n"
        f"nltk_dir = {nltk_dir!r}\n"
        "if nltk_dir not in nltk.data.path: nltk.data.path.insert(0, nltk_dir)\n"
        "try:\n"
        "    nltk.data.find('tokenizers/punkt_tab')\n"
        "except LookupError:\n"
        "    nltk.download('punkt_tab', download_dir=nltk_dir, quiet=True, raise_on_error=True)\n"
        f"torch_root = Path({torch_home!r})\n"
        "ckpts = torch_root / 'hub' / 'checkpoints'\n"
        "has_align = False\n"
        "if ASR_LANGUAGE == 'en':\n"
        "    has_align = ckpts.is_dir() and any(p.stat().st_size > 10_000_000 for p in ckpts.glob('wav2vec2*.pth'))\n"
        "else:\n"
        "    from whisperx.alignment import DEFAULT_ALIGN_MODELS_HF, DEFAULT_ALIGN_MODELS_TORCH\n"
        "    hf_repo = DEFAULT_ALIGN_MODELS_HF.get(ASR_LANGUAGE)\n"
        "    if hf_repo:\n"
        "        from huggingface_hub import snapshot_download\n"
        "        try:\n"
        "            snapshot_download(repo_id=hf_repo, local_files_only=True)\n"
        "            has_align = True\n"
        "        except Exception:\n"
        "            has_align = False\n"
        "    elif ASR_LANGUAGE in DEFAULT_ALIGN_MODELS_TORCH and ckpts.is_dir():\n"
        "        tag = DEFAULT_ALIGN_MODELS_TORCH[ASR_LANGUAGE].lower()\n"
        "        has_align = any(tag in p.name.lower() and p.stat().st_size > 10_000_000 for p in ckpts.glob('*.pt*'))\n"
        "if not has_align:\n"
        "    import whisperx\n"
        "    whisperx.load_align_model(language_code=ASR_LANGUAGE, device='cpu')\n"
        "has_vad = any(p.stat().st_size > 1_000_000 for p in torch_root.rglob('whisperx-vad-segmentation.bin')) if torch_root.is_dir() else False\n"
        "if not has_vad:\n"
        "    import torch\n"
        "    from whisperx.vads.pyannote import load_vad_model\n"
        "    load_vad_model(torch.device('cpu'))\n"
    )
    subprocess.run(
        [FRONT_PY, "-c", code],
        check=True,
        env=_sub_env(CUDA_VISIBLE_DEVICES="", HF_HOME=hf_home, TORCH_HOME=torch_home, NLTK_DATA=nltk_dir),
    )


def fetch_front_separator() -> None:
    """분리 모델(Mel-Band RoFormer, dubsel 용 htdemucs). 이미 받아 두었으면 네트워크 없이 통과합니다."""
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
        # dubsel 용 htdemucs: yaml 에 적힌 가중치 서명마다 .th 파일이 있으면 통과
        "import re\n"
        "from pipeline.config import DUBSEL_SEPARATOR_MODEL\n"
        "y = model_dir / DUBSEL_SEPARATOR_MODEL\n"
        "sigs = re.findall(r'[0-9a-f]{8}', y.read_text()) if y.is_file() else []\n"
        "if sigs and all(any(model_dir.glob(f'{g}*.th')) for g in sigs):\n"
        "    print(f'[모델] dubsel 용 분리 모델 있음: {y.name}', flush=True)\n"
        "else:\n"
        "    from audio_separator.separator import Separator\n"
        "    Separator(model_file_dir=str(model_dir), output_dir='/tmp').download_model_files(DUBSEL_SEPARATOR_MODEL)\n"
    )
    subprocess.run([FRONT_PY, "-c", code], check=True, env=_sub_env(CUDA_VISIBLE_DEVICES=""))


def fetch_dubsel_qe() -> None:
    """dubsel 의 의미 검사 모델(CometKiwi, 설정 service.yaml 의 c4.model)과 그 인코더의 토크나이저·설정.
    dubsel 환경의 파이썬으로 comet 이 찾는 Hugging Face 캐시에 받습니다. 약관 동의가 필요한 모델이라 HF_TOKEN 이 있어야 하고,
    못 받아도 작업은 dubsel 을 건너뛰고 원래 번역으로 진행합니다."""
    log("dubsel 의미 검사(CometKiwi) 확인/받는 중")
    code = (
        "import os, re, sys, yaml\n"
        "from pathlib import Path\n"
        "from huggingface_hub import snapshot_download\n"
        f"name = yaml.safe_load(open({str(DUBSEL_SERVICE_CFG)!r}, encoding='utf-8'))['c4']['model']\n"
        "def get(repo, pats=None):\n"
        "    try:\n"
        "        return snapshot_download(repo, allow_patterns=pats, local_files_only=True)\n"
        "    except Exception:\n"
        "        return snapshot_download(repo, allow_patterns=pats)\n"
        "try:\n"
        "    root = Path(snapshot_download(name, local_files_only=True))\n"
        "except Exception:\n"
        "    if not os.environ.get('HF_TOKEN'):\n"
        "        print(f'[모델] CometKiwi({name}) 건너뜀: HF_TOKEN 이 없습니다(약관 동의한 계정의 토큰을 .env 에). "
        "없으면 dubsel 은 건너뛰고 원래 번역으로 더빙합니다.', flush=True)\n"
        "        sys.exit(0)\n"
        "    root = Path(snapshot_download(name))\n"
        "hp = root / 'hparams.yaml'\n"
        "m = re.search(r'^pretrained_model:\\s*(\\S+)', hp.read_text(encoding='utf-8'), re.M) if hp.is_file() else None\n"
        "if m:\n"
        "    get(m.group(1), ['*.json', '*.model', 'tokenizer*'])\n"
        "print(f'[모델] CometKiwi 있음: {name}' + (f' (인코더 {m.group(1)})' if m else ''), flush=True)\n"
    )
    subprocess.run([DUBSEL_PY, "-c", code], check=True, env=_sub_env(CUDA_VISIBLE_DEVICES=""))


def fetch_diar() -> None:
    """화자 분리(Nemotron 3 Diarization) .nemo 를 고정 판으로 모델 폴더/diar 에 받습니다. DUBAPP_DIARIZE=0 이면 건너뜀."""
    if (os.environ.get("DUBAPP_DIARIZE") or "1").strip().lower() in ("0", "false", "no", "off"):
        log("화자 분리 꺼짐(DUBAPP_DIARIZE=0) — 모델 받기 건너뜀")
        return
    sys.path.insert(0, str(REPO_ROOT))
    from huggingface_hub import hf_hub_download

    from pipeline.config import DIAR_MODEL, DIAR_NEMO_FILE, DIAR_REVISION

    folder = Path(_env_or("DUBAPP_MODELS_DIR", "/data/cache/models")) / "diar" / DIAR_REVISION[:12]  # 판마다 폴더
    dest = folder / DIAR_NEMO_FILE
    if dest.is_file() and dest.stat().st_size > 100_000_000:
        log(f"화자 분리 모델 있음: {dest}")
        return
    log(f"화자 분리 모델({DIAR_MODEL}@{DIAR_REVISION[:12]}) 받는 중 → {dest}")
    folder.mkdir(parents=True, exist_ok=True)
    hf_hub_download(DIAR_MODEL, DIAR_NEMO_FILE, revision=DIAR_REVISION, local_dir=str(folder))


def main() -> int:
    def _on_term(_signum, _frame) -> None:
        raise SystemExit(143)

    def _on_int(_signum, _frame) -> None:
        raise SystemExit(130)

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_term)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, _on_int)

    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["lipsync", "all"], default="all")
    args = ap.parse_args()
    steps = [fetch_viddub]
    if args.what == "all":
        steps += [fetch_moss, fetch_front_asr, fetch_front_separator, fetch_dubsel_qe, fetch_diar]
    ok = True
    try:
        for step in steps:
            try:
                step()
            except Exception as e:  # 하나가 실패해도 나머지는 받습니다
                ok = False
                log(f"실패: {step.__name__}: {type(e).__name__}: {e}")
    except KeyboardInterrupt:
        return 130
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
