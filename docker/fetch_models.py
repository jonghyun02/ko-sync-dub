"""컨테이너 첫 실행 때 모델 가중치 받기. 이미 있으면 건너뛰고, 받은 것은 볼륨에 남는다.

    python docker/fetch_models.py --what lipsync   립싱크: LatentSync 1.5 UNet·whisper tiny, VAE, 얼굴 검출(buffalo_l)
    python docker/fetch_models.py --what all       위 + 분리(Mel-Band RoFormer)·받아쓰기(WhisperX large-v3-turbo, 정렬 wav2vec2)·
                                                   목소리(MOSS-TTS 4B)·자막 검색(e5)

LatentSync·앞단(분리·받아쓰기) 모델은 그 환경의 파이썬(DUBAPP_LATENTSYNC_PY·DUBAPP_FRONT_PY)으로 받아서,
실제로 쓰는 라이브러리와 같은 방식·같은 캐시에 둔다.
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
LS_DIR = Path(_env_or("DUBAPP_LATENTSYNC_DIR", "/opt/LatentSync"))
LS_PY = _env_or("DUBAPP_LATENTSYNC_PY", "/usr/local/bin/latentsync-python")
LS_REPO = "ByteDance/LatentSync-1.5"
FRONT_PY = _env_or("DUBAPP_FRONT_PY", "/usr/local/bin/front-python")
SEPARATOR_MODELS = _env_or("DUBAPP_SEPARATOR_MODELS", "/data/cache/audio-separator")
UNET_MIN_BYTES = 4_000_000_000   # 리비전 변경·손상 감지 하한
TINY_MIN_BYTES = 70_000_000      # whisper/tiny.pt (~75MB) 손상·빈 파일 감지 하한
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


def ls_python(code: str) -> None:
    """latentsync 환경 파이썬으로 짧은 코드를 돌린다(작업 폴더는 LatentSync 저장소: 원본이 상대 경로를 씀)."""
    subprocess.run([LS_PY, "-c", code], cwd=str(LS_DIR), env=_sub_env(), check=True)


def fetch_latentsync() -> None:
    ck = LS_DIR / "checkpoints"  # 볼륨. checkpoints_v15 는 이미지 안에서 checkpoints/v15 를 가리키는 링크
    unet = ck / "v15" / "latentsync_unet.pt"
    tiny = ck / "whisper" / "tiny.pt"
    rev_marker = ck / "v15" / ".revision"
    rev = _opt_rev("DUBAPP_LATENTSYNC_REVISION")
    saved_rev = rev_marker.read_text(encoding="utf-8").strip() if rev_marker.is_file() else ""
    rev_ok = saved_rev == (rev or "")
    unet_ok = unet.is_file() and unet.stat().st_size >= UNET_MIN_BYTES
    if rev_ok and unet_ok and tiny.is_file() and tiny.stat().st_size >= TINY_MIN_BYTES:
        log("LatentSync 1.5 가중치 있음")
        return
    log("LatentSync 1.5 가중치 받는 중(약 5GB, 처음 한 번)")
    t = time.time()
    ls_python(
        "from huggingface_hub import hf_hub_download as d\n"
        f"kw = {{'revision': {rev!r}}} if {rev!r} else {{}}\n"
        f"d({LS_REPO!r}, 'latentsync_unet.pt', local_dir='checkpoints/v15', **kw)\n"
        f"d({LS_REPO!r}, 'whisper/tiny.pt', local_dir='checkpoints', **kw)\n")
    if not (unet.is_file() and unet.stat().st_size >= UNET_MIN_BYTES):
        raise RuntimeError(f"v15/latentsync_unet.pt 크기가 비정상입니다: {unet}")
    if not (tiny.is_file() and tiny.stat().st_size >= TINY_MIN_BYTES):
        raise RuntimeError(f"whisper/tiny.pt 크기가 비정상입니다: {tiny}")
    tmp_rev = rev_marker.with_name(f"{rev_marker.name}.{os.getpid()}.tmp")
    try:
        tmp_rev.write_text(rev or "", encoding="utf-8")
        os.replace(tmp_rev, rev_marker)
    except BaseException:
        tmp_rev.unlink(missing_ok=True)
        raise
    log(f"LatentSync 1.5 가중치 받음({time.time() - t:.0f}초)")


def fetch_vae() -> None:
    """입모양 합성이 쓰는 VAE. diffusers 가 HF 캐시(/data/cache/huggingface, 볼륨)에서 찾는다.
    캐시에 있으면 네트워크에 묻지 않는다(오프라인으로 켜도 바로 지나감)."""
    rev = _opt_rev("DUBAPP_VAE_REVISION")
    ls_python(
        "from huggingface_hub import snapshot_download as s\n"
        "kw = dict(repo_id='stabilityai/sd-vae-ft-mse', allow_patterns=['config.json', 'diffusion_pytorch_model.safetensors'])\n"
        f"if {rev!r}: kw['revision'] = {rev!r}\n"
        "try:\n"
        "    s(local_files_only=True, **kw)\n"
        "except Exception:\n"
        "    print('[모델] VAE(sd-vae-ft-mse) 받는 중', flush=True)\n"
        "    s(**kw)\n")
    log("VAE(sd-vae-ft-mse) 있음")


def fetch_buffalo() -> None:
    buffalo = LS_DIR / "checkpoints" / "auxiliary" / "models" / "buffalo_l"
    det = buffalo / "det_10g.onnx"
    lmk = buffalo / "2d106det.onnx"
    if det.is_file() and det.stat().st_size > 0 and lmk.is_file() and lmk.stat().st_size > 0:
        log("얼굴 검출(buffalo_l) 있음")
        return
    log("얼굴 검출 모델(buffalo_l) 받는 중")
    ls_python("from insightface.utils import ensure_available as e\n"
              "e('models', 'buffalo_l', root='checkpoints/auxiliary')\n")
    if not (det.is_file() and det.stat().st_size > 0 and lmk.is_file() and lmk.stat().st_size > 0):
        raise RuntimeError(f"buffalo_l 모델 파일이 없거나 비어 있습니다: {buffalo}")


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
    def _on_term(_signum, _frame) -> None:
        raise SystemExit(143)

    def _on_int(_signum, _frame) -> None:
        raise SystemExit(130)

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_term)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, _on_int)

    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["lipsync", "all"], default="lipsync")
    args = ap.parse_args()
    steps = []
    if LS_DIR.is_dir():
        steps += [fetch_latentsync, fetch_vae, fetch_buffalo]
    else:
        log(f"LatentSync 가 없는 이미지라 립싱크 모델은 건너뜁니다({LS_DIR}).")
    if args.what == "all":
        steps += [fetch_moss, fetch_embedder, fetch_front_asr, fetch_front_separator]
    ok = True
    try:
        for step in steps:
            try:
                step()
            except Exception as e:  # 하나가 실패해도 나머지는 받는다
                ok = False
                log(f"실패: {step.__name__}: {type(e).__name__}: {e}")
    except KeyboardInterrupt:
        return 130
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
