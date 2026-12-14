"""Environment helpers: version recording, device / ASR settings (GPU or CPU Colab)."""
import json
import subprocess
from pathlib import Path

from .env_probe import probe

MAIN_PACKAGES = [
    "whisperx", "pyannote.audio", "torch", "torchaudio", "numpy", "scipy", "mediapipe",
    "scenedetect", "silero-vad", "g2p_en", "panphon", "jsonschema", "pyyaml", "inflect",
    "faster-whisper", "ctranslate2",
]
DF_PACKAGES = ["deepfilternet", "torch", "torchaudio", "numpy", "scipy"]


def collect_versions(names) -> dict:
    return probe(list(names))["packages"]


def probe_other_python(python_exe, names) -> dict:
    """Run env_probe.py inside another interpreter (e.g. the DF venv)."""
    script = Path(__file__).with_name("env_probe.py")
    out = subprocess.run([str(python_exe), "-I", str(script), *names],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def write_env_versions(out_dir, main: dict, df: dict | None = None, extra: dict | None = None) -> Path:
    p = Path(out_dir) / "reports" / "env_versions.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {"main": main, "df": df, "extra": extra or {}}
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # torch missing or broken -> treat as CPU
        return False


def resolve_device(requested: str = "auto", cuda_available: bool | None = None) -> str:
    """'auto' picks cuda when present; 'cuda' on a CPU-only runtime degrades to cpu."""
    has = globals()["cuda_available"]() if cuda_available is None else cuda_available
    if requested == "cpu":
        return "cpu"
    return "cuda" if has else "cpu"


def asr_settings(asr_cfg: dict, device: str) -> dict:
    if device == "cuda":
        return {"model": asr_cfg["model"], "compute_type": asr_cfg["compute_type_gpu"],
                "batch_size": asr_cfg["batch_size"]}
    return {"model": asr_cfg.get("model_cpu") or asr_cfg["model"],
            "compute_type": asr_cfg["compute_type_cpu"],
            "batch_size": asr_cfg.get("batch_size_cpu", asr_cfg["batch_size"])}
