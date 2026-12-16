"""S2: DeepFilterNet2 over the whole file, once, in the DF environment (subprocess + files).
Failure is FAILED -- there is deliberately NO proxy/Wiener fallback."""
import configparser
import subprocess
from pathlib import Path

from . import io_audio
from .env import probe_other_python


class EnhanceError(RuntimeError):
    pass


def parse_df_model_name(config_ini_text: str) -> str | None:
    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read_string(config_ini_text)
    except configparser.Error:
        return None
    for sec in cp.sections():
        if cp.has_option(sec, "model"):
            return cp.get(sec, "model").strip()
    return None


METHODS = ("df2", "demucs", "both")


def _run_demucs(out_dir: Path, cfg: dict, separator, session, device: str | None) -> dict:
    """mixture_48k -> audio/vocals_demucs_48k.wav (주 환경, 파이썬 API)."""
    import time

    from . import demucs_sep
    from .env import resolve_device
    dcfg = cfg["enhance"]["demucs"]
    try:
        if separator is None:
            separator = demucs_sep.DemucsSeparator(dcfg, device or resolve_device(cfg.get("device", "auto")))
        if session is not None:
            session.count_load("demucs")
        x, sr = io_audio.read_wav_mono(out_dir / "audio" / "mixture_48k.wav")
        t0 = time.perf_counter()
        y, bgm, info = demucs_sep.separate_mixture(x, sr, separator)
        seconds = time.perf_counter() - t0
    except demucs_sep.SeparateError as e:
        raise EnhanceError(f"demucs failed: {e}") from None
    io_audio.write_wav(out_dir / "audio" / "vocals_demucs_48k.wav", y, sr)  # soundfile (torchaudio.save 미사용)
    io_audio.write_wav(out_dir / "audio" / "bgm_48k.wav", bgm, sr)
    info.update({"seconds": seconds, "rtf": seconds / max(len(x) / sr, 1e-6)})
    return info


def _run_df2(out_dir: Path, cfg: dict, df_python, runner, session, src: Path) -> dict:
    audio = out_dir / "audio"
    dst48 = audio / "enhanced_48k.wav"
    meta_path = out_dir / "reports" / "df_meta.json"
    e = cfg["enhance"]
    runner = Path(runner) if runner else Path(__file__).with_name("df_runner.py")
    cmd = [str(df_python), str(runner), "--in", str(src), "--out", str(dst48), "--meta", str(meta_path),
           "--model-dir", e["model_base_dir"],
           "--chunk-if-longer", str(e["chunk_if_longer_sec"]), "--chunk-sec", str(e["chunk_sec"]),
           "--overlap-sec", str(e["chunk_overlap_sec"])]
    if e["post_filter"]:
        cmd.append("--post-filter")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise EnhanceError(f"df_runner exit {r.returncode}: {(r.stderr or r.stdout).strip()[-1000:]}")
    if not dst48.exists() or not meta_path.exists():
        raise EnhanceError("df_runner finished without producing output/meta")
    import json
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if session is not None:
        for _ in range(int(meta.get("load_count", 0))):
            session.count_load("deepfilternet2")
    try:
        version = probe_other_python(df_python, ["deepfilternet"])["packages"]["deepfilternet"]
    except Exception:  # noqa: BLE001 - version is informational
        version = None
    meta["_version"] = version
    return meta


def run_enhance(out_dir, cfg: dict, df_python, runner=None, session=None, separator=None, device=None) -> dict:
    """enhance.method: demucs (기본: 보컬 분리 + 배경음 스템 audio/bgm_48k.wav) | df2 (잡음 제거만) |
    both(demucs -> df2). 어느 방식이든 최종 음성은 audio/enhanced_48k.wav, audio/enhanced_16k.wav 로 같습니다
    (뒤 단계는 방식을 모릅니다). 배경음 스템은 demucs/both 일 때만 생깁니다."""
    out_dir = Path(out_dir)
    audio = out_dir / "audio"
    src = audio / "mixture_48k.wav"
    dst48, dst16 = audio / "enhanced_48k.wav", audio / "enhanced_16k.wav"
    voc_dm = audio / "vocals_demucs_48k.wav"
    bgm_path = audio / "bgm_48k.wav"
    meta_path = out_dir / "reports" / "df_meta.json"
    e = cfg["enhance"]
    method = e.get("method", "demucs")
    if method not in METHODS:
        raise EnhanceError(f"unknown enhance.method {method!r}; expected one of {METHODS}")
    if not src.exists():
        raise EnhanceError(f"input missing: {src}")
    for p in (dst48, dst16, meta_path, voc_dm, bgm_path):  # no stale output may survive a failed run
        p.unlink(missing_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    mix, sr_in = io_audio.read_wav_mono(src)
    stages, dm_info, meta = [], None, {}
    df_src = src
    if method in ("demucs", "both"):
        dm_info = _run_demucs(out_dir, cfg, separator, session, device)
        stages.append("demucs")
        df_src = voc_dm
    if method in ("df2", "both"):
        meta = _run_df2(out_dir, cfg, df_python, runner, session, df_src)
        stages.append("df2")
        y48, sr48 = io_audio.read_wav_mono(dst48)
    else:  # demucs only: 보컬 분리 결과가 곧 최종 음성
        y48, sr48 = io_audio.read_wav_mono(voc_dm)
        io_audio.write_wav(dst48, y48, sr48)
    io_audio.write_wav(dst16, io_audio.resample(y48, sr48, 16000), 16000)

    dur = len(mix) / sr_in
    total_s = float(meta.get("seconds", 0.0)) + float((dm_info or {}).get("seconds", 0.0))
    if method == "demucs":
        name, model, version = "demucs", dm_info["model"], None
    else:
        name, model, version = "deepfilternet", meta.get("df_model_name") or e["model_base_dir"], meta.get("_version")
    return {
        "method": method, "stages": stages,
        "bgm_path": "audio/bgm_48k.wav" if bgm_path.exists() else None,
        "name": name, "version": version, "model": model,
        "df_model_name": meta.get("df_model_name"),
        "model_dir_requested": e["model_base_dir"],
        "demucs": dm_info,
        "rtf": total_s / max(dur, 1e-6),
        "n_chunks": meta.get("n_chunks"), "load_count": meta.get("load_count"),
        "contrast_proxy_before_db": io_audio.speech_silence_contrast_proxy_db(mix, sr_in),
        "contrast_proxy_after_db": io_audio.speech_silence_contrast_proxy_db(y48, sr48),
        "signatures": {"init_df": meta.get("init_df_signature"), "enhance": meta.get("enhance_signature"),
                       "demucs_apply": (dm_info or {}).get("signature")},
    }
