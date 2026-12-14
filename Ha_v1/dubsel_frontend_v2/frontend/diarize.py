"""S3: speaker diarization (pyannote community-1), overlap timeline, deterministic speaker ids."""
import inspect
import os
import time
from importlib import metadata
from pathlib import Path
from typing import NamedTuple

from . import io_audio
from .env import resolve_device
from .units import to_ms


class DiarizeError(RuntimeError):
    pass


class Turn(NamedTuple):
    start_ms: int
    end_ms: int
    speaker: str


# ---------------- pure functions ----------------
def overlap_timeline(turns: list[Turn], min_overlap_ms: int) -> list[dict]:
    """Time spans where >=2 DIFFERENT speakers talk, merged; spans shorter than
    min_overlap_ms (per speaker pair) are dropped."""
    ts = sorted(turns)
    pieces = []
    for i, a in enumerate(ts):
        for b in ts[i + 1:]:
            if b.start_ms >= a.end_ms:
                break
            if a.speaker == b.speaker:
                continue
            s, e = max(a.start_ms, b.start_ms), min(a.end_ms, b.end_ms)
            if e - s >= min_overlap_ms:
                pieces.append([s, e, {a.speaker, b.speaker}])
    pieces.sort(key=lambda p: (p[0], p[1]))
    merged = []
    for s, e, spk in pieces:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
            merged[-1][2] |= spk
        else:
            merged.append([s, e, set(spk)])
    return [{"start_ms": s, "end_ms": e, "speakers": sorted(spk)} for s, e, spk in merged]


def max_simultaneous(turns: list[Turn]) -> int:
    events = []
    for t in turns:
        events += [(t.start_ms, 1), (t.end_ms, -1)]
    events.sort(key=lambda x: (x[0], x[1]))  # ends before starts at the same instant
    cur = best = 0
    for _, d in events:
        cur += d
        best = max(best, cur)
    return best


def relabel_mapping(turns: list[Turn]) -> dict[str, str]:
    """Raw label -> SPK_00, SPK_01 ... ordered by first speech time (ties: label)."""
    first = {}
    for t in turns:
        first[t.speaker] = min(first.get(t.speaker, t.start_ms), t.start_ms)
    order = sorted(first, key=lambda lab: (first[lab], lab))
    return {lab: f"SPK_{i:02d}" for i, lab in enumerate(order)}


def apply_mapping(turns: list[Turn], mapping: dict[str, str]) -> list[Turn]:
    return [Turn(t.start_ms, t.end_ms, mapping[t.speaker]) for t in turns]


def speech_ms_per_speaker(turns: list[Turn]) -> dict[str, int]:
    out: dict[str, int] = {}
    for t in turns:
        out[t.speaker] = out.get(t.speaker, 0) + (t.end_ms - t.start_ms)
    return out


def write_rttm(path, turns: list[Turn], uri: str) -> None:
    lines = [f"SPEAKER {uri} 1 {t.start_ms / 1000:.3f} {(t.end_ms - t.start_ms) / 1000:.3f} "
             f"<NA> <NA> {t.speaker} <NA> <NA>" for t in turns]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_rttm(path) -> list[Turn]:
    turns = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        f = ln.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            s = float(f[3])
            turns.append(Turn(to_ms(s), to_ms(s + float(f[4])), f[7]))
    return turns


# ---------------- model / orchestration ----------------
def _scrub(text: str, secret: str | None) -> str:
    return text.replace(secret, "***") if secret else text


def _load_pipeline(name: str, token: str, device: str):
    from pyannote.audio import Pipeline  # lazy: main env only

    sig = inspect.signature(Pipeline.from_pretrained)
    kw = "token" if "token" in sig.parameters else "use_auth_token"
    pipe = Pipeline.from_pretrained(name, **{kw: token})
    if pipe is None:
        raise RuntimeError("from_pretrained returned None (model access not granted for this token?)")
    if device == "cuda":
        import torch
        pipe.to(torch.device("cuda"))
    return pipe, str(sig)


def _audio_input(x, sr: int) -> dict:
    # In-memory input avoids pyannote 4.x's file decoding path (torchcodec/ffmpeg dependency).
    try:
        import torch
        w = torch.from_numpy(x).unsqueeze(0)
    except ImportError:  # only in the torch-less dev environment (tests)
        w = x[None, :]
    return {"waveform": w, "sample_rate": sr}


def _to_turns(annotation) -> list[Turn]:
    turns = [Turn(to_ms(seg.start), to_ms(seg.end), str(label))
             for seg, _, label in annotation.itertracks(yield_label=True)]
    return sorted(t for t in turns if t.end_ms > t.start_ms)


def run_diarization(out_dir, cfg: dict, pipeline=None, session=None, hf_token: str | None = None) -> dict:
    out_dir = Path(out_dir)
    d = cfg["diar"]
    wav = out_dir / "audio" / "mixture_16k.wav"
    if not wav.exists():
        raise DiarizeError(f"input missing: {wav}")

    token, signature = None, None
    device = resolve_device(cfg.get("device", "auto"))
    if pipeline is None:
        token = hf_token or os.environ.get("HF_TOKEN")
        if not token:
            raise DiarizeError("HF_TOKEN is not set (Colab Secrets) -- cannot load the diarization model")
        try:
            pipeline, signature = _load_pipeline(d["pipeline"], token, device)
        except Exception as e:  # noqa: BLE001
            raise DiarizeError(f"failed to load {d['pipeline']}: {type(e).__name__}: "
                               f"{_scrub(str(e), token)}") from None
        if session is not None:
            session.count_load("pyannote")

    x, sr = io_audio.read_wav_mono(wav)
    kw = {k: d[k] for k in ("num_speakers", "min_speakers", "max_speakers") if d.get(k) is not None}
    t0 = time.perf_counter()
    out = pipeline(_audio_input(x, sr), **kw)
    seconds = time.perf_counter() - t0

    full_ann = getattr(out, "speaker_diarization", None)
    excl_ann = getattr(out, "exclusive_speaker_diarization", None)
    if full_ann is None:
        raise DiarizeError("pipeline output has no speaker_diarization (pyannote.audio 4.x required)")
    if excl_ann is None:
        raise DiarizeError("pipeline output has no exclusive_speaker_diarization (community-1 required)")
    full, excl = _to_turns(full_ann), _to_turns(excl_ann)

    mapping = relabel_mapping(full + excl)
    full, excl = apply_mapping(full, mapping), apply_mapping(excl, mapping)
    ms = speech_ms_per_speaker(excl)
    flags = ["overlap_gt2_possible"] if max_simultaneous(full) > 2 else []

    write_rttm(out_dir / "diar" / "diarization.rttm", full, uri=out_dir.name)
    write_rttm(out_dir / "diar" / "diarization_exclusive.rttm", excl, uri=out_dir.name)
    try:
        version = metadata.version("pyannote.audio")
    except metadata.PackageNotFoundError:
        version = None
    return {
        "turns": full, "turns_excl": excl,
        "overlaps": overlap_timeline(full, d["min_overlap_ms"]),
        "speakers": [{"speaker_id": s, "speech_ms": ms.get(s, 0)} for s in sorted(mapping.values())],
        "label_mapping": mapping, "flags": flags,
        "backend": {"name": "pyannote.audio", "pipeline": d["pipeline"], "version": version},
        "seconds": seconds, "rtf": seconds / max(len(x) / sr, 1e-6), "device": device,
        "from_pretrained_signature": signature,
    }
