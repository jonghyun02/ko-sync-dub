"""S6: per-speaker reference audio (clean, overlap-free, word-aligned, 6-10 s)."""
from pathlib import Path

import numpy as np

from . import io_audio
from .diarize import Turn


def _len(t: Turn) -> int:
    return t.end_ms - t.start_ms


def _overlap_ms(t: Turn, overlaps: list[dict]) -> int:
    return sum(max(0, min(t.end_ms, o["end_ms"]) - max(t.start_ms, o["start_ms"])) for o in overlaps)


def candidate_turns(turns: list[Turn], overlaps: list[dict], min_candidate_ms: int) -> list[Turn]:
    """Turns with zero overlap and length >= min_candidate_ms; longest first, earlier on ties."""
    ok = [t for t in turns if _len(t) >= min_candidate_ms and _overlap_ms(t, overlaps) == 0]
    return sorted(ok, key=lambda t: (-_len(t), t.start_ms))


def snap_to_words(turn: Turn, words: list[dict]) -> Turn | None:
    """Shrink a turn to the words fully inside it, so audio and transcript match exactly."""
    inside = [w for w in words if w["start_ms"] >= turn.start_ms and w["end_ms"] <= turn.end_ms]
    if not inside:
        return None
    return Turn(inside[0]["start_ms"], inside[-1]["end_ms"], turn.speaker)


def _trim(t: Turn, budget: int, words) -> Turn | None:
    if budget <= 0:
        return None
    if words:
        inside = [w for w in words if w["start_ms"] >= t.start_ms and w["end_ms"] <= t.start_ms + budget]
        return Turn(t.start_ms, inside[-1]["end_ms"], t.speaker) if inside else None
    return Turn(t.start_ms, t.start_ms + budget, t.speaker)


def clips_total_ms(clips: list[tuple[int, int]], gap_ms: int) -> int:
    return sum(e - s for s, e in clips) + gap_ms * max(0, len(clips) - 1)


def select_clips(cands: list[Turn], min_ms: int, max_ms: int, gap_ms: int, words=None,
                 min_clip_ms: int = 1500) -> list[tuple[int, int]]:
    """Take candidates in priority order until total >= min_ms, never exceeding max_ms."""
    chosen: list[tuple[int, int]] = []
    total = 0
    for c in cands:
        if total >= min_ms:
            break
        gap = gap_ms if chosen else 0
        budget = max_ms - total - gap
        if _len(c) > budget:
            c = _trim(c, budget, words)
            if c is None or _len(c) < min_clip_ms:
                continue
        chosen.append((c.start_ms, c.end_ms))
        total += gap + _len(c)
    return sorted(chosen)


def plan_speaker_ref(spk_turns: list[Turn], overlaps: list[dict], spk_words: list[dict], rcfg: dict) -> dict:
    flags: list[str] = []
    min_c = rcfg["min_candidate_ms"]

    def prepare(turns):
        cs = candidate_turns(turns, overlaps if not contaminated else [], min_c)
        if spk_words:
            snapped = [snap_to_words(c, spk_words) for c in cs]
            cs = sorted((c for c in snapped if c is not None and _len(c) >= min_c),
                        key=lambda t: (-_len(t), t.start_ms))
        return cs

    contaminated = False
    cands = prepare(spk_turns)
    if not cands:
        contaminated = True
        cands = prepare(spk_turns)
    clips = select_clips(cands, rcfg["min_ms"], rcfg["max_ms"], rcfg["gap_ms"], words=spk_words,
                         min_clip_ms=min_c)
    if not clips:
        return {"clips": [], "flags": ["ref_missing"]}
    if contaminated:
        flags.append("ref_contaminated")
    if clips_total_ms(clips, rcfg["gap_ms"]) < rcfg["min_ms"]:
        flags.append("ref_short")
    return {"clips": clips, "flags": flags}


def build_refs(out_dir, cfg: dict, turns_excl: list[Turn], overlaps: list[dict], words: list[dict],
               speaker_ids: list[str]) -> dict:
    out_dir = Path(out_dir)
    rcfg = cfg["ref"]
    x, sr = io_audio.read_wav_mono(out_dir / "audio" / "enhanced_48k.wav")
    gap = np.zeros(int(rcfg["gap_ms"] * sr / 1000), np.float32)
    res = {}
    for spk in speaker_ids:
        sw = [w for w in words if w.get("speaker_id") == spk]
        plan = plan_speaker_ref([t for t in turns_excl if t.speaker == spk], overlaps, sw, rcfg)
        clips = plan["clips"]
        if not clips:
            res[spk] = {"speaker_id": spk, "ref_wav": None, "ref_text": "", "ref_ms": 0,
                        "flags": plan["flags"], "clips": []}
            continue
        parts = []
        for k, (s, e) in enumerate(clips):
            if k:
                parts.append(gap)
            parts.append(x[int(s * sr / 1000):int(e * sr / 1000)])
        y = np.concatenate(parts)
        rel = f"refs/{spk}.wav"
        io_audio.write_wav(out_dir / rel, y, sr)
        text = " ".join(w["word"].strip() for w in sw
                        if any(w["start_ms"] >= s and w["end_ms"] <= e for s, e in clips))
        res[spk] = {"speaker_id": spk, "ref_wav": rel, "ref_text": text,
                    "ref_ms": int(round(len(y) / sr * 1000)), "flags": plan["flags"], "clips": clips}
    return res
