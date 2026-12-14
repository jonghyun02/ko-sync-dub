"""S8: C1 English time-axis analysis.

Pure functions (speech mask, pauses/chunks, G2P units, lip classes, 10 ms class series) are
separated from the only model call (Silero VAD) so they can be tested without any model.
All times are absolute integer ms; the 10 ms grid is anchored at video time 0 (frame f covers
[10 f, 10 f + 10), centre 10 f + 5).
"""
import math
import re
from pathlib import Path

import numpy as np

from . import io_audio

FRAME_MS = 10

# ---------------- speech mask ----------------
def hysteresis(prob: np.ndarray, on: float, off: float) -> np.ndarray:
    out = np.zeros(len(prob), np.int8)
    state = 0
    for i, p in enumerate(prob):
        if p >= on:
            state = 1
        elif p < off:
            state = 0
        out[i] = state
    return out


def speech_mask(vad_prob: np.ndarray, rms_ok: np.ndarray, on: float = 0.5, off: float = 0.35) -> np.ndarray:
    """speech[t] = hysteresis(vad)[t] AND rms_ok[t]."""
    return hysteresis(vad_prob, on, off).astype(bool) & np.asarray(rms_ok, bool)


def vad_to_grid(probs: np.ndarray, hop_ms: float, n_frames: int, frame_ms: int = FRAME_MS) -> np.ndarray:
    """Linearly interpolate model-frame probabilities (centres at hop*(i+0.5)) onto the 10 ms grid."""
    src = hop_ms * (np.arange(len(probs)) + 0.5)
    dst = frame_ms * (np.arange(n_frames) + 0.5)
    return np.interp(dst, src, probs)


def rms_db_frames(x: np.ndarray, sr: int, win_ms: int = 25, frame_ms: int = FRAME_MS) -> np.ndarray:
    """RMS in dB for windows of win_ms centred on each 10 ms grid frame (zero padded at the edges)."""
    hop = sr * frame_ms // 1000
    win = sr * win_ms // 1000
    n_frames = math.ceil(len(x) / hop)
    pad = win
    cs = np.concatenate([[0.0], np.cumsum(np.pad(x.astype(np.float64), (pad, pad)) ** 2)])
    centres = np.arange(n_frames) * hop + hop // 2 + pad
    a, b = centres - win // 2, centres - win // 2 + win
    return 10.0 * np.log10((cs[b] - cs[a]) / win + 1e-12)


def speaker_floor_db(rms_db: np.ndarray, frame_mask: np.ndarray, percentile: float) -> float:
    return float(np.percentile(rms_db[frame_mask], percentile))


def rms_ok_mask(rms_db: np.ndarray, floor_db: float, margin_db: float) -> np.ndarray:
    return rms_db >= floor_db + margin_db


# ---------------- pauses and chunks ----------------
def _frames_in(start_ms: int, end_ms: int, frame_ms: int = FRAME_MS) -> range:
    """Frames whose centre lies in [start_ms, end_ms)."""
    h = frame_ms / 2
    return range(math.ceil((start_ms - h) / frame_ms), math.ceil((end_ms - h) / frame_ms))


def find_pauses_and_chunks(words: list[dict], speech: np.ndarray, min_pause_ms: int,
                           nonspeech_ratio: float, frame_ms: int = FRAME_MS) -> dict:
    pauses, chunks, cur = [], [], [words[0]]
    for prev, w in zip(words, words[1:]):
        gap = w["start_ms"] - prev["end_ms"]
        if gap >= min_pause_ms:
            fr = _frames_in(prev["end_ms"], w["start_ms"], frame_ms)
            nonspeech = sum(1 for f in fr if not (0 <= f < len(speech) and speech[f]))
            ratio = nonspeech / len(fr) if len(fr) else 0.0
            if ratio >= nonspeech_ratio:
                pauses.append({"start_ms": int(prev["end_ms"]), "end_ms": int(w["start_ms"]),
                               "dur_ms": int(gap), "nonspeech_ratio": round(ratio, 3)})
                chunks.append(cur)
                cur = []
        cur.append(w)
    chunks.append(cur)
    out_chunks = []
    for i, c in enumerate(chunks):
        after = pauses[i]["dur_ms"] if i < len(pauses) else 0
        out_chunks.append({"words": c, "start_ms": int(c[0]["start_ms"]), "end_ms": int(c[-1]["end_ms"]),
                           "target_ms": int(c[-1]["end_ms"] - c[0]["start_ms"]), "pause_after_ms": int(after)})
    k = int(words[-1]["end_ms"] - words[0]["start_ms"])
    return {"pauses": pauses, "chunks": out_chunks, "K_ms": k, "K_prime_ms": k - sum(p["dur_ms"] for p in pauses)}


# ---------------- text normalisation + G2P ----------------
ARPA_VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
ARPA_CONS = {"B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH",
             "T", "TH", "V", "W", "Y", "Z", "ZH"}
LABIAL = {"P", "B", "M"}
# ARPAbet -> IPA symbols (symbols only; articulatory coordinates are computed by PanPhon at run time)
ARPA_IPA = {"AA": ("ɑ",), "AE": ("æ",), "AH": ("ʌ",), "AO": ("ɔ",), "EH": ("ɛ",), "ER": ("ɜ",),
            "IH": ("ɪ",), "IY": ("i",), "UH": ("ʊ",), "UW": ("u",),
            "AW": ("a", "ʊ"), "AY": ("a", "ɪ"), "EY": ("e", "ɪ"), "OW": ("o", "ʊ"), "OY": ("ɔ", "ɪ")}

_state: dict = {}
_cache: dict = {}


def _g2p():
    if "g2p" not in _state:
        from g2p_en import G2p
        _state["g2p"] = G2p()
    return _state["g2p"]


def _inflect():
    if "inflect" not in _state:
        import inflect
        _state["inflect"] = inflect.engine()
    return _state["inflect"]


def normalize_word(raw: str) -> str:
    """Spoken form for G2P: numbers -> words, $ -> dollars, edge punctuation removed."""
    w = raw.strip()
    dollars = "$" in w and re.search(r"\d", w) is not None
    w = re.sub(r"\d[\d,]*(?:\.\d+)?",
               lambda m: " " + _inflect().number_to_words(m.group(0).replace(",", "")) + " ", w)
    w = w.replace("%", " percent ").replace("$", " ")
    w = re.sub(r"[^A-Za-z'\- ]", " ", w)
    w = re.sub(r"^[\s'\-]+|[\s'\-]+$", "", re.sub(r"\s+", " ", w))  # keep inner apostrophes/hyphens
    return w + (" dollars" if dollars else "")


def g2p_phones(word: str) -> list[str]:
    """ARPAbet phones with stress digits on vowels (e.g. ['M','AE1','P'])."""
    if word in _cache:
        return _cache[word]
    norm = normalize_word(word)
    phones = [t for t in _g2p()(norm) if re.sub(r"\d", "", t) in (ARPA_VOWELS | ARPA_CONS)] if norm else []
    _cache[word] = phones
    return phones


def count_units(word: str) -> tuple[int, int]:
    """(syllables, phonemes): syllables = vowel phones (those carrying a stress digit)."""
    ph = g2p_phones(word)
    return sum(1 for p in ph if p[-1].isdigit()), len(ph)


# ---------------- PanPhon vowel coordinates + lip classes ----------------
def ipa_coords(ipa: str) -> tuple[int, int]:
    """(o, r): o = 0 if high, 2 if low, else 1; r = 1 if rounded else 0. Computed from PanPhon features."""
    if "ft" not in _state:
        import panphon
        _state["ft"] = panphon.FeatureTable()
    seg = _state["ft"].fts(ipa)
    try:
        hi, lo, rnd = seg["hi"], seg["lo"], seg["round"]
    except (KeyError, TypeError):
        raise ValueError(f"PanPhon gives no vowel features for IPA segment {ipa!r}") from None
    o = 0 if hi == 1 else (2 if lo == 1 else 1)
    return o, 1 if rnd == 1 else 0


def word_phone_intervals(word: str, start_ms: int, end_ms: int, c1cfg: dict) -> list[dict]:
    """Distribute the word duration over its phones (vowel weight : consonant weight), then expand
    diphthongs into two halves."""
    phones = g2p_phones(word)
    if not phones:
        return [{"start_ms": start_ms, "end_ms": end_ms, "cls": "N", "o": None, "r": None, "phone": None}]
    wts = [c1cfg["vowel_weight"] if p[-1].isdigit() else c1cfg["consonant_weight"] for p in phones]
    total, acc, bounds = sum(wts), 0, [start_ms]
    for wt in wts:
        acc += wt
        bounds.append(int(math.floor(start_ms + (end_ms - start_ms) * acc / total + 0.5)))
    out = []
    for p, a, b in zip(phones, bounds, bounds[1:]):
        base = re.sub(r"\d", "", p)
        if base in ARPA_VOWELS:
            parts = ARPA_IPA[base]
            cuts = [a, b] if len(parts) == 1 else [a, a + (b - a) // 2, b]
            for ipa, s, e in zip(parts, cuts, cuts[1:]):
                o, r = ipa_coords(ipa)
                out.append({"start_ms": s, "end_ms": e, "cls": "V", "o": o, "r": r, "phone": base})
        else:
            out.append({"start_ms": a, "end_ms": b, "cls": "B" if base in LABIAL else "N",
                        "o": None, "r": None, "phone": base})
    return out


def frames_rle(seg_start: int, seg_end: int, intervals: list[dict]) -> list[dict]:
    """10 ms class series over [seg_start, seg_end), run-length encoded, gap- and overlap-free."""
    ivs = sorted(intervals, key=lambda i: i["start_ms"])
    f0, f1 = seg_start // FRAME_MS, math.ceil(seg_end / FRAME_MS)
    runs, j = [], 0
    for f in range(f0, f1):
        centre = f * FRAME_MS + FRAME_MS // 2
        while j < len(ivs) and ivs[j]["end_ms"] <= centre:
            j += 1
        if j < len(ivs) and ivs[j]["start_ms"] <= centre:
            iv = ivs[j]
            key = (iv["cls"], iv["o"], iv["r"], iv["phone"])
        else:
            key = ("S", None, None, None)
        if runs and runs[-1][0] == key:
            runs[-1][2] = f
        else:
            runs.append([key, f, f])
    out = []
    for (cls, o, r, ph), fa, fb in runs:
        out.append({"start_ms": max(seg_start, fa * FRAME_MS), "end_ms": min(seg_end, (fb + 1) * FRAME_MS),
                    "cls": cls, "o": o, "r": r, "phone": ph})
    return out


# ---------------- per-segment analysis ----------------
def analyze_segment(seg: dict, speech: np.ndarray, cfg: dict) -> dict:
    c = cfg["c1"]
    words = seg["words"]
    r = find_pauses_and_chunks(words, speech, c["min_pause_ms"], c["pause_nonspeech_ratio"])
    chunks, flags = [], []
    for i, ch in enumerate(r["chunks"]):
        syll = phon = 0
        for w in ch["words"]:
            s, p = count_units(w["word"])
            syll, phon = syll + s, phon + p
        rate = syll / max(ch["target_ms"], 1) * 1000.0
        if rate > c["max_syll_rate"]:
            flags.append("implausible_rate")
        out = {"chunk_id": i, "start_ms": ch["start_ms"], "end_ms": ch["end_ms"], "target_ms": ch["target_ms"],
               "pause_after_ms": ch["pause_after_ms"], "words": [w["word"] for w in ch["words"]],
               "en_syll": int(syll), "en_phon": int(phon), "syll_rate": round(rate, 2)}
        if any(re.search(r"[\d$%]", w["word"]) for w in ch["words"]):
            out["normalized_text"] = " ".join(normalize_word(w["word"]) for w in ch["words"])
        chunks.append(out)
    ivs = []
    for w in words:
        ivs += word_phone_intervals(w["word"], int(w["start_ms"]), int(w["end_ms"]), c)
    span0, span1 = int(words[0]["start_ms"]), int(words[-1]["end_ms"])
    return {"seg_id": seg["seg_id"], "speaker_id": seg["speaker_id"],
            "start_ms": int(seg["start_ms"]), "end_ms": int(seg["end_ms"]),
            "span_start_ms": span0, "span_end_ms": span1,
            "lead_rel_ms": span0 - int(seg["start_ms"]), "trail_rel_ms": int(seg["end_ms"]) - span1,
            "K_ms": r["K_ms"], "K_prime_ms": r["K_prime_ms"], "pauses": r["pauses"], "chunks": chunks,
            "frames_rle": frames_rle(int(seg["start_ms"]), int(seg["end_ms"]), ivs),
            "flags": sorted(set(flags))}


# ---------------- model call: Silero VAD ----------------
def silero_vad_probs(x: np.ndarray, sr: int = 16000) -> tuple[np.ndarray, float]:
    """Speech probability per 512-sample window (32 ms at 16 kHz). Verified on Colab only."""
    import torch
    from silero_vad import load_silero_vad
    if sr != 16000:
        raise ValueError("Silero VAD path expects 16 kHz audio")
    model = load_silero_vad()
    win = 512
    padded = np.pad(x, (0, (-len(x)) % win))
    probs = []
    with torch.no_grad():
        for i in range(0, len(padded), win):
            probs.append(float(model(torch.from_numpy(padded[i:i + win]), sr).item()))
    return np.array(probs), win * 1000.0 / sr


def run_c1(out_dir, cfg: dict, segments: list[dict], session=None, vad_provider=None) -> dict:
    out_dir = Path(out_dir)
    c = cfg["c1"]
    if vad_provider is None:
        vad_provider = silero_vad_probs
        if session is not None:
            session.count_load("silero")
    cache = {}
    for src in sorted({s["source_audio"] for s in segments}):
        x, sr = io_audio.read_wav_mono(out_dir / src)
        n = math.ceil(len(x) / (sr * FRAME_MS // 1000))
        probs, hop = vad_provider(x)
        cache[src] = {"vad": vad_to_grid(probs, hop, n, FRAME_MS), "rms": rms_db_frames(x, sr, c["rms_win_ms"]),
                      "n": n}
    speech = {}
    for (src, spk) in sorted({(s["source_audio"], s["speaker_id"]) for s in segments}):
        d = cache[src]
        mask = np.zeros(d["n"], bool)
        for s in segments:
            if s["source_audio"] == src and s["speaker_id"] == spk:
                mask[max(0, s["start_ms"] // FRAME_MS): math.ceil(s["end_ms"] / FRAME_MS)] = True
        floor = speaker_floor_db(d["rms"], mask, c["rms_floor_percentile"])
        speech[(src, spk)] = speech_mask(d["vad"], rms_ok_mask(d["rms"], floor, c["rms_margin_db"]),
                                         c["vad_on"], c["vad_off"])
    analyses = [analyze_segment(s, speech[(s["source_audio"], s["speaker_id"])], cfg) for s in segments]
    return {"segments": analyses}


def to_analysis_doc(res: dict) -> dict:
    return {"schema": "pstts.03_analysis.v2", "frame_ms": FRAME_MS, "vad_backend": "silero_and_rms",
            "align_method": "wav2vec2_word+g2p_weighted", "g2p_backend": "g2p_en",
            "segments": res["segments"]}
