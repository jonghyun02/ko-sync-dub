"""S4: ASR + word alignment (whisperX) + per-word speaker assignment + sentence segments.

Pure logic (word timing, speaker assignment, segment splitting) is separate from the model
calls so it can be tested without any model. Model failure raises AsrError -- never fake text.
"""
import inspect
import time
from pathlib import Path

from . import io_audio
from .diarize import Turn
from .env import asr_settings, resolve_device
from .units import to_ms

UNK = "SPK_UNK"


class AsrError(RuntimeError):
    pass


# ---------------- word-level helpers ----------------
def word_from_whisperx(w: dict) -> dict:
    s, e = w.get("start"), w.get("end")
    ok = s is not None and e is not None
    return {"word": w["word"], "start_ms": to_ms(s) if ok else None, "end_ms": to_ms(e) if ok else None,
            "score": w.get("score"), "speaker_id": None, "aligned": ok, "overlap_ms": 0}


def interpolate_unaligned(words: list[dict], seg_start_ms, seg_end_ms) -> list[dict]:
    """Fill timeless words between aligned neighbours, proportional to character count."""
    n, i = len(words), 0
    while i < n:
        if words[i]["start_ms"] is not None:
            i += 1
            continue
        j = i
        while j < n and words[j]["start_ms"] is None:
            j += 1
        left = words[i - 1]["end_ms"] if i > 0 else seg_start_ms
        right = words[j]["start_ms"] if j < n else seg_end_ms
        if left is None or right is None:
            raise AsrError("cannot interpolate word times: no aligned neighbour and no segment bounds")
        right = max(right, left)
        weights = [max(1, len(words[k]["word"])) for k in range(i, j)]
        total, acc, prev = sum(weights), 0, left
        for k, wt in zip(range(i, j), weights):
            acc += wt
            nxt = to_ms((left + (right - left) * acc / total) / 1000.0)
            words[k]["start_ms"], words[k]["end_ms"], words[k]["aligned"] = prev, nxt, False
            prev = nxt
        i = j
    return words


def assign_word_speakers(words: list[dict], turns: list[Turn], unk_search_ms: int) -> list[dict]:
    """Speaker with the longest time overlap; else nearest turn within unk_search_ms; else SPK_UNK."""
    for w in words:
        ov: dict[str, int] = {}
        for t in turns:
            o = min(w["end_ms"], t.end_ms) - max(w["start_ms"], t.start_ms)
            if o > 0:
                ov[t.speaker] = ov.get(t.speaker, 0) + o
        if ov:
            w["speaker_id"] = min(ov, key=lambda s: (-ov[s], s))
            continue
        best = None
        for t in turns:
            d = max(0, t.start_ms - w["end_ms"], w["start_ms"] - t.end_ms)
            if d <= unk_search_ms and (best is None or (d, t.speaker) < best):
                best = (d, t.speaker)
        w["speaker_id"] = best[1] if best else UNK
    return words


def _intersect_ms(a0: int, a1: int, spans: list[dict]) -> int:
    return sum(max(0, min(a1, s["end_ms"]) - max(a0, s["start_ms"])) for s in spans)


def annotate_overlap(words: list[dict], overlaps: list[dict]) -> list[dict]:
    for w in words:
        w["overlap_ms"] = _intersect_ms(w["start_ms"], w["end_ms"], overlaps)
    return words


# ---------------- segment building ----------------
def _split_by_speaker(words):
    pieces, cur, known = [], [], None
    for w in words:
        s = w["speaker_id"]
        if s != UNK:
            if known is not None and s != known and cur:
                pieces.append(cur)
                cur = []
            known = s
        cur.append(w)
    if cur:
        pieces.append(cur)
    return pieces


def _ends_sentence(word: str, end_chars: str, closing_chars: str) -> bool:
    return word.strip().rstrip(closing_chars).endswith(tuple(end_chars)) if end_chars else False


def _split_by_gap(words, gap_ms, hard_gap_ms=None, end_chars="", closing_chars=""):
    """쉼이 gap_ms 이상이고 앞 단어가 문장 끝이면 나눕니다. hard_gap_ms 이상이면 부호와 무관하게 나눕니다.
    (문장 중간의 짧은 쉼에서 자르면 번역·TTS 가 문장 조각을 받게 됩니다. 그 쉼은 C1 이 덩어리로 다룹니다.)"""
    pieces, cur = [], [words[0]]
    for prev, w in zip(words, words[1:]):
        gap = w["start_ms"] - prev["end_ms"]
        if hard_gap_ms is None:  # 호환: 문장 부호 규칙 없이 단순 임계값
            cut = gap >= gap_ms
        else:
            cut = gap >= hard_gap_ms or (gap >= gap_ms and _ends_sentence(prev["word"], end_chars, closing_chars))
        if cut:
            pieces.append(cur)
            cur = []
        cur.append(w)
    pieces.append(cur)
    return pieces


def _split_long(words, max_len_ms):
    if len(words) < 2 or words[-1]["end_ms"] - words[0]["start_ms"] <= max_len_ms:
        return [words]
    gaps = [words[k + 1]["start_ms"] - words[k]["end_ms"] for k in range(len(words) - 1)]
    k = max(range(len(gaps)), key=lambda i: (gaps[i], -i))  # largest gap, earliest on ties
    return _split_long(words[:k + 1], max_len_ms) + _split_long(words[k + 1:], max_len_ms)


def _piece_speaker(words) -> str:
    dur: dict[str, int] = {}
    for w in words:
        if w["speaker_id"] != UNK:
            dur[w["speaker_id"]] = dur.get(w["speaker_id"], 0) + max(1, w["end_ms"] - w["start_ms"])
    return min(dur, key=lambda s: (-dur[s], s)) if dur else UNK


def build_segments(sentences: list[dict], cfg: dict, duration_ms: int, overlaps=None,
                   source_audio: str = "audio/enhanced_16k.wav") -> list[dict]:
    """sentences: [{"words": [word dicts with ms times + speaker_id]}]. Returns 01_asr segments."""
    sc = cfg["seg"]
    pieces = []
    for sent in sentences:
        if not sent["words"]:
            continue
        for p in _split_by_speaker(sent["words"]):
            for q in _split_by_gap(p, sc["split_gap_ms"], sc["hard_gap_ms"],
                                   sc["sentence_end_chars"], sc["closing_chars"]):
                pieces.extend(_split_long(q, sc["max_len_ms"]))
    pieces = [p for p in pieces if len(p) >= sc["min_words"]]
    pieces.sort(key=lambda p: p[0]["start_ms"])

    m = sc["margin_ms"]
    starts = [max(0, p[0]["start_ms"] - m) for p in pieces]
    ends = [min(duration_ms, p[-1]["end_ms"] + m) for p in pieces]
    for k in range(len(pieces) - 1):
        gap = pieces[k + 1][0]["start_ms"] - pieces[k][-1]["end_ms"]
        if gap < 2 * m:
            mid = pieces[k][-1]["end_ms"] + max(gap, 0) // 2
            ends[k] = max(mid, pieces[k][-1]["end_ms"])
            starts[k + 1] = min(mid, pieces[k + 1][0]["start_ms"])

    out = []
    for i, p in enumerate(pieces):
        spk = _piece_speaker(p)
        flags = []
        if any(not w["aligned"] for w in p):
            flags.append("unaligned_words")
        if spk == UNK:
            flags.append("speaker_unknown")
        out.append({
            "seg_id": f"s{i + 1:04d}", "speaker_id": spk, "start_ms": starts[i], "end_ms": ends[i],
            "text": " ".join(w["word"].strip() for w in p),
            "overlap_ms": _intersect_ms(starts[i], ends[i], overlaps or []),
            "source_audio": source_audio, "words": p, "flags": flags,
        })
    return out


# ---------------- model calls (whisperX; verified on Colab) ----------------
def _load_whisper(settings: dict, language: str, device: str):
    import whisperx
    sig = str(inspect.signature(whisperx.load_model))
    model = whisperx.load_model(settings["model"], device, compute_type=settings["compute_type"],
                                language=language)
    return model, sig


def _load_align(language: str, device: str):
    import whisperx
    sig = str(inspect.signature(whisperx.load_align_model))
    model_a, metadata = whisperx.load_align_model(language_code=language, device=device)
    return model_a, metadata, sig


def _align(segments, model_a, metadata, audio, device):
    import whisperx
    return whisperx.align(segments, model_a, metadata, audio, device, return_char_alignments=False)


def _transcribe_whisperx(wav_path, cfg: dict, device: str, session=None) -> dict:
    st = asr_settings(cfg["asr"], device)
    lang = cfg["language"]
    x, sr = io_audio.read_wav_mono(wav_path)
    if sr != 16000:
        raise AsrError(f"ASR input must be 16 kHz, got {sr}")
    model, sig_load = _load_whisper(st, lang, device)
    if session is not None:
        session.count_load("whisper")
    t0 = time.perf_counter()
    result = model.transcribe(x, batch_size=st["batch_size"], language=lang)
    t_asr = time.perf_counter() - t0
    model_a, metadata, sig_align = _load_align(lang, device)
    if session is not None:
        session.count_load("whisper_align")
    t0 = time.perf_counter()
    aligned = _align(result["segments"], model_a, metadata, x, device)
    t_align = time.perf_counter() - t0
    try:
        from importlib import metadata as md
        version = md.version("whisperx")
    except Exception:  # noqa: BLE001
        version = None
    return {"segments": aligned["segments"], "meta": {
        "asr": {"name": "whisperx", "model": st["model"], "compute_type": st["compute_type"],
                "version": version},
        "align": {"name": "whisperx.align", "model": str(getattr(metadata, "get", lambda *_: None)("language")
                                                          or lang)},
        "device": device, "batch_size": st["batch_size"], "asr_seconds": t_asr, "align_seconds": t_align,
        "rtf": (t_asr + t_align) / max(len(x) / sr, 1e-6),
        "signatures": {"load_model": sig_load, "load_align_model": sig_align},
    }}


def run_asr(out_dir, cfg: dict, turns_excl: list[Turn], overlaps: list[dict], duration_ms: int,
            session=None, transcriber=None) -> dict:
    out_dir = Path(out_dir)
    wav = out_dir / "audio" / "enhanced_16k.wav"
    if not wav.exists():
        raise AsrError(f"input missing: {wav}")
    device = resolve_device(cfg.get("device", "auto"))
    transcriber = transcriber or _transcribe_whisperx
    try:
        res = transcriber(wav, cfg, device, session)
    except AsrError:
        raise
    except Exception as e:  # noqa: BLE001
        raise AsrError(f"ASR failed: {type(e).__name__}: {e}") from None

    sentences, n_words, n_unaligned = [], 0, 0
    for raw in res["segments"]:
        words = [word_from_whisperx(w) for w in raw.get("words", [])]
        if not words:
            continue
        n_unaligned += sum(1 for w in words if not w["aligned"])
        s0 = to_ms(raw["start"]) if raw.get("start") is not None else None
        e0 = to_ms(raw["end"]) if raw.get("end") is not None else None
        interpolate_unaligned(words, s0, e0)
        assign_word_speakers(words, turns_excl, cfg["asr"]["unk_search_ms"])
        annotate_overlap(words, overlaps)
        n_words += len(words)
        sentences.append({"words": words})
    segments = build_segments(sentences, cfg, duration_ms, overlaps=overlaps)
    return {"segments": segments, "meta": res.get("meta", {}), "device": device,
            "n_words": n_words, "n_unaligned_words": n_unaligned}
