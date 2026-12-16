"""길이 측정 쌍 만들기. 길이 = C1 speech_span_ms (length_def "span").

음성은 메모리에서만 처리하고 저장하지 않습니다(용량). 저장하는 것은 utt_id·텍스트·측정 길이뿐입니다.
"""
from __future__ import annotations

import io
import json
import logging
from math import gcd
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

FLEURS_CONFIG = {"en": "en_us", "ko": "ko_kr"}
SR = 16000


class MeasureStats(dict):
    """언어별 {"kept": n, "excluded_digit": n, "excluded_no_speech": n, "excluded_other": n}."""


def has_digit(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def _to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g)
    return np.ascontiguousarray(x, dtype=np.float32)


def decode_audio_bytes(data: bytes) -> np.ndarray:
    """wav/flac 바이트 -> 16 kHz mono float32."""
    import soundfile as sf
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    return _to_16k(x, sr)


def span_ms_of(wav_16k: np.ndarray, cfg) -> int:
    from ..c1_analysis.mask import speech_span_ms
    return int(speech_span_ms(wav_16k, cfg))


def _new_stats() -> dict:
    return {"kept": 0, "excluded_digit": 0, "excluded_no_speech": 0, "excluded_other": 0}


def measure_fleurs(langs, n: int, cfg, seed: int = 0, stats: dict | None = None):
    """Hugging Face google/fleurs 에서 언어별 n 개 -> [(utt_id, lang, text, duration_ms)].

    streaming + 셔플 버퍼(시드 고정)로 필요한 만큼만 받습니다. test 분할.
    숫자가 든 문장·말소리가 없는 음성은 제외하고 stats[lang] 에 셉니다.
    """
    try:
        from datasets import Audio, load_dataset
    except ImportError as e:
        raise RuntimeError(
            "datasets 패키지가 없음(pip install datasets). 또는 --local DIR 경로를 쓰세요: "
            "DIR/<lang>/*.wav + DIR/<lang>/transcripts.tsv(파일명<TAB>텍스트)") from e
    out = []
    for lang in langs:
        if lang not in FLEURS_CONFIG:
            raise ValueError(f"FLEURS 미지원 언어: {lang!r} (ko/en)")
        st = _new_stats()
        if stats is not None:
            stats[lang] = st
        try:
            ds = load_dataset("google/fleurs", FLEURS_CONFIG[lang], split="test", streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
            ds = ds.shuffle(seed=seed, buffer_size=max(200, n * 4))
            it = iter(ds)
        except Exception as e:  # 스크립트 기반 데이터셋 중단·네트워크 등
            raise RuntimeError(
                f"FLEURS 로드 실패({type(e).__name__}: {e}). 원인: datasets 버전이 스크립트 기반 데이터셋을 "
                f"더 이상 지원하지 않거나 네트워크 문제일 수 있음. --local DIR 경로를 쓰세요.") from e
        got = 0
        for ex in it:
            if got >= n:
                break
            text = (ex.get("raw_transcription") or ex.get("transcription") or "").strip()
            utt_id = f"fleurs_{lang}_{ex.get('id')}"
            if not text:
                st["excluded_other"] += 1
                continue
            if has_digit(text):
                st["excluded_digit"] += 1
                continue
            try:
                audio = ex["audio"]
                data = audio.get("bytes")
                if data is None and audio.get("path"):
                    data = Path(audio["path"]).read_bytes()
                dur = span_ms_of(decode_audio_bytes(data), cfg)
            except Exception as e:
                log.warning("FLEURS %s 측정 실패, 제외: %s: %s", utt_id, type(e).__name__, e)
                st["excluded_other"] += 1
                continue
            if dur <= 0:
                st["excluded_no_speech"] += 1
                continue
            out.append((utt_id, lang, text, dur))
            st["kept"] += 1
            got += 1
    return out


def measure_local(dir_path, langs, cfg, n: int | None = None, seed: int = 0, stats: dict | None = None):
    """DIR/<lang>/*.wav + transcripts.tsv(파일명<TAB>텍스트) -> 측정 쌍. n 이 있으면 시드 고정 무작위 n 개."""
    from ..c1_analysis.audio import load_wav_16k
    root = Path(dir_path)
    out = []
    for lang in langs:
        st = _new_stats()
        if stats is not None:
            stats[lang] = st
        tsv = root / lang / "transcripts.tsv"
        if not tsv.exists():
            raise FileNotFoundError(f"{tsv} 가 없음. 형식: DIR/<lang>/*.wav + DIR/<lang>/transcripts.tsv(파일명<TAB>텍스트)")
        entries = []
        for line in tsv.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                st["excluded_other"] += 1
                continue
            entries.append((parts[0].strip(), parts[1].strip()))
        order = np.random.default_rng(seed).permutation(len(entries))
        got = 0
        for i in order:
            if n is not None and got >= n:
                break
            name, text = entries[i]
            wav = root / lang / (name if name.lower().endswith((".wav", ".flac")) else name + ".wav")
            if not text or not wav.exists():
                st["excluded_other"] += 1
                continue
            if has_digit(text):
                st["excluded_digit"] += 1
                continue
            try:
                dur = span_ms_of(load_wav_16k(wav), cfg)
            except Exception as e:
                log.warning("로컬 %s 측정 실패, 제외: %s: %s", wav.name, type(e).__name__, e)
                st["excluded_other"] += 1
                continue
            if dur <= 0:
                st["excluded_no_speech"] += 1
                continue
            out.append((f"local_{lang}_{wav.stem}", lang, text, dur))
            st["kept"] += 1
            got += 1
    return out


def write_pairs(path, pairs, source: str, length_def: str = "span") -> Path:
    """p0_pairs.jsonl (첫 줄 헤더)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"schema": "pstts.p0_pairs.v1", "length_def": length_def, "source": source},
                        ensure_ascii=False)]
    for utt_id, lang, text, dur in pairs:
        lines.append(json.dumps({"utt_id": utt_id, "lang": lang, "text": text, "duration_ms": int(dur)},
                                ensure_ascii=False))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return p
