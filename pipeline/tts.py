"""TTS 단계: MOSS-TTS 4B(MOSS-TTS-Local-Transformer-v1.5)로 원본 화자 목소리를 복제해 한국어 대사를 합성합니다.

conda 환경 moss(torch 2.9.1 cu128, transformers 5.0.0)의 파이썬으로 따로 실행합니다. 서버 쪽 실행기(worker)가
띄우고, 진행은 <out>/progress.json 으로 알립니다.


<실행 방법 정리>
    <MOSS 파이썬> -X utf8 pipeline/tts.py --work <작업>/work --vocals 목소리.wav --ref 참고.wav \
        [--model 모델 폴더|HF id] [--codec 코덱 폴더|HF id] [--ref-strategy speaker_first|segment_first]


<처리 순서 정리>
12GB 카드에 언어 모델(bf16 약 7.8GiB)과 소리 코덱(bf16)을 같이 올리지 않도록 세 번에 나눕니다.
  1) 코덱만 GPU: 화자 대표 참고 음성(최대 10초 최적 발화 구간, speaker_first 기본) 또는 문장 구간 참고 음성을
     코드로 바꿔 둡니다(SHA-256 중복 인코딩 방지).
  2) 언어 모델만 GPU: 화자별 결정적 시드와 안정화된 샘플링(기본 temp=1.4), 자연 발화 가드(auto_duration_guard)가
     적용된 네이티브 길이 토큰(12.5 Hz)으로 한국어 대사를 생성합니다.
  3) 코덱만 GPU: 생성 코드를 16비트 PCM WAV 로 되돌리고 줄마다 결과 기록(result.json)을 원자적으로 갱신합니다.


<캐시 정리>
캐시(work/s4_moss)는 원본 목소리·참고 음성·모델·코덱 지문(source.json)이 바뀌면 통째로 비웁니다.
"""

from __future__ import annotations

import sys
from pathlib import Path

# 스크립트로 실행하면 pipeline/ 가 sys.path 맨 앞에 들어가 그 안 파일 이름이 다른 패키지를 가릴 수 있어서,
# 어떤 것도 부르기 전에 그 자리를 저장소 루트로 바꿉니다(pipeline 패키지로만 부름).
_REPO = str(Path(__file__).resolve().parents[1])
if sys.path and Path(sys.path[0] or ".").resolve() == Path(__file__).resolve().parent:
    sys.path[0] = _REPO
elif _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import pickle  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
import traceback  # noqa: E402
import wave  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from pipeline.audio_utils import (  # noqa: E402
    MAX_REF_AUDIO_DURATION_SEC,
    MAX_REF_HARD_DURATION_SEC,
    MIN_REF_DURATION_SEC,
    MIN_REF_SPEECH_RMS,
    MOSS_AUDIO_FRAME_RATE,
    analyze_wav_speech_metrics,
    compute_speaker_seed,
    find_best_subwindow,
    is_valid_wav_file,
    resolve_target_tokens,
    slice_pcm16_wav,
    slice_wav_file_to_bytes,
)
from pipeline.config import (  # noqa: E402
    MIX_OUTPUT_SAMPLE_RATE,
    MOSS_DEFAULT_REF_STRATEGY,
    MOSS_DEFAULT_REPETITION_PENALTY,
    MOSS_DEFAULT_TEMPERATURE,
    MOSS_DEFAULT_TOP_K,
    MOSS_DEFAULT_TOP_P,
)
from pipeline.utils import configure_windows_console, estimate_snr_db, moss_source_key  # noqa: E402

ENGINE = "MOSS-TTS-Local-Transformer-v1.5"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FRAME_HZ = MOSS_AUDIO_FRAME_RATE
MIN_SEGMENT_REF_DURATION_SEC = 3.0
TARGET_SPEAKER_REF_DURATION_SEC = 8.0

LANG_MAP: dict[str, str] = {
    "ko": "Korean",
    "en": "English",
    "ja": "Japanese",
    "zh": "Chinese",
    "yue": "Cantonese",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "ar": "Arabic",
    "hi": "Hindi",
    "vi": "Vietnamese",
    "th": "Thai",
}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _tmp(path: Path) -> Path:
    return path.with_name(f"{path.name}.{os.getpid()}.tmp")


def _replace(tmp: Path, path: Path) -> None:
    """Windows 에서는 서버가 파일을 읽는 순간 os.replace 가 PermissionError 를 내므로 잠깐씩 다시 시도합니다."""
    for _ in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, path)


def write_json_atomic(path: Path, data: Any) -> None:
    tmp = _tmp(path)
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        _replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_json(path: Path) -> dict[str, Any]:
    for _ in range(10):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except FileNotFoundError:
            return {}
        except (json.JSONDecodeError, PermissionError, UnicodeDecodeError):
            time.sleep(0.05)
    return {}


def save_pt(obj: Any, path: Path) -> None:
    tmp = _tmp(path)
    try:
        torch.save(obj, tmp)
        _replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_pt(path: Path) -> Any:
    """캐시 읽기. 윈도 일시 잠금(PermissionError)은 재시도하고, 실제 깨진 파일만 지웁니다."""
    corrupt_exc = (EOFError, RuntimeError, pickle.UnpicklingError, zipfile.BadZipFile, ValueError)
    for attempt in range(10):
        try:
            try:
                return torch.load(path, map_location="cpu", weights_only=True)
            except TypeError:
                return torch.load(path, map_location="cpu")
        except FileNotFoundError:
            return None
        except PermissionError:
            if attempt < 9:
                time.sleep(0.05)
                continue
            return None
        except corrupt_exc as e:
            log(f"  깨진 캐시 지움: {path.name} ({type(e).__name__})")
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return None
    return None


def write_wav_atomic(path: Path, y: np.ndarray, sr: int) -> None:
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.wav")
    try:
        clipped = np.clip(np.asarray(y, dtype=np.float32), -1.0, 1.0)
        sf.write(str(tmp), clipped, sr, subtype="PCM_16")
        _replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class Progress:
    """실행기가 읽는 진행 파일. 세 단계(참고 코드, 생성, 복원)를 0~1 로 합칩니다. 쓰기 실패가 합성을 멈추지 않게 합니다."""

    WEIGHT = {"encode": (0.0, 0.2), "generate": (0.2, 0.9), "decode": (0.9, 1.0)}

    def __init__(self, path: Path) -> None:
        self.path = path

    def update(self, phase: str, done: int, total: int) -> None:
        a, b = self.WEIGHT[phase]
        frac = a + (b - a) * (done / total if total else 1.0)
        try:
            write_json_atomic(self.path, {"phase": phase, "done": done, "total": total, "fraction": round(frac, 4)})
        except OSError:
            pass


class Record:
    """out_dir/result.json: 줄마다 {segment_id, path, gen, text, start_sec, end_sec, duration_sec, ...}. 줄마다 바로 씁니다."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows = {int(r["segment_id"]): r for r in read_json(path).get("lines") or []}

    def drop(self, sid: int) -> None:
        if self.rows.pop(sid, None) is not None:
            self.save()

    def put(self, row: dict[str, Any]) -> None:
        self.rows[int(row["segment_id"])] = row
        self.save()

    def only(self, ids: set[int]) -> None:
        self.rows = {k: v for k, v in self.rows.items() if k in ids}
        self.save()

    def save(self) -> None:
        write_json_atomic(self.path, {"engine": ENGINE, "lines": [self.rows[k] for k in sorted(self.rows)]})


def to_mono(y: np.ndarray) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            return arr.mean(axis=0)
        return arr.mean(axis=1)
    return arr.reshape(-1)


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _sha(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def check_source(cache: Path, vocals: Path, ref: Path, model: str, codec: str) -> str:
    """원본 목소리·참고 음성·모델·코덱 지문. 바뀌었으면(분리를 다시 돌림 등) 캐시를 통째로 비웁니다.
    지문은 생성 캐시 이름에도 들어가서, 결과 기록에 남은 옛 소리도 다시 만들게 됩니다."""
    key = moss_source_key(vocals, ref, model, codec)
    if read_json(cache / "source.json").get("key") == key:
        return key
    stale = [p for p in cache.iterdir() if p.is_file()]
    for p in stale:
        p.unlink(missing_ok=True)
    if stale:
        log(f"원본 소리·모델이 바뀌어 캐시 {len(stale)}개를 비움")
    write_json_atomic(cache / "source.json", {"key": key})
    return key


def ref_name(seg: dict[str, Any], ref_strategy: str = MOSS_DEFAULT_REF_STRATEGY) -> str:
    spk = str(seg.get("speaker_id") or "SPEAKER_00").strip() or "SPEAKER_00"
    h = _sha([round(float(seg["start_sec"]), 3), round(float(seg["end_sec"]), 3), spk, ref_strategy])[:8]
    return f"ref_{int(seg['segment_id']):04d}_{h}.pt"


def target_tokens(
    seg: dict[str, Any],
    use_duration: bool,
    *,
    auto_duration_guard: bool = True,
    language: str = "ko",
) -> int | None:
    if not use_duration:
        return None
    slot_dur = seg.get("allowed_duration_sec")
    if slot_dur is None:
        slot_dur = max(0.0, float(seg.get("end_sec", 0.0)) - float(seg.get("start_sec", 0.0)))
    return resolve_target_tokens(
        str(seg.get("translated_ko") or ""),
        target_tokens=seg.get("target_tokens"),
        target_duration_sec=float(slot_dur),
        language=language,
        auto_duration_guard=auto_duration_guard,
    )


def gen_name(
    seg: dict[str, Any],
    target: int | None,
    seed: int | None,
    source: str,
    *,
    ref_strategy: str = MOSS_DEFAULT_REF_STRATEGY,
    ref_sha: str | None = None,
    temperature: float = MOSS_DEFAULT_TEMPERATURE,
    top_p: float = MOSS_DEFAULT_TOP_P,
    top_k: int = MOSS_DEFAULT_TOP_K,
    repetition_penalty: float = MOSS_DEFAULT_REPETITION_PENALTY,
    language: str = "ko",
) -> str:
    """생성 캐시 이름: 대사·길이·시드·참고 음성·샘플링 설정이 같을 때만 예전 생성을 다시 씁니다."""
    items: list[Any] = [
        seg.get("translated_ko", ""),
        target,
        seed,
        ref_name(seg, ref_strategy),
        source,
        round(float(temperature), 3),
        round(float(top_p), 3),
        int(top_k),
        round(float(repetition_penalty), 3),
        language,
    ]
    if ref_sha:
        items.append(ref_sha)
    h = _sha(items)
    return f"gen_{int(seg['segment_id']):04d}_{h}.pt"


def _ensure_mono_pcm16_wav(src_path: Path, out_wav: Path, target_sr: int = MIX_OUTPUT_SAMPLE_RATE) -> Path:
    """참고 음성 분석/추출을 위해 입력 WAV 를 16비트 모노 PCM WAV(가능하면 48kHz)로 준비합니다."""
    if is_valid_wav_file(out_wav):
        return out_wav
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_wav.with_name(f"{out_wav.stem}.{os.getpid()}.tmp.wav")
    ffmpeg_bin = shutil.which("ffmpeg")
    try:
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin, "-nostdin", "-y", "-i", str(src_path),
                "-vn", "-acodec", "pcm_s16le", "-ar", str(target_sr), "-ac", "1",
                str(tmp_wav),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
            if proc.returncode == 0 and is_valid_wav_file(tmp_wav):
                _replace(tmp_wav, out_wav)
                return out_wav
            tmp_wav.unlink(missing_ok=True)

        # FFmpeg 미설치/실패 시 soundfile 기반 모노 PCM16 폴백(오프라인 테스트 호환)
        data, sr = sf.read(str(src_path), dtype="float32")
        mono = np.clip(to_mono(data), -1.0, 1.0)
        sf.write(str(tmp_wav), mono, int(sr), subtype="PCM_16")
        _replace(tmp_wav, out_wav)
        return out_wav
    except BaseException:
        tmp_wav.unlink(missing_ok=True)
        raise


def _concat_pcm16_windows(wav_path: Path, windows: list[tuple[float, float]]) -> bytes | None:
    """짧은 세그먼트 구간 여러 개를 150ms 무음 간격으로 이어 하나의 모노 PCM16 WAV 바이트로 만듭니다."""
    valid = [(s, e) for s, e in windows if e - s > 0.05]
    if not valid:
        return None
    if len(valid) == 1:
        return slice_wav_file_to_bytes(wav_path, valid[0][0], valid[0][1])

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        total = wf.getnframes()
        gap_frames = b"\x00" * (int(round(0.15 * sr)) * ch * sw)
        chunks: list[bytes] = []
        for idx, (s, e) in enumerate(valid):
            s_idx = max(0, min(total, int(round(max(0.0, s) * sr))))
            e_idx = max(s_idx, min(total, int(round(e * sr))))
            if e_idx <= s_idx:
                continue
            wf.setpos(s_idx)
            raw = wf.readframes(e_idx - s_idx)
            if not raw:
                continue
            if chunks:
                chunks.append(gap_frames)
            chunks.append(raw)
    if not chunks:
        return None
    buf = io.BytesIO()
    with wave.open(buf, "wb") as owf:
        owf.setnchannels(ch)
        owf.setsampwidth(sw)
        owf.setframerate(sr)
        for chunk in chunks:
            owf.writeframes(chunk)
    return buf.getvalue()


def extract_segment_vocal_slice(vocals_pcm_wav: Path, start_sec: float, end_sec: float) -> bytes | None:
    """단일 문장 구간에서 3초 이상(최대 10초 최적 구간) 명료한 참고 음성을 자릅니다."""
    dur = max(0.0, float(end_sec) - float(start_sec))
    if dur < MIN_SEGMENT_REF_DURATION_SEC or not vocals_pcm_wav.is_file():
        return None
    win_s, win_e = float(start_sec), float(end_sec)
    if dur > MAX_REF_AUDIO_DURATION_SEC:
        win_s, win_e = find_best_subwindow(vocals_pcm_wav, win_s, win_e, MAX_REF_AUDIO_DURATION_SEC)
    raw = slice_wav_file_to_bytes(vocals_pcm_wav, win_s, win_e)
    rms, _, _, out_dur = analyze_wav_speech_metrics(raw)
    if out_dur < MIN_SEGMENT_REF_DURATION_SEC or rms < MIN_REF_SPEECH_RMS:
        return None
    return raw


def extract_speaker_references_from_vocals(
    vocals_wav: Path,
    segs: list[dict[str, Any]],
    cache: Path,
) -> tuple[Path, dict[str, bytes]]:
    """화자별로 가장 깨끗하고 일관된 대표 참고 음성(<=10초, 목표 8초)을 추출합니다."""
    vocals_pcm = _ensure_mono_pcm16_wav(vocals_wav, cache / "vocals_48k.wav")

    by_speaker: dict[str, list[dict[str, Any]]] = {}
    for seg in segs:
        spk = str(seg.get("speaker_id") or "SPEAKER_00").strip() or "SPEAKER_00"
        by_speaker.setdefault(spk, []).append(seg)

    speaker_refs: dict[str, bytes] = {}
    for spk_id, spk_segs in by_speaker.items():
        scored: list[tuple[dict[str, Any], float, float, float]] = []
        for seg in spk_segs:
            start_s, end_s = float(seg["start_sec"]), float(seg["end_sec"])
            dur = max(0.0, end_s - start_s)
            if dur < 0.4:
                continue
            rms, active_ratio, _, _ = analyze_wav_speech_metrics(vocals_pcm, start_s, end_s)
            if rms < MIN_REF_SPEECH_RMS:
                continue
            scored.append((seg, dur, rms, active_ratio))
        if not scored:
            continue

        ref_bytes: bytes | None = None
        long_cands = [item for item in scored if item[1] >= 4.0]
        if long_cands:
            long_cands.sort(
                key=lambda item: (
                    1 if 5.0 <= item[1] <= MAX_REF_AUDIO_DURATION_SEC else 0,
                    item[3] * min(item[1], TARGET_SPEAKER_REF_DURATION_SEC),
                    item[2],
                ),
                reverse=True,
            )
            win_seg, win_dur, _, _ = long_cands[0]
            ws, we = float(win_seg["start_sec"]), float(win_seg["end_sec"])
            if win_dur > MAX_REF_AUDIO_DURATION_SEC:
                ws, we = find_best_subwindow(vocals_pcm, ws, we, TARGET_SPEAKER_REF_DURATION_SEC)
            ref_bytes = slice_wav_file_to_bytes(vocals_pcm, ws, we)
        else:
            scored.sort(key=lambda item: (item[3] * min(item[1], 4.0), item[2], item[1]), reverse=True)
            chosen: list[tuple[float, float]] = []
            total_dur = 0.0
            for seg, dur, _, _ in scored:
                gap_cost = 0.15 if chosen else 0.0
                if chosen and total_dur + gap_cost + dur > MAX_REF_AUDIO_DURATION_SEC:
                    continue
                chosen.append((float(seg["start_sec"]), float(seg["end_sec"])))
                total_dur += gap_cost + dur
                if total_dur >= TARGET_SPEAKER_REF_DURATION_SEC:
                    break
            chosen.sort(key=lambda w: w[0])
            if len(chosen) == 1:
                if (chosen[0][1] - chosen[0][0]) >= 0.8:
                    ref_bytes = slice_wav_file_to_bytes(vocals_pcm, chosen[0][0], chosen[0][1])
            elif len(chosen) >= 2:
                ref_bytes = _concat_pcm16_windows(vocals_pcm, chosen)

        if ref_bytes is not None:
            out_rms, _, _, out_dur = analyze_wav_speech_metrics(ref_bytes)
            if out_dur >= 0.4 and out_rms >= MIN_REF_SPEECH_RMS:
                speaker_refs[spk_id] = ref_bytes

    return vocals_pcm, speaker_refs


def _prepare_global_ref_bytes(ref_wav: Path, cache: Path, vocals_pcm: Path | None = None) -> bytes:
    """전역 참고 음성(--ref)을 16비트 모노 PCM WAV(<=10초 최적 구간)로 정규화합니다.
    --ref 가 너무 짧거나 무음이면 vocals_pcm 의 최적 발화 구간으로 폴백합니다."""
    raw = b""
    dur = 0.0
    rms = 0.0
    if ref_wav.is_file():
        try:
            ref_pcm = _ensure_mono_pcm16_wav(ref_wav, cache / "ref_global_48k.wav")
            raw = ref_pcm.read_bytes()
            rms, _, _, dur = analyze_wav_speech_metrics(raw)
        except Exception:  # noqa: BLE001
            raw, dur, rms = b"", 0.0, 0.0
    if (dur < MIN_REF_DURATION_SEC or rms < MIN_REF_SPEECH_RMS) and vocals_pcm is not None and vocals_pcm.is_file():
        _, _, _, v_dur = analyze_wav_speech_metrics(vocals_pcm)
        if v_dur >= MIN_REF_DURATION_SEC:
            ws, we = find_best_subwindow(vocals_pcm, 0.0, v_dur, min(MAX_REF_AUDIO_DURATION_SEC, v_dur))
            cand = slice_wav_file_to_bytes(vocals_pcm, ws, we)
            c_rms, _, _, c_dur = analyze_wav_speech_metrics(cand)
            if c_dur >= MIN_REF_DURATION_SEC and c_rms >= MIN_REF_SPEECH_RMS:
                raw, dur, rms = cand, c_dur, c_rms
    if dur > MAX_REF_AUDIO_DURATION_SEC:
        ws, we = find_best_subwindow(raw, 0.0, dur, MAX_REF_AUDIO_DURATION_SEC)
        raw = slice_pcm16_wav(raw, ws, we)
        rms, _, _, dur = analyze_wav_speech_metrics(raw)
    if not raw or dur < MIN_REF_DURATION_SEC or rms < MIN_REF_SPEECH_RMS:
        raise RuntimeError(
            f"사용 가능한 전역 참고 음성이 없습니다(--ref={ref_wav.name}, 길이={dur:.2f}초, RMS={rms:.5f})."
        )
    return raw


def _wav_bytes_to_mono_tensor(wav_bytes: bytes) -> tuple[torch.Tensor, int]:
    """WAV 바이트를 검증하고 MOSS encode_audios_from_wav 용 1D float32 텐서와 샘플레이트로 반환."""
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    mono = to_mono(data)
    if mono.size == 0 or not np.isfinite(mono).all():
        raise ValueError("참고 오디오가 비어 있거나 NaN/Inf 샘플을 포함합니다.")
    sr_int = int(sr)
    if sr_int < 8000:
        raise ValueError(f"참고 오디오 샘플레이트가 너무 낮습니다: {sr_int}Hz")
    dur = mono.shape[0] / float(sr_int)
    if dur < MIN_REF_DURATION_SEC or dur > MAX_REF_HARD_DURATION_SEC:
        raise ValueError(f"참고 오디오 길이가 허용 범위(0.2~30초)를 벗어났습니다: {dur:.2f}초")
    if dur > MAX_REF_AUDIO_DURATION_SEC:
        mono = mono[: int(round(MAX_REF_AUDIO_DURATION_SEC * sr_int))]
    return torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32)), sr_int


def _resolve_hf_codec(codec: str) -> str:
    """DUBAPP_MOSS_CODEC_REVISION 이 지정된 HF 코덱 repo 를 로컬 스냅샷 경로로 해석합니다."""
    codec_rev = (os.environ.get("DUBAPP_MOSS_CODEC_REVISION") or "").strip()
    if not codec or not codec_rev:
        return codec
    if Path(codec).exists() or Path(codec).is_absolute() or codec.startswith("."):
        return codec
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(codec, revision=codec_rev, local_files_only=True)
    except Exception:  # noqa: BLE001
        return snapshot_download(codec, revision=codec_rev)


def load_processor(model: str, codec: str):
    from transformers import AutoProcessor

    proc_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "codec_weight_dtype": "bf16" if DEV == "cuda" else "fp32",
    }
    rev = (os.environ.get("DUBAPP_MOSS_REVISION") or "").strip()
    if rev:
        proc_kwargs["revision"] = rev
    if DEV == "cuda":
        proc_kwargs["codec_attention_implementation"] = "sdpa"
    if codec:
        proc_kwargs["codec_path"] = _resolve_hf_codec(codec)
    processor = AutoProcessor.from_pretrained(model, **proc_kwargs)
    if getattr(processor, "audio_tokenizer", None) is not None:
        if hasattr(processor.audio_tokenizer, "eval"):
            processor.audio_tokenizer.eval()
        if hasattr(processor.audio_tokenizer, "to"):
            processor.audio_tokenizer = processor.audio_tokenizer.to("cpu")
    return processor


def load_lm(model_id: str):
    from transformers import AutoModel

    if DEV == "cuda" and torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    attn_impl = "sdpa" if DEV == "cuda" else "eager"
    dtype = torch.bfloat16 if DEV == "cuda" else torch.float32
    lm_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "attn_implementation": attn_impl,
        "torch_dtype": dtype,
    }
    rev = (os.environ.get("DUBAPP_MOSS_REVISION") or "").strip()
    if rev:
        lm_kwargs["revision"] = rev
    model = AutoModel.from_pretrained(model_id, **lm_kwargs).to(DEV)
    model.eval()
    if DEV == "cuda" and torch.cuda.is_available():
        log(f"언어 모델 올림(attn={attn_impl}), VRAM {torch.cuda.memory_allocated() / 2**30:.1f}GiB")
    return model


def phase_encode(
    processor: Any,
    segs: list[dict[str, Any]],
    vocals_wav: Path,
    ref_wav: Path,
    cache: Path,
    prog: Progress,
    *,
    ref_strategy: str = MOSS_DEFAULT_REF_STRATEGY,
    speaker_windows: dict[str, list[tuple[float, float]]] | None = None,
) -> dict[str, Any]:
    """화자 대표 참고 음성(speaker_first 기본) 또는 문장별 참고 음성을 RVQ 코드로 인코딩합니다.

    speaker_windows(--speaker-refs, 화자 분리 판)가 있으면 그 화자의 대표 참고 음성은 받아쓰기 단계가 고른 구간
    (그 화자 혼자 말한 낱말 구간)을 이어 만듭니다. 여기 없는 화자만 예전처럼 대본 줄 구간에서 뽑습니다.

    동일 WAV 바이트는 SHA-256 키로 중복 인코딩하지 않고 재사용합니다.
    """
    meta = read_json(cache / "ref_meta.json")
    if not isinstance(meta, dict):
        meta = {}
    todo = [
        s for s in segs
        if load_pt(cache / ref_name(s, ref_strategy)) is None
        or not isinstance(meta.get(ref_name(s, ref_strategy)), dict)
        or not (meta.get(ref_name(s, ref_strategy)) or {}).get("ref_sha")
    ]
    vocals_pcm: Path | None = None
    speaker_refs: dict[str, bytes] = {}
    if todo or ref_strategy == "speaker_first" or speaker_windows is not None:
        vocals_pcm, speaker_refs = extract_speaker_references_from_vocals(vocals_wav, segs, cache)
    if speaker_windows is not None:
        # 화자 분리 판: 대본 줄 구간으로 뽑은 대표 음성은 다른 사람(버린 화자·겹친 말) 소리가 섞일 수 있어 버리고,
        # 받아쓰기 단계가 고른 '그 사람 혼자 말한 구간'으로만 만듭니다
        speaker_refs = {}
    for spk, wins in (speaker_windows or {}).items():
        raw = _concat_pcm16_windows(vocals_pcm, [(float(a), float(b)) for a, b in wins]) if vocals_pcm else None
        if raw is None:
            continue
        r_rms, _, _, r_dur = analyze_wav_speech_metrics(raw)
        if r_dur > MAX_REF_AUDIO_DURATION_SEC:
            ws, we = find_best_subwindow(raw, 0.0, r_dur, MAX_REF_AUDIO_DURATION_SEC)
            raw = slice_pcm16_wav(raw, ws, we)
            r_rms, _, _, r_dur = analyze_wav_speech_metrics(raw)
        if r_dur >= MIN_REF_DURATION_SEC and r_rms >= MIN_REF_SPEECH_RMS:
            speaker_refs[spk] = raw
            log(f"화자 {spk} 참고 음성: 받아쓰기 단계 구간 {len(wins)}개, {r_dur:.2f}초")
        else:
            log(f"주의: 화자 {spk} 의 지정 구간이 너무 짧거나 조용해({r_dur:.2f}초) 대본 줄 구간으로 대신합니다")

    # speaker_first 모드에서 화자 대표 참고 음성이 바뀐 기존 캐시 문장이 있으면 함께 갱신해 음색 일관성을 유지합니다
    if ref_strategy == "speaker_first":
        todo_ids = {int(s["segment_id"]) for s in todo}
        for s in segs:
            if int(s["segment_id"]) in todo_ids:
                continue
            spk = str(s.get("speaker_id") or "SPEAKER_00").strip() or "SPEAKER_00"
            spk_bytes = speaker_refs.get(spk)
            old_meta = meta.get(ref_name(s, ref_strategy)) or {}
            if spk_bytes is None:
                # 예전엔 화자 대표 음성으로 만들었는데 이제 그 화자의 대표 음성이 없으면 다시 고릅니다(옛 음성 재사용 방지)
                if old_meta.get("ref_mode") == "SPEAKER_REF":
                    todo.append(s)
                    todo_ids.add(int(s["segment_id"]))
                continue
            want_sha = hashlib.sha256(spk_bytes).hexdigest()[:16]
            old_sha = old_meta.get("ref_sha")
            if old_sha != want_sha:
                todo.append(s)
                todo_ids.add(int(s["segment_id"]))

    if not todo:
        prog.update("encode", 1, 1)
        return meta

    _global_ref_cache: list[bytes] = []

    def get_global_ref() -> bytes:
        if not _global_ref_cache:
            _global_ref_cache.append(_prepare_global_ref_bytes(ref_wav, cache, vocals_pcm=vocals_pcm))
        return _global_ref_cache[0]

    if getattr(processor, "audio_tokenizer", None) is not None:
        processor.audio_tokenizer = processor.audio_tokenizer.to(DEV)

    encoded_by_sha: dict[str, Any] = {}
    metrics_by_sha: dict[str, tuple[float, float, float, float | None]] = {}

    def encode_bytes(raw_bytes: bytes) -> tuple[Any, str]:
        sha_key = hashlib.sha256(raw_bytes).hexdigest()[:16]
        if sha_key in encoded_by_sha:
            return encoded_by_sha[sha_key], sha_key
        sha_path = cache / f"ref_sha_{sha_key}.pt"
        cached = load_pt(sha_path)
        if cached is not None:
            encoded_by_sha[sha_key] = cached
            return cached, sha_key
        wav_tensor, sr = _wav_bytes_to_mono_tensor(raw_bytes)
        with torch.no_grad():
            enc = processor.encode_audios_from_wav([wav_tensor], sr)
        if not enc:
            raise RuntimeError("MOSS-TTS audio_tokenizer 가 빈 참고 코드를 돌려주었습니다.")
        codes = enc[0]
        if isinstance(codes, np.ndarray):
            codes = torch.from_numpy(codes)
        if hasattr(codes, "detach"):
            codes = codes.detach().cpu()
        save_pt(codes, sha_path)
        encoded_by_sha[sha_key] = codes
        return codes, sha_key

    try:
        for i, s in enumerate(todo):
            spk = str(s.get("speaker_id") or "SPEAKER_00").strip() or "SPEAKER_00"
            spk_bytes = speaker_refs.get(spk)
            if ref_strategy == "segment_first":
                seg_bytes = extract_segment_vocal_slice(vocals_pcm, float(s["start_sec"]), float(s["end_sec"]))
                if seg_bytes is not None:
                    chosen, mode = seg_bytes, "FULL_SEG_REF"
                elif spk_bytes is not None:
                    chosen, mode = spk_bytes, "SPEAKER_REF"
                else:
                    chosen, mode = get_global_ref(), "GLOBAL_FALLBACK"
            else:  # speaker_first (기본: 화자 음색 통일)
                if spk_bytes is not None:
                    chosen, mode = spk_bytes, "SPEAKER_REF"
                else:
                    seg_bytes = extract_segment_vocal_slice(vocals_pcm, float(s["start_sec"]), float(s["end_sec"]))
                    if seg_bytes is not None:
                        chosen, mode = seg_bytes, "FULL_SEG_REF"
                    else:
                        chosen, mode = get_global_ref(), "GLOBAL_FALLBACK"
                        if speaker_windows is not None:
                            log(f"주의: {s['segment_id']}번 줄 화자 {spk} 의 참고 음성이 없어 전체 참고 음성(다른 화자일 수 있음)으로 합성합니다")

            codes, sha_key = encode_bytes(chosen)
            rname = ref_name(s, ref_strategy)
            save_pt(codes, cache / rname)
            if sha_key in metrics_by_sha:
                rms, active_ratio, ref_dur, ref_snr = metrics_by_sha[sha_key]
            else:
                rms, active_ratio, _, ref_dur = analyze_wav_speech_metrics(chosen)
                ref_snr = None
                try:
                    wav_data, wav_sr = sf.read(io.BytesIO(chosen), dtype="float32")
                    ref_snr = estimate_snr_db(to_mono(wav_data), int(wav_sr))
                except Exception:  # noqa: BLE001
                    ref_snr = None
                metrics_by_sha[sha_key] = (rms, active_ratio, ref_dur, ref_snr)
            meta[rname] = {
                "ref_mode": mode,
                "ref_sha": sha_key,
                "speaker_id": spk,
                "ref_rms": round(rms, 5),
                "ref_active_ratio": round(active_ratio, 3),
                "ref_duration_sec": round(ref_dur, 2),
                "snr_db": ref_snr,
            }
            write_json_atomic(cache / "ref_meta.json", meta)
            prog.update("encode", i + 1, len(todo))
    finally:
        if getattr(processor, "audio_tokenizer", None) is not None:
            processor.audio_tokenizer = processor.audio_tokenizer.to("cpu")
        free_cuda()

    log(f"참고 코드({ref_strategy}): {len(todo)}문장 (고유 인코딩 {len(encoded_by_sha)}건)")
    return meta


def _build_user_message_safe(processor: Any, **kwargs: Any) -> Any:
    """processor 판 차이에 대비해 tokens/instruction 미지원 시 단계적으로 제거해 호출합니다.

    tokens=None 은 기본 인자로 그대로 넘겨(기존 MOSS-TTS 및 오프라인 모의 프로세서 호환),
    TypeError 가 날 때만 tokens → instruction 순으로 제거합니다.
    """
    msg_kwargs = {k: v for k, v in kwargs.items() if k == "tokens" or v is not None}
    while True:
        try:
            return processor.build_user_message(**msg_kwargs)
        except TypeError:
            if "tokens" in msg_kwargs:
                msg_kwargs.pop("tokens", None)
            elif "instruction" in msg_kwargs:
                msg_kwargs.pop("instruction", None)
            else:
                raise


def phase_generate(
    processor: Any,
    model_id: str,
    segs: list[dict[str, Any]],
    cache: Path,
    use_duration: bool,
    seed: int | None,
    source: str,
    prog: Progress,
    *,
    ref_strategy: str = MOSS_DEFAULT_REF_STRATEGY,
    auto_duration_guard: bool = True,
    language: str = "ko",
    temperature: float = MOSS_DEFAULT_TEMPERATURE,
    top_p: float = MOSS_DEFAULT_TOP_P,
    top_k: int = MOSS_DEFAULT_TOP_K,
    repetition_penalty: float = MOSS_DEFAULT_REPETITION_PENALTY,
) -> dict[int, Path]:
    """대사를 오디오 코드로 생성합니다. 돌려주는 것은 문장 번호 → 생성 캐시 파일."""
    lang_code = (language or "ko").strip().lower().split("-")[0]
    lang_name = LANG_MAP.get(lang_code, "Korean")
    ref_meta = read_json(cache / "ref_meta.json")

    plan: dict[int, tuple[Path, int | None]] = {}
    for s in segs:
        target = target_tokens(s, use_duration, auto_duration_guard=auto_duration_guard, language=lang_code)
        rsha = (ref_meta.get(ref_name(s, ref_strategy)) or {}).get("ref_sha")
        gpath = cache / gen_name(
            s,
            target,
            seed,
            source,
            ref_strategy=ref_strategy,
            ref_sha=rsha,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            language=lang_code,
        )
        plan[int(s["segment_id"])] = (gpath, target)

    prior_failed: dict[int, int] = {}
    todo: list[dict[str, Any]] = []
    for s in segs:
        sid = int(s["segment_id"])
        cached = load_pt(plan[sid][0])
        if cached is None:
            todo.append(s)
        elif bool(cached.get("failed")) and bool(str(s.get("translated_ko") or "").strip()):
            # 이전 시도에서 빈 오디오로 실패한 비어있지 않은 대사는 재시도 시 새 시드 라운드로 다시 생성합니다
            prior_failed[sid] = int(cached.get("retry_round") or 0) + 1
            todo.append(s)
    if not todo:
        prog.update("generate", 1, 1)
        return {sid: p for sid, (p, _) in plan.items()}

    model = load_lm(model_id)
    try:
        raw_pad = getattr(getattr(processor, "model_config", None), "audio_pad_token_id", None)
        pad_id = int(raw_pad) if raw_pad is not None else 0
        for i, s in enumerate(todo):
            sid = int(s["segment_id"])
            spk = str(s.get("speaker_id") or "SPEAKER_00").strip() or "SPEAKER_00"
            text = str(s.get("translated_ko") or "").strip()
            path, target = plan[sid]
            if not text:
                log(f"  문장 {sid}: 번역문이 비어 있어 합성 건너뜀")
                save_pt({"failed": True, "target_tokens": target}, path)
                prog.update("generate", i + 1, len(todo))
                continue
            rname = ref_name(s, ref_strategy)
            ref = load_pt(cache / rname)
            if ref is None:
                raise RuntimeError(f"참고 음성 코드가 없습니다: {rname}")

            msg = _build_user_message_safe(
                processor,
                text=text,
                reference=[ref],
                language=lang_name,
                tokens=target,
            )
            orig_dur = float(s.get("orig_duration_sec") or max(0.2, float(s["end_sec"]) - float(s["start_sec"])))
            max_new = max(128, min(len(text) * 20, 2048))
            if target is not None:
                max_new = max(max_new, min(2048, int(target * 1.5) + 64))
            else:
                max_new = max(max_new, min(2048, int(orig_dur * FRAME_HZ * 2.5) + 100))

            retry_round = prior_failed.get(sid, 0)
            saved: dict[str, Any] = {"failed": True, "target_tokens": target, "retry_round": retry_round}
            for attempt in range(3):  # 드물게 빈 소리가 나오면 결정적 화자 시드를 +1 올려 다시
                seg_seed = compute_speaker_seed(spk, attempt=retry_round * 3 + attempt + 1, base_seed=seed)
                torch.manual_seed(seg_seed)
                if DEV == "cuda" and torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seg_seed)
                batch = processor([[msg]], mode="generation")
                try:
                    with torch.no_grad():
                        out = model.generate(
                            input_ids=batch["input_ids"].to(DEV),
                            attention_mask=batch["attention_mask"].to(DEV),
                            max_new_tokens=max_new,
                            do_sample=True,
                            audio_temperature=float(temperature),
                            audio_top_p=float(top_p),
                            audio_top_k=int(top_k),
                            audio_repetition_penalty=float(repetition_penalty),
                        )
                except torch.cuda.OutOfMemoryError as oom_exc:
                    traceback.clear_frames(oom_exc.__traceback__)
                    free_cuda()
                    raise RuntimeError(f"MOSS-TTS 문장 {sid} 생성 중 CUDA 메모리 부족(OOM)") from None

                start_length, gen_ids = out[0]
                gen_cpu = gen_ids.detach().cpu() if hasattr(gen_ids, "detach") else gen_ids.cpu()
                codes = gen_cpu[:, 1:]
                gen_codes = codes[int(start_length):]
                content_ok = True
                if hasattr(processor, "_parse_text_codes"):
                    content_ok = processor._parse_text_codes(int(start_length), gen_cpu[:, 0]) != ""
                non_pad = int((~gen_codes.eq(pad_id).all(dim=1)).sum().item()) if gen_codes.numel() > 0 else 0
                if content_ok and non_pad > 0:
                    saved = {
                        "start_length": int(start_length),
                        "codes": codes,
                        "gen_ids": gen_cpu,
                        "target_tokens": target,
                        "seed": seg_seed,
                        "retry_round": retry_round,
                    }
                    break
                log(f"  문장 {sid}: 빈 결과, 다시 ({attempt + 1}/3)")
            save_pt(saved, path)
            prog.update("generate", i + 1, len(todo))
    finally:
        del model
        free_cuda()

    return {sid: p for sid, (p, _) in plan.items()}


def _decode_entry(processor: Any, g: dict[str, Any]) -> np.ndarray:
    """생성 캐시 항목을 float32 모노 파형으로 복원합니다(공개 decode 우선, 내부 _parse_audio_codes 폴백)."""
    wav_np: np.ndarray | None = None

    if "gen_ids" in g and hasattr(processor, "decode"):
        try:
            with torch.no_grad():
                decoded = list(processor.decode([(g["start_length"], g["gen_ids"].to(DEV))]))
            for item in decoded or []:
                if item is not None and getattr(item, "audio_codes_list", None):
                    parts = [
                        to_mono(t.detach().float().cpu().numpy())
                        for t in item.audio_codes_list
                        if t is not None and getattr(t, "numel", lambda: 0)() > 0
                    ]
                    if parts:
                        wav_np = np.concatenate(parts, axis=0).astype(np.float32, copy=False)
                        break
        except torch.cuda.OutOfMemoryError as oom_exc:
            traceback.clear_frames(oom_exc.__traceback__)
            free_cuda()
            raise RuntimeError("MOSS-TTS 오디오 디코딩 중 CUDA 메모리 부족(OOM)") from None
        except Exception as exc:  # noqa: BLE001
            log(f"  processor.decode 폴백(_parse_audio_codes): {type(exc).__name__}: {exc}")

    if wav_np is None and hasattr(processor, "_parse_audio_codes"):
        try:
            with torch.no_grad():
                dec = processor._parse_audio_codes(g["start_length"], g["codes"].to(DEV), return_stereo=True)
        except torch.cuda.OutOfMemoryError as oom_exc:
            traceback.clear_frames(oom_exc.__traceback__)
            free_cuda()
            raise RuntimeError("MOSS-TTS 오디오 디코딩 중 CUDA 메모리 부족(OOM)") from None
        if dec:
            wav_np = torch.cat([d.detach().float().cpu() for d in dec], dim=-1).numpy()

    if wav_np is None or wav_np.size == 0 or not np.isfinite(wav_np).all():
        return np.zeros(1, dtype=np.float32)
    return np.clip(to_mono(wav_np), -1.0, 1.0)


def phase_decode(
    processor: Any,
    segs: list[dict[str, Any]],
    gens: dict[int, Path],
    meta: dict[str, Any],
    source: str,
    out_dir: Path,
    name: str,
    rec: Record,
    prog: Progress,
    *,
    ref_strategy: str = MOSS_DEFAULT_REF_STRATEGY,
    temperature: float = MOSS_DEFAULT_TEMPERATURE,
) -> None:
    """코드를 소리로 복원합니다. 같은 생성으로 이미 만든 소리는 건너뜁니다."""
    todo = [
        s
        for s in segs
        if (rec.rows.get(int(s["segment_id"])) or {}).get("gen") != gens[int(s["segment_id"])].name
        or (
            bool((rec.rows.get(int(s["segment_id"])) or {}).get("failed"))
            and bool(str(s.get("translated_ko") or "").strip())
        )
        or not is_valid_wav_file(out_dir / name.format(int(s["segment_id"])))
    ]
    if not todo:
        prog.update("decode", 1, 1)
        return

    if getattr(processor, "audio_tokenizer", None) is not None:
        processor.audio_tokenizer = processor.audio_tokenizer.to(DEV)

    sr = int(getattr(getattr(processor, "model_config", None), "sampling_rate", None) or 48000)
    try:
        for i, s in enumerate(todo):
            sid = int(s["segment_id"])
            g = load_pt(gens[sid])
            if g is None:
                raise RuntimeError(f"생성 캐시가 없습니다: {gens[sid].name}")
            failed = bool(g.get("failed"))
            if failed:
                y = np.zeros(int(0.2 * sr), dtype=np.float32)
            else:
                y = _decode_entry(processor, g)
                if len(y) <= 1:
                    failed = True
                    y = np.zeros(int(0.2 * sr), dtype=np.float32)
                    # 디코드 실패(빈/NaN 파형)도 생성 캐시에 failed 표기를 남겨 다음 재시도 시 새 시드로 재생성합니다
                    save_pt(
                        {
                            "failed": True,
                            "target_tokens": g.get("target_tokens"),
                            "retry_round": int(g.get("retry_round") or 0),
                        },
                        gens[sid],
                    )
            wav = out_dir / name.format(sid)
            rec.drop(sid)
            write_wav_atomic(wav, y, sr)
            dur = len(y) / float(sr)
            m = meta.get(ref_name(s, ref_strategy), {})
            allowed = float(s.get("allowed_duration_sec") or max(0.2, float(s["end_sec"]) - float(s["start_sec"])))
            rec.put({
                "segment_id": sid,
                "path": str(wav),
                "gen": gens[sid].name,
                "text": s.get("translated_ko", ""),
                "start_sec": s["start_sec"],
                "end_sec": s["end_sec"],
                "duration_sec": round(dur, 3),
                "duration_ratio": round(dur / max(0.2, allowed), 3),
                "guided_tokens": g.get("target_tokens"),
                "seed": g.get("seed"),
                "temperature": round(float(temperature), 3),
                "ref_mode": m.get("ref_mode", "?"),
                "ref_rms": m.get("ref_rms"),
                "seg_snr_db": m.get("snr_db"),
                "source": source,
                "failed": failed,
                "finished_at": time.time(),
            })
            prog.update("decode", i + 1, len(todo))
    finally:
        if getattr(processor, "audio_tokenizer", None) is not None:
            processor.audio_tokenizer = processor.audio_tokenizer.to("cpu")
        free_cuda()


def _env_float(names: tuple[str, ...], default: float) -> float:
    for n in names:
        raw = (os.environ.get(n) or "").strip()
        if raw:
            try:
                val = float(raw)
                if math.isfinite(val):
                    return val
            except ValueError:
                continue
    return default


def _env_int(names: tuple[str, ...], default: int) -> int:
    for n in names:
        raw = (os.environ.get(n) or "").strip()
        if raw:
            try:
                return int(raw)
            except ValueError:
                continue
    return default


def main() -> int:
    configure_windows_console()
    ap = argparse.ArgumentParser(description="MOSS-TTS 4B 목소리 복제 합성")
    ap.add_argument("--work", required=True, type=Path, help="작업의 work 폴더(manifest_translate.json 이 있는 곳)")
    ap.add_argument("--vocals", required=True, type=Path, help="원본 목소리(분리한 목소리 또는 원본 소리)")
    ap.add_argument("--ref", required=True, type=Path, help="전체 참고 음성(화자 대표 추출 실패 시 폴백)")
    ap.add_argument("--model", default=f"OpenMOSS-Team/{ENGINE}")
    ap.add_argument("--codec", default="OpenMOSS-Team/MOSS-Audio-Tokenizer-v2")
    ap.add_argument("--no-duration", action="store_true", help="길이 지정 끔")
    ap.add_argument("--no-duration-guard", action="store_true", help="자연 발화 길이 가드 끔")
    ap.add_argument("--language", default="ko", help="합성 언어 코드(기본 ko)")
    ap.add_argument(
        "--ref-strategy",
        choices=("speaker_first", "segment_first"),
        default=(os.environ.get("DUBAPP_TTS_REF_STRATEGY") or "").strip()
        or (os.environ.get("MOSS_TTS_REF_STRATEGY") or "").strip()
        or MOSS_DEFAULT_REF_STRATEGY,
        help="참고 음성 선택 전략(기본 speaker_first: 화자 음색 일관성 우선)",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=_env_float(("DUBAPP_TTS_TEMPERATURE", "MOSS_TTS_TEMPERATURE"), MOSS_DEFAULT_TEMPERATURE),
    )
    ap.add_argument(
        "--top-p",
        type=float,
        default=_env_float(("DUBAPP_TTS_TOP_P", "MOSS_TTS_TOP_P"), MOSS_DEFAULT_TOP_P),
    )
    ap.add_argument(
        "--top-k",
        type=int,
        default=_env_int(("DUBAPP_TTS_TOP_K", "MOSS_TTS_TOP_K"), MOSS_DEFAULT_TOP_K),
    )
    ap.add_argument(
        "--repetition-penalty",
        type=float,
        default=_env_float(("DUBAPP_TTS_REPETITION_PENALTY", "MOSS_TTS_REPETITION_PENALTY"), MOSS_DEFAULT_REPETITION_PENALTY),
    )
    ap.add_argument("--seed", type=int, default=None, help="고정 기준 시드(미지정 시 화자 ID 기반 결정적 시드)")
    ap.add_argument("--speaker-refs", type=Path, default=None,
                    help="화자별 참고 음성 구간(s2_refs/speaker_refs.json: {화자: {windows: [[시작, 끝], ...]}})")
    args = ap.parse_args()

    # worker.py CLI 전달이나 잘못된 환경변수(NaN/Inf/오타)가 argparse 기본검사를 우회하지 않도록 정규화
    if args.ref_strategy not in ("speaker_first", "segment_first"):
        args.ref_strategy = MOSS_DEFAULT_REF_STRATEGY
    if not math.isfinite(args.temperature) or args.temperature <= 0.0:
        args.temperature = MOSS_DEFAULT_TEMPERATURE
    if not math.isfinite(args.top_p) or not (0.0 < args.top_p <= 1.0):
        args.top_p = MOSS_DEFAULT_TOP_P
    if args.top_k < 1:
        args.top_k = MOSS_DEFAULT_TOP_K
    if not math.isfinite(args.repetition_penalty) or args.repetition_penalty <= 0.0:
        args.repetition_penalty = MOSS_DEFAULT_REPETITION_PENALTY

    work = args.work.resolve()
    segs = json.loads((work / "manifest_translate.json").read_text(encoding="utf-8"))["segments"]
    all_ids = {int(s["segment_id"]) for s in segs}
    out_dir, name = work / "s4_tts", "seg_{:04d}_raw.wav"
    cache = work / "s4_moss"
    cache.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    prog = Progress(out_dir / "progress.json")
    rec = Record(out_dir / "result.json")
    log(
        f"MOSS-TTS | 문장 {len(segs)} | 전략 {args.ref_strategy} | temp={args.temperature} | "
        f"길이 지정 {'끔' if args.no_duration else '켬'} (가드 {'끔' if args.no_duration_guard else '켬'})"
    )
    rec.only(all_ids)  # 대본에서 없어진 줄의 기록은 버립니다
    if not segs:
        return 0

    vocals, ref = args.vocals.resolve(), args.ref.resolve()
    source = check_source(cache, vocals, ref, args.model, args.codec)
    processor = load_processor(args.model, args.codec)
    speaker_windows = None
    if args.speaker_refs is not None and args.speaker_refs.is_file():
        sr_data = json.loads(args.speaker_refs.read_text(encoding="utf-8"))
        speaker_windows = {str(k): [tuple(w) for w in (v.get("windows") or [])] for k, v in sr_data.items()
                           if isinstance(v, dict) and v.get("windows")}
    meta = phase_encode(processor, segs, vocals, ref, cache, prog, ref_strategy=args.ref_strategy,
                        speaker_windows=speaker_windows)
    gens = phase_generate(
        processor,
        args.model,
        segs,
        cache,
        not args.no_duration,
        args.seed,
        source,
        prog,
        ref_strategy=args.ref_strategy,
        auto_duration_guard=not args.no_duration_guard,
        language=args.language,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
    )
    phase_decode(
        processor,
        segs,
        gens,
        meta,
        source,
        out_dir,
        name,
        rec,
        prog,
        ref_strategy=args.ref_strategy,
        temperature=args.temperature,
    )
    bad = [int(s["segment_id"]) for s in segs if rec.rows[int(s["segment_id"])].get("failed")]
    write_json_atomic(
        out_dir / "progress.json",
        {"phase": "done", "fraction": 1.0, "done": len(segs), "total": len(segs), "failed": bad, "finished_at": time.time()},
    )
    log(f"끝: 문장 {len(segs)}, 실패 {len(bad)} {bad[:10]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
