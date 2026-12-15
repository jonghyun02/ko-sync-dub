"""2단계: WhisperX large-v3-turbo 영어 받아쓰기 + 낱말 단위 정렬(wav2vec2), 그리고 MOSS 가 흉내 낼 참고 목소리 고르기.

whisperx 3.8.6 이 torch 2.8 을 요구해서 앞단 환경(docker/conda/front-requirements.txt)에서 실행기(server/worker.py)가 띄운다.

    python pipeline/transcribe.py --audio work/input/raw_44k.wav --vocals vocals.wav --work work [--device cuda]

- 받아쓰기 입력은 분리 전 원본 소리. 공식 자막 기준 영상 20개 측정(large-v3 때 낱말 오류율 5.19%)이 원본 소리로 잰 값이다.
- 낱말 정렬은 빼지 않는다. 받아쓰기만으로는 VAD 조각(중앙 24초) 시각뿐이라 문장 시작·끝이 없고, 문장 시각이 틀리면
  그 문장의 목표 음절 수(허용 시간 x 4.9)가 틀어진다(정렬 없이 나누면 문장 53% 가 25% 넘게 틀림).
- 참고 목소리는 분리한 목소리에서 SNR 이 가장 높은 문장을 잘라 쓴다.

결과: work/s2_asr/asr.json {"engine", "segments": [줄마다 시각·허용 시간·원문·목표 음절]},
      work/s2_asr/whisperx.json(낱말 시각까지 든 정렬 결과), work/s2_refs/ref_SPEAKER_00.wav
"""

from __future__ import annotations

import sys
from pathlib import Path

# 이 파일을 스크립트로 띄우면 sys.path[0] 이 pipeline/ 이라 같은 이름의 모듈이 표준 모듈을 가릴 수 있다 → 저장소 루트로
_REPO = str(Path(__file__).resolve().parents[1])
if sys.path and Path(sys.path[0] or ".").resolve() == Path(__file__).resolve().parent:
    sys.path[0] = _REPO
elif _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

from pipeline.config import ASR_BATCH, ASR_LANGUAGE, ASR_MODEL, KOREAN_SPS  # noqa: E402
from pipeline.utils import configure_windows_console  # noqa: E402

ENGINE = f"WhisperX {ASR_MODEL} + wav2vec2 낱말 정렬"


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def _sec(v: Any) -> float | None:
    """정렬 결과의 시각. 없거나 숫자가 아니면(NaN 포함) None."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def build_manifest(rows: list[dict[str, Any]], *, audio_duration_sec: float | None = None) -> list[dict[str, Any]]:
    """정렬된 문장 [{start, end, text}] → 줄 목록. 줄마다 허용 시간(원래 길이 + 다음 줄까지 쉼의 절반, 최대 0.6초)과
    목표 한국어 음절 수(허용 시간 x 4.9, 최소 6)를 붙인다. 시각이 없거나 거꾸로 된 문장은 앞 문장 끝에 붙여 둔다."""
    raw_max_end = (
        round(float(audio_duration_sec), 2)
        if audio_duration_sec is not None and math.isfinite(float(audio_duration_sec)) and float(audio_duration_sec) > 0.0
        else None
    )
    max_end = raw_max_end if raw_max_end is not None and raw_max_end > 0.0 else None
    clean: list[dict[str, Any]] = []
    last_end = 0.0
    for r in rows:
        text = str(r.get("text") or "").strip()
        if not text:
            continue
        start, end = _sec(r.get("start")), _sec(r.get("end"))
        start = start if start is not None else last_end
        end = end if end is not None else start
        start = round(max(start, last_end, 0.0), 2)
        end = round(end, 2)
        if max_end is not None:
            if start >= max_end:
                if clean:
                    clean[-1]["text"] = f"{clean[-1]['text']} {text}".strip()
                    clean[-1]["end"] = max_end
                    last_end = max_end
                    continue
                start = max(0.0, round(max_end - min(0.2, max_end), 2))
            end = min(end, max_end)
        if end <= start:
            end = round(start + 0.2, 2)
            if max_end is not None:
                end = min(end, max_end)
        clean.append({"start": start, "end": end, "text": text})
        last_end = end
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(clean):
        orig = round(max(0.0, item["end"] - item["start"]), 2)
        if idx + 1 < len(clean):
            gap = round(max(0.0, clean[idx + 1]["start"] - item["end"]), 2)
        elif max_end is not None:
            gap = round(max(0.0, min(0.8, max_end - item["end"])), 2)
        else:
            gap = 0.8
        allowed = round(orig + min(gap * 0.5, 0.6), 2)
        out.append({
            "segment_id": idx + 1,
            "speaker_id": "SPEAKER_00",
            "start_sec": item["start"],
            "end_sec": item["end"],
            "orig_duration_sec": orig,
            "allowed_duration_sec": allowed,
            "source_en": item["text"],
            "target_ko_syllables": max(6, int(round(allowed * KOREAN_SPS))),
        })
    return out


def _best_subclip(clip: Any, sr: int, max_sec: float = 10.0) -> Any:
    import numpy as np

    max_samples = int(round(max_sec * sr))
    if len(clip) <= max_samples or max_samples <= 0:
        return clip
    hop = max(1, int(round(0.25 * sr)))
    sq = clip.astype(np.float64) ** 2
    csum = np.empty(len(sq) + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])
    starts = np.arange(0, len(clip) - max_samples + 1, hop)
    means = (csum[starts + max_samples] - csum[starts]) / max_samples
    clipped = (np.abs(clip) >= 0.99).astype(np.int64)
    clip_csum = np.empty(len(clipped) + 1, dtype=np.int64)
    clip_csum[0] = 0
    np.cumsum(clipped, out=clip_csum[1:])
    clip_ratios = (clip_csum[starts + max_samples] - clip_csum[starts]) / float(max_samples)
    clean_idx = np.flatnonzero(clip_ratios <= 0.005)
    if clean_idx.size > 0:
        best_s = int(starts[int(clean_idx[int(np.argmax(means[clean_idx]))])])
    else:
        best_s = int(starts[int(np.argmax(means))])
    return clip[best_s : best_s + max_samples]


def _ref_quality_score(clip: Any, sr: int, snr_db: float) -> float:
    """활성 발화 비율 × RMS × 4~10초 길이 보너스 × 상한 SNR 기반 품질 점수(클리핑·무음 배제)."""
    import numpy as np

    if len(clip) == 0 or sr <= 0 or not np.isfinite(clip).all():
        return -1.0
    abs_c = np.abs(clip)
    if float(np.max(abs_c)) < 1e-4 or float(np.mean(abs_c >= 0.99)) > 0.005:
        return -1.0
    frame_len = max(1, int(round(0.05 * sr)))
    n_frames = len(clip) // frame_len
    if n_frames > 0:
        frames = clip[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
        active_ratio = float(np.mean(frame_rms >= 0.005))
        active_rms = float(np.mean(frame_rms[frame_rms >= 0.005])) if active_ratio > 0.0 else 0.0
    else:
        rms_all = float(np.sqrt(np.mean(clip.astype(np.float64) ** 2)))
        active_ratio = 1.0 if rms_all >= 0.005 else 0.0
        active_rms = rms_all
    if active_ratio <= 0.0 or active_rms < 0.005:
        return -1.0
    dur = len(clip) / float(sr)
    if 4.0 <= dur <= 10.0:
        dur_factor = 1.0
    elif dur < 4.0:
        dur_factor = max(0.15, dur / 4.0)
    else:
        dur_factor = 0.95
    rms_factor = min(active_rms, 0.25) / 0.25
    snr_factor = 0.5 + 0.5 * (max(0.0, min(snr_db, 35.0)) / 35.0) if snr_db > -50.0 else 0.35
    return active_ratio * rms_factor * dur_factor * snr_factor


def pick_ref(manifest: list[dict[str, Any]], vocals_wav: Path, out_wav: Path) -> tuple[int, float]:
    """분리한 목소리에서 활성 발화·명료도·길이(4~10초 우선)·SNR 종합 점수가 가장 높은 문장(<=10초)을 참고 목소리로 고른다."""
    import numpy as np
    import soundfile as sf

    from pipeline.utils import estimate_snr_db

    vocal, sr = sf.read(str(vocals_wav), dtype="float32")
    if vocal.ndim > 1:
        vocal = np.mean(vocal, axis=1)
    n_total = len(vocal)

    def _slice(seg: dict[str, Any]) -> np.ndarray:
        s_idx = max(0, min(n_total, int(round(float(seg["start_sec"]) * sr))))
        e_idx = max(s_idx, min(n_total, int(round(float(seg["end_sec"]) * sr))))
        return vocal[s_idx:e_idx]

    min_pref = int(round(1.0 * sr))
    min_hard = int(round(0.2 * sr))
    best_score, best_snr, best_seg, best_clip = -1.0, -50.0, None, None
    for min_samples in (min_pref, min_hard, 1):
        for seg in manifest:
            clip = _slice(seg)
            if len(clip) < min_samples:
                continue
            cand = _best_subclip(clip, sr, max_sec=10.0)
            snr = estimate_snr_db(cand, sr)
            if not math.isfinite(snr):
                snr = -50.0
            score = _ref_quality_score(cand, sr, snr)
            if score > best_score:
                best_score, best_snr, best_seg, best_clip = score, snr, seg, cand
        if best_clip is not None and best_score > 0.0:
            break

    if best_clip is None or len(best_clip) < min_hard:
        fallback = _best_subclip(vocal, sr, max_sec=10.0)
        if len(fallback) >= min_hard:
            best_clip = fallback
            best_snr = estimate_snr_db(fallback, sr)
            if best_seg is None:
                best_seg = manifest[0]
        elif best_clip is None:
            best_clip = fallback
            best_snr = -50.0
            best_seg = manifest[0]

    if not math.isfinite(best_snr):
        best_snr = -50.0
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_wav.with_name(f".{out_wav.name}.{os.getpid()}.tmp.wav")
    try:
        sf.write(str(tmp_wav), best_clip, sr)
        for _ in range(40):
            try:
                os.replace(tmp_wav, out_wav)
                break
            except PermissionError:
                time.sleep(0.05)
        else:
            os.replace(tmp_wav, out_wav)
    except BaseException:
        tmp_wav.unlink(missing_ok=True)
        raise
    return int(best_seg["segment_id"]), float(best_snr)


def transcribe(audio_path: Path, device: str, language: str = ASR_LANGUAGE) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """WhisperX 받아쓰기 → 낱말 정렬. (문장 [{start,end,text}], 낱말 시각까지 든 정렬 결과) 를 돌려준다."""
    import gc

    from pipeline.utils import register_windows_cuda_dll_dirs

    if device == "cuda":
        register_windows_cuda_dll_dirs()

    import torch  # whisperx(ctranslate2)보다 먼저: 윈도에서 torch 가 받아 온 cuDNN·cuBLAS 를 DLL 경로에 올린다
    import whisperx
    compute = "float16" if device == "cuda" else "int8"
    log(f"WhisperX {ASR_MODEL} ({device}, {compute}, language={language}, batch={ASR_BATCH}) 받아쓰기")
    audio = whisperx.load_audio(str(audio_path))
    model = whisperx.load_model(ASR_MODEL, device, compute_type=compute, language=language)
    try:
        res = model.transcribe(audio, batch_size=ASR_BATCH)
    finally:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    if not res.get("segments"):
        log("VAD 조각 0개 — 정렬 건너뜀")
        return [], []
    log(f"VAD 조각 {len(res['segments'])}개 → 낱말 정렬(wav2vec2)")
    model_a, meta = whisperx.load_align_model(language_code=language, device=device)
    try:
        al = whisperx.align(res["segments"], model_a, meta, audio, device, return_char_alignments=False)
    finally:
        del model_a
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    sents, detail = [], []
    for s in al["segments"]:
        sents.append({"start": s.get("start"), "end": s.get("end"), "text": s.get("text", "")})
        # 시각이 없거나 NaN 인 낱말은 None 으로(JSON 에 NaN 을 쓰지 않게)
        words = [{"start": _sec(w.get("start")), "end": _sec(w.get("end")), "word": w.get("word", "")}
                 for w in s.get("words") or []]
        detail.append({"start": _sec(s.get("start")), "end": _sec(s.get("end")), "text": s.get("text", ""), "words": words})
    log(f"문장 {len(sents)}개 ({len(audio) / 16000:.0f}초 소리)")
    return sents, detail


def _write_json_atomic(path: Path, data: Any, *, indent: int | None = None) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=indent), encoding="utf-8")
        for i in range(10):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if i == 9:
                    raise
                time.sleep(0.05)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def main() -> int:
    configure_windows_console()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--audio", type=Path, required=True, help="받아쓸 소리(분리 전 원본)")
    ap.add_argument("--vocals", type=Path, required=True, help="참고 목소리를 자를 분리한 목소리")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--language", default=ASR_LANGUAGE, help=f"ASR 언어 코드(기본 {ASR_LANGUAGE})")
    args = ap.parse_args()

    out = args.work / "s2_asr"
    out.mkdir(parents=True, exist_ok=True)
    sents, detail = transcribe(args.audio, args.device, language=args.language)
    _write_json_atomic(out / "whisperx.json", {"engine": ENGINE, "segments": detail})
    audio_dur: float | None = None
    try:
        import soundfile as sf

        audio_dur = float(sf.info(str(args.vocals if args.vocals.is_file() else args.audio)).duration)
    except Exception:  # noqa: BLE001
        audio_dur = None
    manifest = build_manifest(sents, audio_duration_sec=audio_dur)
    if not manifest:
        (out / "asr.json").unlink(missing_ok=True)
        log("받아쓴 문장이 없습니다. 영상에 말소리가 있는지 확인해 주세요.")
        return 3
    ref = args.work / "s2_refs" / "ref_SPEAKER_00.wav"
    sid, snr = pick_ref(manifest, args.vocals, ref)
    _write_json_atomic(
        out / "asr.json",
        {"engine": ENGINE, "segments": manifest, "ref_wav": str(ref.resolve()),
         "ref_segment": sid, "ref_snr_db": round(snr, 1)},
        indent=1,
    )
    for s in manifest:
        log(f"  #{s['segment_id']} [{s['start_sec']:6.2f}~{s['end_sec']:6.2f}] 허용 {s['allowed_duration_sec']:.2f}s "
            f"목표 {s['target_ko_syllables']}음절 | {s['source_en']}")
    log(f"참고 목소리: 문장 #{sid} (SNR {snr:.1f} dB) → {ref}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
