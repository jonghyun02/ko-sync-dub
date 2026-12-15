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


def build_manifest(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """정렬된 문장 [{start, end, text}] → 줄 목록. 줄마다 허용 시간(원래 길이 + 다음 줄까지 쉼의 절반, 최대 0.6초)과
    목표 한국어 음절 수(허용 시간 x 4.9, 최소 6)를 붙인다. 시각이 없거나 거꾸로 된 문장은 앞 문장 끝에 붙여 둔다."""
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
        if end <= start:
            end = round(start + 0.2, 2)
        clean.append({"start": start, "end": end, "text": text})
        last_end = end
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(clean):
        orig = round(item["end"] - item["start"], 2)
        gap = round(max(0.0, clean[idx + 1]["start"] - item["end"]), 2) if idx + 1 < len(clean) else 0.8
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


def pick_ref(manifest: list[dict[str, Any]], vocals_wav: Path, out_wav: Path) -> tuple[int, float]:
    """분리한 목소리에서 SNR 이 가장 높은 문장(>=1초 우선, 최소 0.2초 보장)을 참고 목소리로 잘라 쓴다."""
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
    best_snr, best_seg, best_clip = -999.0, None, None
    for min_samples in (min_pref, min_hard, 1):
        for seg in manifest:
            clip = _slice(seg)
            if len(clip) < min_samples:
                continue
            snr = estimate_snr_db(clip, sr)
            if math.isfinite(snr) and snr > best_snr:
                best_snr, best_seg, best_clip = snr, seg, clip
        if best_clip is not None and best_snr > -50.0:
            break

    if best_clip is None or len(best_clip) < min_hard:
        fallback = vocal[: min(n_total, int(round(10.0 * sr)))]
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
    sf.write(str(out_wav), best_clip, sr)
    return int(best_seg["segment_id"]), float(best_snr)


def transcribe(audio_path: Path, device: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """WhisperX 받아쓰기 → 낱말 정렬. (문장 [{start,end,text}], 낱말 시각까지 든 정렬 결과) 를 돌려준다."""
    import gc

    from pipeline.utils import register_windows_cuda_dll_dirs

    if device == "cuda":
        register_windows_cuda_dll_dirs()

    import torch  # whisperx(ctranslate2)보다 먼저: 윈도에서 torch 가 받아 온 cuDNN·cuBLAS 를 DLL 경로에 올린다
    import whisperx
    compute = "float16" if device == "cuda" else "int8"
    log(f"WhisperX {ASR_MODEL} ({device}, {compute}, language={ASR_LANGUAGE}, batch={ASR_BATCH}) 받아쓰기")
    audio = whisperx.load_audio(str(audio_path))
    model = whisperx.load_model(ASR_MODEL, device, compute_type=compute, language=ASR_LANGUAGE)
    res = model.transcribe(audio, batch_size=ASR_BATCH)
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    if not res.get("segments"):
        log("VAD 조각 0개 — 정렬 건너뜀")
        return [], []
    log(f"VAD 조각 {len(res['segments'])}개 → 낱말 정렬(wav2vec2)")
    model_a, meta = whisperx.load_align_model(language_code=ASR_LANGUAGE, device=device)
    al = whisperx.align(res["segments"], model_a, meta, audio, device, return_char_alignments=False)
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
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--audio", type=Path, required=True, help="받아쓸 소리(분리 전 원본)")
    ap.add_argument("--vocals", type=Path, required=True, help="참고 목소리를 자를 분리한 목소리")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    out = args.work / "s2_asr"
    out.mkdir(parents=True, exist_ok=True)
    sents, detail = transcribe(args.audio, args.device)
    _write_json_atomic(out / "whisperx.json", {"engine": ENGINE, "segments": detail})
    manifest = build_manifest(sents)
    if not manifest:
        log("받아쓴 영어 문장이 없습니다. 영상에 말소리가 있는지 확인해 주세요.")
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
