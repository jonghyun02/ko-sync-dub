"""2단계: WhisperX large-v3-turbo 영어 받아쓰기 + 낱말 단위 정렬(wav2vec2), 그리고 MOSS 가 흉내 낼 참고 목소리 고르기.

whisperx 3.8.6 이 torch 2.8 을 요구해서 앞단 환경(docker/conda/front-requirements.txt)에서 실행기(server/worker.py)가 띄웁니다.


<실행 방법 정리>
    python pipeline/transcribe.py --audio work/input/raw_44k.wav --vocals vocals.wav --work work [--device cuda]


<이렇게 하는 이유 정리>
- 받아쓰기 입력은 분리 전 원본 소리. 공식 자막 기준 영상 20개 측정(large-v3 때 낱말 오류율 5.19%)이 원본 소리로 잰 값입니다.
- 낱말 정렬은 빼지 않습니다. 받아쓰기만으로는 VAD 조각(중앙 24초) 시각뿐이라 문장 시작·끝이 없고, 문장 시각이 틀리면
  그 문장의 목표 음절 수(허용 시간 x 4.9)가 틀어집니다(정렬 없이 나누면 문장 53% 가 25% 넘게 틀림).
- 참고 목소리는 분리한 목소리에서 SNR 이 가장 높은 문장을 잘라 씁니다.


<결과 파일 정리>
결과: work/s2_asr/asr.json {"engine", "segments": [줄마다 시각·허용 시간·원문·목표 음절]},
      work/s2_asr/whisperx.json(낱말 시각까지 든 정렬 결과), work/s2_refs/ref_SPEAKER_00.wav
"""

from __future__ import annotations

import sys
from pathlib import Path

# 이 파일을 스크립트로 띄우면 sys.path[0] 이 pipeline/ 이라 같은 이름의 모듈이 표준 모듈을 가릴 수 있습니다 → 저장소 루트로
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

from pipeline.config import ASR_BATCH, ASR_LANGUAGE, ASR_MODEL, DIAR_MAX_SPEAKERS, KOREAN_SPS  # noqa: E402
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


def build_manifest(rows: list[dict[str, Any]], *, audio_duration_sec: float | None = None,
                   min_syllables: int = 6, return_detail: bool = False) -> Any:
    """정렬된 문장 [{start, end, text[, words, speaker]}] → 줄 목록. 줄마다 허용 시간(원래 길이 + 다음 줄까지 쉼의 절반,
    최대 0.6초)과 목표 한국어 음절 수(허용 시간 x 4.9, 최소 min_syllables)를 붙입니다. 시각이 없거나 거꾸로 된 문장은
    앞 문장 끝에 붙여 둡니다. 영상 끝을 넘긴 문장은 앞 문장과 화자가 같을 때만 합칩니다(다른 사람 대사를 섞지 않음).

    return_detail 이면 (줄 목록, 줄과 하나씩 짝인 정렬 문장 목록) 을 돌려줍니다. whisperx.json 을 이 짝 목록으로 써야
    dubsel 브리지가 줄 번호로 낱말 시각을 찾을 때 어긋나지 않습니다."""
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
        spk = str(r.get("speaker") or "SPEAKER_00")
        if max_end is not None:
            if start >= max_end:
                if clean and clean[-1]["speaker"] == spk:
                    clean[-1]["text"] = f"{clean[-1]['text']} {text}".strip()
                    clean[-1]["end"] = max_end
                    clean[-1]["src"].append(r)
                    last_end = max_end
                    continue
                if clean:
                    # 다른 화자의 마지막 말: 앞 줄 끝을 당겨 최대 0.2초를 내줍니다. 앞 줄이 너무 짧으면 둘이 남은 시간을
                    # 나눠 가져 어느 줄도 길이가 0 이하가 되지 않게 합니다
                    prev = clean[-1]
                    cut = round(max_end - min(0.2, max_end - prev["start"]) if max_end > prev["start"] else max_end, 2)
                    if cut - prev["start"] < 0.1:
                        cut = round((prev["start"] + max_end) / 2.0, 3)
                    if not (prev["start"] < cut < max_end):
                        # 나눌 시간도 없음(앞 줄이 영상 끝에서 시작): 이 줄은 앞 줄과 같은 시각에 둘 수 없어 버립니다
                        log(f"주의: 영상 끝에 남은 시간이 없어 {spk} 의 마지막 말을 뺍니다: {text}")
                        continue
                    prev["end"] = min(prev["end"], cut)
                    start = cut
                    end = max_end
                else:
                    start = max(0.0, round(max_end - min(0.2, max_end), 2))
            end = min(end, max_end)
        if end <= start:
            end = round(start + 0.2, 2)
            if max_end is not None:
                end = min(end, max_end)
        clean.append({"start": start, "end": end, "text": text, "speaker": spk, "src": [r]})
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
            "speaker_id": item["speaker"],
            "start_sec": item["start"],
            "end_sec": item["end"],
            "orig_duration_sec": orig,
            "allowed_duration_sec": allowed,
            "source_en": item["text"],
            "target_ko_syllables": max(min_syllables, int(round(allowed * KOREAN_SPS))),
        })
    if not return_detail:
        return out
    detail: list[dict[str, Any]] = []
    for idx, item in enumerate(clean):
        src = item["src"]
        words = [w for r in src for w in (r.get("words") or [])]
        d = {"segment_id": idx + 1, "speaker": item["speaker"], "start": item["start"], "end": item["end"],
             "start_raw": _sec(src[0].get("start")), "end_raw": _sec(src[-1].get("end")),
             "text": item["text"], "words": words}
        if src[0].get("src_index") is not None:
            d["src_index"] = src[0]["src_index"]
        if any(r.get("split_from") for r in src):
            d["split_from"] = src[0].get("split_from")
        detail.append(d)
    return out, detail


def _best_subclip(clip: Any, sr: int, max_sec: float = 10.0) -> Any:
    s = _best_subclip_start(clip, sr, max_sec)
    max_samples = int(round(max_sec * sr))
    return clip if len(clip) <= max_samples or max_samples <= 0 else clip[s : s + max_samples]


def _best_subclip_start(clip: Any, sr: int, max_sec: float = 10.0) -> int:
    """clip 안에서 max_sec 이하로 자를 때 가장 좋은 구간의 시작 표본 번호(자를 필요 없으면 0)."""
    import numpy as np

    max_samples = int(round(max_sec * sr))
    if len(clip) <= max_samples or max_samples <= 0:
        return 0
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
    return best_s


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
    """분리한 목소리에서 활성 발화·명료도·길이(4~10초 우선)·SNR 종합 점수가 가장 높은 문장(<=10초)을 참고 목소리로 고릅니다."""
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


def _write_wav_atomic(out_wav: Path, data: Any, sr: int) -> None:
    import soundfile as sf

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_wav.with_name(f".{out_wav.name}.{os.getpid()}.tmp.wav")
    try:
        sf.write(str(tmp_wav), data, sr)
        os.replace(tmp_wav, out_wav)
    except BaseException:
        tmp_wav.unlink(missing_ok=True)
        raise


def pick_speaker_refs(detail: list[dict[str, Any]], raw_turns: dict[str, list], channel_of: dict[str, str],
                      vocals_wav: Path, out_dir: Path) -> dict[str, dict[str, Any]]:
    """화자마다 참고 목소리를 그 화자 혼자 말한 구간에서만 만듭니다(다른 화자 목소리로 채우지 않음).

    후보는 그 화자의 낱말 구간 중 다른 화자 구간과 겹치지 않는 부분(pipeline/speakers.exclusive_windows).
    4초 넘는 후보가 있으면 그 안에서 10초 이하 가장 좋은 구간 하나, 없으면 긴 후보부터 0.15초 쉼을 두고 8초까지 잇습니다.
    혼자 말한 구간이 없으면(늘 겹쳐 말함) 다른 사람 소리가 섞이지 않게 참고 목소리를 만들지 않고 경고만 남깁니다.
    돌려주는 windows 는 TTS 가 같은 구간을 자기 목소리 파일에서 다시 자르는 데 씁니다."""
    import numpy as np
    import soundfile as sf

    from pipeline.speakers import exclusive_windows, speech_by_speaker
    from pipeline.utils import estimate_snr_db

    vocal, sr = sf.read(str(vocals_wav), dtype="float32")
    if vocal.ndim > 1:
        vocal = np.mean(vocal, axis=1)
    raw = {k: [tuple(x) for x in v] for k, v in raw_turns.items()}
    speech = speech_by_speaker(detail)
    out: dict[str, dict[str, Any]] = {}
    for spk in sorted({str(d.get("speaker")) for d in detail}):
        ch = channel_of.get(spk)
        wins = exclusive_windows(detail, raw, ch, spk) if ch else []
        source = "exclusive"
        if not wins:
            log(f"주의: {spk} 의 참고 목소리로 쓸 구간이 없습니다(말한 시간 {speech.get(spk, 0):.1f}초). "
                "TTS 가 문장 구간이나 전체 참고 목소리로 대신합니다.")
            continue

        def clip(a: float, b: float) -> Any:
            return vocal[max(0, int(round(a * sr))):max(0, int(round(b * sr)))]

        long_w = [w for w in wins if w[1] - w[0] >= 4.0]
        if long_w:
            a, b = max(long_w, key=lambda w: (float(np.sqrt(np.mean(clip(*w) ** 2) + 1e-12)) * min(w[1] - w[0], 10.0)))
            full = clip(a, b)
            off = _best_subclip_start(full, sr, max_sec=10.0)
            data = full[off:off + int(round(10.0 * sr))]
            chosen = [(round(a + off / sr, 3), round(a + (off + len(data)) / sr, 3))]
        else:
            chosen, total = [], 0.0
            for w in sorted(wins, key=lambda w: -(w[1] - w[0])):
                d = w[1] - w[0]
                gap = 0.15 if chosen else 0.0
                if chosen and total + gap + d > 10.0:
                    continue
                chosen.append((round(w[0], 3), round(w[1], 3)))
                total += gap + d
                if total >= 8.0:
                    break
            chosen.sort()
            pause = np.zeros(int(round(0.15 * sr)), dtype=np.float32)
            parts = []
            for i, w in enumerate(chosen):
                if i:
                    parts.append(pause)
                parts.append(clip(*w))
            data = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        if len(data) < int(0.2 * sr):
            log(f"주의: {spk} 의 참고 목소리가 너무 짧아({len(data) / sr:.2f}초) 쓰지 않습니다.")
            continue
        ref_text = " ".join(
            str(w.get("word") or "").strip() for d in detail if str(d.get("speaker")) == spk for w in d.get("words") or []
            if w.get("start") is not None and w.get("end") is not None
            and any(a <= (float(w["start"]) + float(w["end"])) / 2 <= b for a, b in chosen)).strip()
        ref = out_dir / f"ref_{spk}.wav"
        _write_wav_atomic(ref, data, sr)
        snr = estimate_snr_db(data, sr)
        out[spk] = {"ref_wav": str(ref.resolve()), "windows": [list(w) for w in chosen], "source": source,
                    "ref_text": ref_text,
                    "ref_sec": round(len(data) / sr, 2), "speech_sec": speech.get(spk, 0.0),
                    "ref_snr_db": round(float(snr), 1) if math.isfinite(snr) else None}
    return out


def transcribe(audio_path: Path, device: str, language: str = ASR_LANGUAGE) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """WhisperX 받아쓰기 → 낱말 정렬. (문장 [{start,end,text}], 낱말 시각까지 든 정렬 결과) 를 돌려줍니다."""
    import gc

    import torch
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
    ap.add_argument("--diar", type=Path, default=None,
                    help="화자 분리 결과(pipeline/diarize.py 의 diar.json). 주면 줄마다 화자를 붙이고 화자가 바뀌는 곳에서 나눔")
    ap.add_argument("--max-speakers", type=int, default=DIAR_MAX_SPEAKERS)
    args = ap.parse_args()

    out = args.work / "s2_asr"
    out.mkdir(parents=True, exist_ok=True)
    refs_dir = args.work / "s2_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    for old in refs_dir.glob("ref_SPEAKER_*.wav"):  # 지난번(다른 화자 설정) 참고 목소리가 남지 않게
        old.unlink(missing_ok=True)
    (refs_dir / "speaker_refs.json").unlink(missing_ok=True)
    diar = None
    if args.diar is not None:
        diar = json.loads(args.diar.read_text(encoding="utf-8"))
    _, detail = transcribe(args.audio, args.device, language=args.language)
    diar_info: dict[str, Any] | None = None
    rows = detail
    if diar is not None:
        from pipeline.speakers import assign_and_split

        rows, diar_info = assign_and_split(detail, diar, max_speakers=args.max_speakers)
        log(f"화자 분리 반영: 화자 {len(diar_info['speakers'])}명 {diar_info['kept']}, 버린 채널 {diar_info['dropped']}, "
            f"화자가 바뀌어 나눈 문장 {diar_info['split_sentences']}개, 근거 없이 붙인 낱말 {diar_info['words_without_evidence']}개")
    audio_dur: float | None = None
    try:
        import soundfile as sf

        audio_dur = float(sf.info(str(args.vocals if args.vocals.is_file() else args.audio)).duration)
    except Exception:  # noqa: BLE001
        audio_dur = None
    # 화자가 나뉘면 'Yes.' 같은 짧은 대답이 따로 줄이 되므로 음절 하한을 낮춥니다('네.' 를 6음절로 늘리지 않게)
    manifest, kept_detail = build_manifest(rows, audio_duration_sec=audio_dur,
                                           min_syllables=2 if diar is not None else 6, return_detail=True)
    # whisperx.json 은 줄 목록과 하나씩 짝인 문장으로 씁니다(segment_id·speaker 포함, dubsel 브리지가 줄 번호로 찾음)
    _write_json_atomic(out / "whisperx.json", {"engine": ENGINE, "segments": kept_detail})
    if not manifest:
        (out / "asr.json").unlink(missing_ok=True)
        log("받아쓴 문장이 없습니다. 영상에 말소리가 있는지 확인해 주세요.")
        return 3

    speakers: dict[str, dict[str, Any]] = {}
    ref: Path | None = None
    sid, snr = None, None
    if diar is not None:
        speakers = pick_speaker_refs(kept_detail, diar_info["raw_turns"], diar_info["channel_of"], args.vocals, refs_dir)
        write_refs = {k: {"ref_wav": v["ref_wav"], "windows": v["windows"]} for k, v in speakers.items()}
        _write_json_atomic(refs_dir / "speaker_refs.json", write_refs, indent=1)
        main_spk = next((k for k in sorted(speakers, key=lambda k: -speakers[k]["speech_sec"])), None)
        if main_spk:
            ref = Path(speakers[main_spk]["ref_wav"])
            snr = speakers[main_spk]["ref_snr_db"]
    if ref is None:
        ref = refs_dir / "ref_SPEAKER_00.wav"
        sid, snr = pick_ref(manifest, args.vocals, ref)
    body: dict[str, Any] = {"engine": ENGINE, "segments": manifest, "ref_wav": str(ref.resolve()),
                            "ref_segment": sid, "ref_snr_db": round(snr, 1) if snr is not None else None}
    if diar is not None:
        body["speakers"] = speakers
        body["diarization"] = {"engine": diar.get("engine"), "model": diar.get("model"), "audio": diar.get("audio"),
                               **{k: v for k, v in (diar_info or {}).items() if k not in ("kept_turns", "raw_turns")}}
    _write_json_atomic(out / "asr.json", body, indent=1)
    for s in manifest:
        log(f"  #{s['segment_id']} {s['speaker_id']} [{s['start_sec']:6.2f}~{s['end_sec']:6.2f}] "
            f"허용 {s['allowed_duration_sec']:.2f}s 목표 {s['target_ko_syllables']}음절 | {s['source_en']}")
    if speakers:
        for k, v in speakers.items():
            log(f"참고 목소리 {k}: {v['ref_sec']}초({v['source']}, 말한 시간 {v['speech_sec']}초) → {v['ref_wav']}")
    else:
        log(f"참고 목소리: 문장 #{sid} (SNR {snr:.1f} dB) → {ref}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
