"""C1 분석 진입점: vocals.wav + 01 (+ TextGrid) -> 03_analysis."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from ..common.errors import InvariantError
from ..common.rounding import fix_float
from ..common.runlog import current_run
from ..common.types import AsrWord, EnChunk, SegmentAnalysis
from ..units.count import count_en
from . import textgrid_reader, timeline_en, word_uniform
from .audio import load_wav_16k
from .chunker import NoSpeechError, make_chunks
from .mask import speech_mask


def _dedup(items: list) -> list:
    seen, out = set(), []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def assign_words(words: list[tuple[str, int, int]], chunks: list[tuple[int, int, int, int]]) -> list[list[str]]:
    """단어 중간 시각이 덩어리 [start, end) 안이면 그 덩어리, 쉼 안이거나 유효 구간 밖이면 가까운 덩어리(같으면 앞).

    중간 시각은 2배 값(s + e)으로 비교해 정수만 씁니다.
    """
    out: list[list[str]] = [[] for _ in chunks]
    for w, s, e in words:
        mid2 = s + e
        best, best_d = 0, None
        for k, (cs, ce, _sp, _pa) in enumerate(chunks):
            if 2 * cs <= mid2 < 2 * ce:
                best, best_d = k, 0
                break
            d = 2 * cs - mid2 if mid2 < 2 * cs else mid2 - 2 * ce + 1  # 끝(미포함)쪽 거리는 1 더해 동점 시 앞쪽
            if best_d is None or d < best_d:
                best, best_d = k, d
        out[best].append(w)
    return out


def analyze_segment(asr_seg, wav_16k, cfg, phones=None) -> SegmentAnalysis:
    """세그먼트 하나를 분석합니다. NO_SPEECH 이면 NoSpeechError.

    phones 가 주어지면(TextGrid) align_method = "mfa", 없으면 word_uniform.
    """
    frame_ms = int(cfg.frame_ms)
    warnings: list[str] = []
    mask = speech_mask(wav_16k, asr_seg, cfg)
    eff_start, eff_end, raw_chunks = make_chunks(mask, asr_seg, cfg)

    words = list(asr_seg.words) or [AsrWord(t, None, None) for t in asr_seg.text.split()]
    timed = word_uniform.fill_word_times(words, asr_seg.start_ms, asr_seg.end_ms)
    per_chunk_words = assign_words(timed, raw_chunks)

    if phones is None:
        method = "word_uniform"
        phones = word_uniform.phones_from_words(words, cfg, asr_seg.start_ms, asr_seg.end_ms)
    else:
        method = "mfa"
        phones = list(phones)

    chunks: list[EnChunk] = []
    for k, ((cs, ce, speech, pause), ws) in enumerate(zip(raw_chunks, per_chunk_words)):
        syll = phon = 0
        for w in ws:
            s, p = count_en(w, warnings)
            syll, phon = syll + s, phon + p
        target = ce - cs
        tokens = timeline_en.build_frames(phones, cs, target, cfg)
        chunks.append(EnChunk(idx=k, start_ms=cs, end_ms=ce, target_ms=target, speech_ms=speech,
                              pause_after_ms=pause, en_syll=syll, en_phon=phon, words=list(ws),
                              frames=timeline_en.encode_frames(tokens)))

    seg_syll, seg_phon = count_en(asr_seg.text, warnings)
    return SegmentAnalysis(
        seg_id=asr_seg.seg_id, speaker_id=asr_seg.speaker_id, start_ms=asr_seg.start_ms, end_ms=asr_seg.end_ms,
        text_en=asr_seg.text, eff_start_ms=eff_start, eff_end_ms=eff_end,
        lead_ms=eff_start - asr_seg.start_ms, trail_ms=asr_seg.end_ms - eff_end, align_method=method,
        en_syll=seg_syll, en_phon=seg_phon, k_total_ms=sum(c.target_ms for c in chunks),
        n_pauses=len(chunks) - 1, chunks=chunks, warnings=_dedup(warnings))


def _read_textgrid_phones(textgrid_dir, seg, cfg) -> tuple[Optional[list], Optional[str]]:
    """-> (음소 목록, 실패 이유). TextGrid 가 없거나 읽기 실패면 (None, 이유)."""
    p = Path(textgrid_dir) / f"{seg.seg_id}.TextGrid"
    try:
        text = p.read_text(encoding="utf-8")
        phones = textgrid_reader.read_phones(text, seg.start_ms)
        if not any(lab for lab, _s, _e in phones):
            raise textgrid_reader.TextGridError("음소 라벨이 모두 비어 있음")
        return phones, None
    except (OSError, UnicodeDecodeError, textgrid_reader.TextGridError) as e:
        return None, f"{type(e).__name__}: {e}"


def analyze_clip(asr, wav_path, cfg, textgrid_dir=None) -> tuple[list[SegmentAnalysis], list[dict]]:
    """클립 전체 분석. -> (분석 결과, skipped 목록). 세그먼트 오류는 기록하고 그 세그먼트만 건너뜁니다."""
    wav = wav_path if isinstance(wav_path, np.ndarray) else load_wav_16k(wav_path)
    use_tg = textgrid_dir is not None and str(cfg.c1.align.method) == "mfa"
    rc = current_run()
    results: list[SegmentAnalysis] = []
    skipped: list[dict] = []

    def one(seg):
        phones, reason = (None, None)
        if use_tg:
            phones, reason = _read_textgrid_phones(textgrid_dir, seg, cfg)
            if phones is None and str(cfg.c1.align.fallback) != "word_uniform":
                raise RuntimeError(f"{seg.seg_id}: TextGrid 읽기 실패이고 대체 정렬이 꺼져 있음: {reason}")
        try:
            sa = analyze_segment(seg, wav, cfg, phones)
        except NoSpeechError:
            return None, "NO_SPEECH"
        if reason:
            sa.warnings.append(f"ALIGN_FALLBACK:{reason}")
        return sa, None

    for seg in asr.segments:
        out = (None, None)
        if rc is not None:
            ctx = rc.item(seg_id=seg.seg_id, catch=True, text=seg.text, start_ms=seg.start_ms, end_ms=seg.end_ms)
            with ctx:
                out = one(seg)
            if ctx.failed:
                skipped.append({"seg_id": seg.seg_id, "reason": f"ERROR:{type(ctx.error).__name__}"})
                continue
        else:
            try:
                out = one(seg)
            except Exception as e:
                skipped.append({"seg_id": seg.seg_id, "reason": f"ERROR:{type(e).__name__}"})
                continue
        sa, why = out
        if sa is None:
            skipped.append({"seg_id": seg.seg_id, "reason": why})
            if rc is not None and why == "NO_SPEECH":
                rc.warn("NO_SPEECH", f"{seg.seg_id}: 말소리 프레임 없음", seg_id=seg.seg_id)
        else:
            results.append(sa)
            if rc is not None:
                for w in sa.warnings:
                    rc.warn(w.split(":", 1)[0], f"{seg.seg_id}: {w}", seg_id=seg.seg_id)
    return results, skipped


def analysis_to_dict(clip_id: str, cfg, segs: list[SegmentAnalysis], skipped: Optional[list[dict]] = None) -> dict:
    """03_analysis.json 내용(dict). frames = [kind, o, r, n_frames]."""
    digits = int(cfg.output.float_digits)

    def fr(tok, n):
        return [tok.kind, tok.o, None if tok.r is None else fix_float(tok.r, digits), n]

    data = {"schema": f"{cfg.output.schema_prefix}.analysis.v1", "clip_id": clip_id, "config_hash": cfg.config_hash,
            "unit_counter_version": str(cfg.units.version), "segments": []}
    for s in segs:
        data["segments"].append({
            "seg_id": s.seg_id, "speaker_id": s.speaker_id, "start_ms": s.start_ms, "end_ms": s.end_ms,
            "text_en": s.text_en, "eff_start_ms": s.eff_start_ms, "eff_end_ms": s.eff_end_ms,
            "lead_ms": s.lead_ms, "trail_ms": s.trail_ms, "align_method": s.align_method,
            "en_syll": s.en_syll, "en_phon": s.en_phon, "k_total_ms": s.k_total_ms, "n_pauses": s.n_pauses,
            "chunks": [{"idx": c.idx, "start_ms": c.start_ms, "end_ms": c.end_ms, "target_ms": c.target_ms,
                        "speech_ms": c.speech_ms, "pause_after_ms": c.pause_after_ms, "en_syll": c.en_syll,
                        "en_phon": c.en_phon, "words": list(c.words),
                        "frames": [fr(t, n) for t, n in c.frames]} for c in s.chunks],
            "warnings": list(s.warnings)})
    if skipped:
        data["skipped"] = list(skipped)
    return data


def write_analysis(path, clip_id: str, cfg, segs: list[SegmentAnalysis], skipped: Optional[list[dict]] = None) -> dict:
    """스키마·불변식(io/invariants)을 검사하고 통과하면 저장합니다. 위반이 있으면 InvariantError(저장 안 함)."""
    from ..io import invariants, schemas

    data = analysis_to_dict(clip_id, cfg, segs, skipped)
    model, problems = schemas.validate_data(data)
    if model is not None:
        problems = problems + invariants.check_analysis(model, cfg=cfg)
    if problems:
        raise InvariantError("03 저장 거부: " + "; ".join(problems[:10]), violations=problems)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return data


def summarize(data: dict) -> list[dict]:
    """보고용 요약: 세그먼트별 n_pauses, 덩어리 target_ms, 프레임 kind 비율."""
    rows = []
    for s in data["segments"]:
        cnt = {"V": 0, "B": 0, "N": 0, "S": 0}
        for c in s["chunks"]:
            for kind, _o, _r, n in c["frames"]:
                cnt[kind] += n
        tot = sum(cnt.values()) or 1
        rows.append({"seg_id": s["seg_id"], "n_pauses": s["n_pauses"], "align_method": s["align_method"],
                     "targets": [c["target_ms"] for c in s["chunks"]],
                     "kind_ratio": {k: fix_float(v / tot, 3) for k, v in cnt.items()}})
    return rows


__all__ = ["analyze_segment", "analyze_clip", "write_analysis", "analysis_to_dict", "summarize", "assign_words",
           "NoSpeechError"]
