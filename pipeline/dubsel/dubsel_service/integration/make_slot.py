"""받아쓰기 결과와 16 kHz 목소리 wav 로 01_asr_slot.json 을 만든다.

구간마다 `slot`(말하는 시간, 쉼 목록, 한국어 음절 수 목표·하한·상한, 쉼 표시 원문)을 붙이고 맨 위에 `slot_meta` 를 둔다.
쉼과 말하는 시간은 dubsel 의 C1(음성 검출 + 쉼 덩어리)과 같은 함수로 구하고, 설정은 config/default.yaml 에서
c1 블록만 integration/config/service.yaml 값으로 바꿔 쓴다.

입력은 둘 중 하나:
  --asr 01_asr.json          dubsel 01 형식
  --whisperx whisperx.json   팀 서버 받아쓰기({"segments":[{start,end,text,words:[{start,end,word}]}]}, 시각은 초, 화자 없음)

사용: python make_slot.py --asr 01_asr.json --vocals vocals_16k.wav --out 01_asr_slot.json
      python make_slot.py --whisperx whisperx.json --vocals vocals.wav --out 01_asr_slot.json
"""
import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # dubsel_service/
sys.path.insert(0, str(ROOT))

from dubsel.c1_analysis.analyze import assign_words  # noqa: E402
from dubsel.c1_analysis.audio import load_wav_16k  # noqa: E402
from dubsel.c1_analysis.chunker import NoSpeechError, make_chunks  # noqa: E402
from dubsel.c1_analysis.mask import speech_mask  # noqa: E402
from dubsel.c1_analysis.word_uniform import fill_word_times  # noqa: E402
from dubsel.common.config import _load_yaml, load_config  # noqa: E402
from dubsel.io import adapters  # noqa: E402

SERVICE_YAML = ROOT / "integration" / "config" / "service.yaml"
CALIBRATION = ROOT / "config" / "p0_calibration.json"
SCHEMA = "slot_v2"
SYLLABLE_RULE = "한국어 음절 수 범위(목표·최소·최대): 말하는 시간에 맞춘 값"
SPEECH_RULE = "음성 검출로 실제 소리가 멈춘 쉼을 뺀, 말하는 구간의 길이"


def make_config():
    """default.yaml 에 service.yaml 의 c1 블록을 덮어쓴 설정."""
    return load_config(None, overrides={"c1": _load_yaml(SERVICE_YAML)["c1"]})


def ms_per_syllable(cfg):
    """한국어 한 음절을 읽는 평균 길이(ms)."""
    calib = adapters.load_calibration_file(CALIBRATION, cfg)
    a, b = calib.coef["ko"]
    return a + b * float(calib.fit_stats["ko"]["phon_per_syl"])


def syllable_range(speech_ms, per_syl):
    """(목표, 하한, 상한) 한국어 음절 수."""
    n = speech_ms / per_syl
    return int(math.floor(n + 0.5)), int(math.floor(0.8 * n + 0.5)), int(math.floor(1.25 * n + 0.5))


def segment_slot(seg, wav, cfg, per_syl, counts):
    words = [w.w for w in seg.words]
    slot = {}
    try:
        mask = speech_mask(wav, seg, cfg)
        _eff_start, _eff_end, chunks = make_chunks(mask, seg, cfg)
        timed = fill_word_times(list(seg.words), seg.start_ms, seg.end_ms)
        per_chunk = assign_words(timed, chunks)
        speech = sum(ce - cs for cs, ce, _sp, _pa in chunks)
        pauses = []
        for k, (_cs, _ce, _sp, pause) in enumerate(chunks[:-1]):
            if not per_chunk[k]:
                counts["empty_chunk"] += 1
                continue
            pauses.append({"after_word": per_chunk[k][-1], "pause_ms": int(pause)})
    except NoSpeechError:
        counts["no_speech"] += 1
        speech = seg.end_ms - seg.start_ms
        pauses = []
        slot["note"] = "NO_SPEECH: 음성 검출에서 말소리를 못 찾아 01 구간 길이를 말하는 시간으로 대신함"
    marks, pos = set(), 0
    for p in pauses:                                   # 쉼 앞 단어를 순서대로 찾아 / 를 넣을 자리를 정함
        while pos < len(words) and words[pos] != p["after_word"]:
            pos += 1
        marks.add(pos)
        pos += 1
    tokens = []
    for i, w in enumerate(words):
        tokens.append(w)
        if i in marks:
            tokens.append("/")
    target, low, high = syllable_range(speech, per_syl)
    slot.update({"speech_ms": int(speech), "pauses": pauses, "syl_target": target, "syl_min": low, "syl_max": high,
                 "text_en_pauses": " ".join(tokens)})
    return slot


def _ms(seconds):
    """초를 ms 정수로(반올림)."""
    return round(seconds * 1000)


def whisperx_to_asr(whisperx_path, vocals_path):
    """팀 서버 whisperx.json 을 01_asr.json 형식(dict)으로 바꾼다. 시각이 없는 문장·낱말은 뺀다."""
    data = json.loads(Path(whisperx_path).read_text(encoding="utf-8"))
    segments = []
    for seg in data.get("segments", []):
        if seg.get("start") is None or seg.get("end") is None:
            continue
        words = []
        for w in seg.get("words", []):
            if w.get("start") is None or w.get("end") is None:
                continue
            words.append({"w": str(w.get("word", "")).strip(), "start_ms": _ms(w["start"]), "end_ms": _ms(w["end"]), "aligned": True})
        segments.append({"seg_id": f"s{len(segments) + 1:04d}", "speaker_id": seg.get("speaker") or "SPK_00", "start_ms": _ms(seg["start"]),
                         "end_ms": _ms(seg["end"]), "text": seg.get("text", ""), "words": words})
    return {"schema": "pstts.asr.v1", "clip_id": "clip", "sample_rate": 16000, "vocals_path": Path(vocals_path).name,
            "segments": segments}


def make_slot(asr_path, vocals_path, whisperx_path=None, save_asr=None):
    cfg = make_config()
    per_syl = ms_per_syllable(cfg)
    tmp = None
    if whisperx_path is not None:
        raw = whisperx_to_asr(whisperx_path, vocals_path)
        if save_asr is not None:
            Path(save_asr).parent.mkdir(parents=True, exist_ok=True)
            Path(save_asr).write_text(json.dumps(raw, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        fd, tmp = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        Path(tmp).write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        asr_path = tmp
    else:
        raw = json.loads(Path(asr_path).read_text(encoding="utf-8"))
    try:
        asr = adapters.load_asr(asr_path)
    finally:
        if tmp is not None:
            os.remove(tmp)
    wav = load_wav_16k(vocals_path)
    counts = {"empty_chunk": 0, "no_speech": 0}
    segments = []
    for seg, raw_seg in zip(asr.segments, raw["segments"]):
        out = dict(raw_seg)
        out["slot"] = segment_slot(seg, wav, cfg, per_syl, counts)
        segments.append(out)
    doc = dict(raw)
    doc["slot_meta"] = {"schema": SCHEMA, "syllable_rule": SYLLABLE_RULE, "speech_ms_rule": SPEECH_RULE}
    doc["segments"] = segments
    return doc, counts


def main():
    ap = argparse.ArgumentParser(description="01_asr_slot.json 만들기")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--asr", help="01_asr.json")
    src.add_argument("--whisperx", help="팀 서버 받아쓰기 whisperx.json")
    ap.add_argument("--vocals", required=True, help="목소리 wav(표본율 상관없음, 내부에서 16 kHz 로 바꿈)")
    ap.add_argument("--out", required=True, help="출력 01_asr_slot.json")
    ap.add_argument("--save-asr", default=None, help="(선택) --whisperx 변환 결과 01_asr.json 도 저장")
    a = ap.parse_args()
    doc, counts = make_slot(a.asr, a.vocals, whisperx_path=a.whisperx, save_asr=a.save_asr)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    n_pause = sum(len(s["slot"]["pauses"]) for s in doc["segments"])
    print(f"구간 {len(doc['segments'])}개, 쉼 {n_pause}개, 소리 없음 {counts['no_speech']}개 -> {out}")


if __name__ == "__main__":
    main()
