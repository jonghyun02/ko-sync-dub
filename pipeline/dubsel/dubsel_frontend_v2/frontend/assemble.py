"""전단 결과 -> dubsel 입력 `01_asr.json`(pstts.asr.v1) 조립 + 불변식 검사.

형식은 dubsel/io/schemas.py(AsrFile)를 읽기 전용으로 따릅니다:
  schema, clip_id, sample_rate, vocals_path, segments[{seg_id, speaker_id, start_ms, end_ms, text,
  words[{w, start_ms, end_ms}]}]
vocals_path 는 01_asr.json 이 있는 폴더 기준 상대 경로입니다(dubsel 이 01 파일 옆에서 찾습니다).
"""
from pathlib import Path

ASR_SCHEMA = "pstts.asr.v1"
SAMPLE_RATE = 16000


def clip_id_from_path(video_path) -> str:
    stem = Path(str(video_path)).stem
    return stem if stem else "clip"


def build_asr_v1(clip_id: str, segments: list[dict], vocals_path: str, sample_rate: int = SAMPLE_RATE) -> dict:
    out = []
    for s in segments:
        # aligned: 정렬기가 준 원래 값(없으면 true). 시각은 바꾸지 않습니다(추가 필드).
        words = [{"w": w["word"].strip(), "start_ms": w["start_ms"], "end_ms": w["end_ms"],
                  "aligned": bool(w.get("aligned", True))} for w in s["words"]]
        out.append({"seg_id": s["seg_id"], "speaker_id": s["speaker_id"], "start_ms": s["start_ms"],
                    "end_ms": s["end_ms"], "text": s["text"], "words": words})
    return {"schema": ASR_SCHEMA, "clip_id": clip_id, "sample_rate": sample_rate,
            "vocals_path": vocals_path, "segments": out}


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _check(id_, name, bad: list[str]) -> dict:
    return {"id": id_, "name": name, "ok": not bad, "detail": "; ".join(bad[:5]) if bad else ""}


def check_invariants(doc: dict, duration_ms: int, vocals_exists: bool, vocals_sr) -> list[dict]:
    """계산한 결과만 반환합니다(고정값 없음). 항목:
    I0 구간 1개 이상 / I1 정수 ms·start<=end·음수 없음 / I2 단어 순서 / I3 단어가 구간 안 /
    I4 구간 시간 순·비겹침 / I5 seg_id 유일 / I6 영상 길이 이내 / I7 vocals wav 존재·16 kHz."""
    segs = doc.get("segments", [])
    i0, i1, i2, i3, i4, i5, i6 = [], [], [], [], [], [], []
    if not segs:
        i0.append("구간이 0개")
    seen = set()
    prev = None
    for s in segs:
        sid = s["seg_id"]
        for k in ("start_ms", "end_ms"):
            if not _is_int(s[k]) or s[k] < 0:
                i1.append(f"{sid}.{k}={s[k]!r}")
        if _is_int(s["start_ms"]) and _is_int(s["end_ms"]) and s["end_ms"] < s["start_ms"]:
            i1.append(f"{sid}: end<start")
        if sid in seen:
            i5.append(f"{sid} 중복")
        seen.add(sid)
        if s["end_ms"] > duration_ms:
            i6.append(f"{sid}.end_ms={s['end_ms']} > {duration_ms}")
        if prev is not None and s["start_ms"] < prev["end_ms"]:
            i4.append(f"{prev['seg_id']}~{sid} 겹침 ({prev['end_ms']} > {s['start_ms']})")
        prev = s
        pw = None
        for w in s["words"]:
            for k in ("start_ms", "end_ms"):
                if not _is_int(w[k]) or w[k] < 0:
                    i1.append(f"{sid} 단어 {w['w']!r}.{k}={w[k]!r}")
            if w["end_ms"] < w["start_ms"] or (pw is not None and w["start_ms"] < pw["start_ms"]):
                i2.append(f"{sid} 단어 {w['w']!r} 순서/길이 오류")
            if w["start_ms"] < s["start_ms"] or w["end_ms"] > s["end_ms"]:
                i3.append(f"{sid} 단어 {w['w']!r} 구간 밖")
            pw = w
    i7 = []
    if not vocals_exists:
        i7.append(f"vocals wav 없음: {doc.get('vocals_path')}")
    elif vocals_sr != SAMPLE_RATE:
        i7.append(f"vocals 표본률 {vocals_sr} != {SAMPLE_RATE}")
    return [_check("I0", "구간 1개 이상", i0), _check("I1", "정수 ms, 음수 없음, start<=end", i1),
            _check("I2", "단어 순서", i2), _check("I3", "단어가 구간 안", i3),
            _check("I4", "구간 시간순·비겹침", i4), _check("I5", "seg_id 유일", i5),
            _check("I6", "영상 길이 이내", i6), _check("I7", "vocals wav 16 kHz", i7)]


def _flat_words(segments):
    return [w for s in segments for w in s["words"]]


def unaligned_ratio(segments: list[dict]) -> float:
    ws = _flat_words(segments)
    return sum(1 for w in ws if not w.get("aligned", True)) / len(ws) if ws else 0.0


def per_segment_unaligned(segments: list[dict]) -> dict[str, float]:
    return {s["seg_id"]: (sum(1 for w in s["words"] if not w.get("aligned", True)) / len(s["words"])
                          if s["words"] else 0.0) for s in segments}
