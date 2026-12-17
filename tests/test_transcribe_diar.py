"""transcribe.py 의 화자 분리 경로를 WhisperX 없이 시험합니다(받아쓰기 함수만 가짜로 바꿈).
필요: numpy, soundfile. 실행: python -m pytest tests/test_transcribe_diar.py -q"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

sf = pytest.importorskip("soundfile")

from pipeline import transcribe as T  # noqa: E402


def W(word, a, b):
    return {"word": word, "start": a, "end": b}


DETAIL = [
    {"start": 0.5, "end": 6.0, "text": "So tell me about the project you started last year in Berlin. Sure.",
     "words": [W(w, 0.5 + i * 0.42, 0.5 + i * 0.42 + 0.38) for i, w in enumerate(
         "So tell me about the project you started last year in Berlin.".split())] + [W("Sure.", 5.7, 6.0)]},
    {"start": 6.4, "end": 11.0, "text": "It began as a small experiment with two friends.",
     "words": [W(w, 6.4 + i * 0.5, 6.4 + i * 0.5 + 0.45) for i, w in enumerate(
         "It began as a small experiment with two friends.".split())]},
    {"start": 11.5, "end": 12.0, "text": "Wow.", "words": [W("Wow.", 11.5, 12.0)]},
]
DIAR = {"engine": "test", "model": "test", "segments": [
    {"start": 0.4, "end": 5.6, "speaker": "spk0"},
    {"start": 5.65, "end": 11.1, "speaker": "spk1"},
    {"start": 11.4, "end": 12.1, "speaker": "spk0"},
    {"start": 13.0, "end": 14.0, "speaker": "spk2"},  # 낱말 없는 가짜 채널(웃음 등)
]}


def _run(tmp_path, monkeypatch, with_diar):
    sr = 44100
    t = np.arange(int(14.5 * sr)) / sr
    vocals = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    v = tmp_path / "vocals.wav"
    sf.write(str(v), vocals, sr)
    work = tmp_path / "work"
    monkeypatch.setattr(T, "transcribe", lambda *a, **k: ([], [dict(d) for d in DETAIL]))
    argv = ["transcribe.py", "--audio", str(v), "--vocals", str(v), "--work", str(work), "--device", "cpu"]
    if with_diar:
        dj = tmp_path / "diar.json"
        dj.write_text(json.dumps(DIAR), encoding="utf-8")
        argv += ["--diar", str(dj)]
    monkeypatch.setattr(sys, "argv", argv)
    assert T.main() == 0
    asr = json.loads((work / "s2_asr" / "asr.json").read_text(encoding="utf-8"))
    wx = json.loads((work / "s2_asr" / "whisperx.json").read_text(encoding="utf-8"))
    return work, asr, wx


def test_diar_split_and_alignment(tmp_path, monkeypatch):
    work, asr, wx = _run(tmp_path, monkeypatch, True)
    segs = asr["segments"]
    assert [s["speaker_id"] for s in segs] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_01", "SPEAKER_00"]
    assert segs[1]["source_en"] == "Sure."
    assert segs[1]["target_ko_syllables"] >= 2 and segs[1]["target_ko_syllables"] < 6
    # whisperx.json 과 asr.json 이 줄 번호·글·화자로 하나씩 짝
    assert [d["segment_id"] for d in wx["segments"]] == [s["segment_id"] for s in segs]
    assert [d["text"] for d in wx["segments"]] == [s["source_en"] for s in segs]
    assert [d["speaker"] for d in wx["segments"]] == [s["speaker_id"] for s in segs]
    # 화자별 참고 목소리, 가짜 채널은 버림
    assert set(asr["speakers"]) == {"SPEAKER_00", "SPEAKER_01"}
    assert "spk2" in asr["diarization"]["dropped"]
    for spk, info in asr["speakers"].items():
        assert Path(info["ref_wav"]).is_file() and info["windows"]
    refs = json.loads((work / "s2_refs" / "speaker_refs.json").read_text(encoding="utf-8"))
    # SPEAKER_01 의 참고 구간은 SPEAKER_00 구간과 겹치지 않음
    for a, b in refs["SPEAKER_01"]["windows"]:
        assert a >= 5.6 and b <= 11.4


def test_no_diar_keeps_old_behaviour(tmp_path, monkeypatch):
    work, asr, wx = _run(tmp_path, monkeypatch, False)
    assert {s["speaker_id"] for s in asr["segments"]} == {"SPEAKER_00"}
    assert len(asr["segments"]) == 3 and "speakers" not in asr
    assert (work / "s2_refs" / "ref_SPEAKER_00.wav").is_file()


def test_speaker_change_at_video_end_keeps_both_lines():
    rows = [{"start": 2.0, "end": 2.996, "text": "A line", "speaker": "SPEAKER_00", "words": []},
            {"start": 2.996, "end": 3.0, "text": "B", "speaker": "SPEAKER_01", "words": []}]
    man, det = T.build_manifest(rows, audio_duration_sec=3.0, min_syllables=2, return_detail=True)
    assert [m["speaker_id"] for m in man] == ["SPEAKER_00", "SPEAKER_01"]
    assert 0 <= man[0]["start_sec"] < man[0]["end_sec"] <= man[1]["start_sec"] < man[1]["end_sec"] <= 3.0
    assert [d["start"] for d in det] == [m["start_sec"] for m in man]


def test_speaker_change_at_video_end_tight_previous_line():
    for prev_start in (2.0, 2.9, 2.95, 2.99):
        rows = [{"start": prev_start, "end": 2.996, "text": "A line", "speaker": "SPEAKER_00", "words": []},
                {"start": 2.996, "end": 3.0, "text": "B", "speaker": "SPEAKER_01", "words": []}]
        man, det = T.build_manifest(rows, audio_duration_sec=3.0, min_syllables=2, return_detail=True)
        assert len(man) == len(det)
        last = 0.0
        for m in man:
            assert last <= m["start_sec"] < m["end_sec"] <= 3.0, (prev_start, man)
            last = m["end_sec"]
