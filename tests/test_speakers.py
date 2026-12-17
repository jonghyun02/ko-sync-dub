"""pipeline/speakers.py 규칙 시험(외부 라이브러리 없음). 실행: python -m pytest tests/test_speakers.py -q"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.speakers import assign_and_split, exclusive_windows, speech_by_speaker  # noqa: E402


def W(word, a, b):
    return {"word": word, "start": a, "end": b}


def S(words):
    ts = [w for w in words if w["start"] is not None]
    return {"start": ts[0]["start"], "end": ts[-1]["end"], "text": " ".join(w["word"] for w in words), "words": words}


def D(*segs):
    return {"segments": [{"start": a, "end": b, "speaker": s} for a, b, s in segs]}


def test_short_answer_at_end_is_kept():
    det = [S([W("You", 0.0, 0.3), W("ready?", 0.35, 0.8), W("Yes.", 1.0, 1.3)])]
    rows, info = assign_and_split(det, D((0.0, 0.85, "spk0"), (0.95, 1.4, "spk1")), max_speakers=2)
    assert [r["speaker"] for r in rows] == ["SPEAKER_00", "SPEAKER_01"]
    assert [r["text"] for r in rows] == ["You ready?", "Yes."]
    assert info["split_sentences"] == 1


def test_short_answer_at_start_is_kept():
    det = [S([W("Yes.", 0.0, 0.3), W("You", 0.5, 0.7), W("ready?", 0.75, 1.1)])]
    rows, _ = assign_and_split(det, D((0.0, 0.35, "spk0"), (0.45, 1.2, "spk1")), max_speakers=2)
    assert [r["text"] for r in rows] == ["Yes.", "You ready?"]
    assert rows[0]["speaker"] != rows[1]["speaker"]


def test_inner_interjection_with_strong_evidence_is_kept():
    det = [S([W("I", 0.0, 0.2), W("think", 0.25, 0.5), W("No!", 0.6, 0.9), W("so", 1.0, 1.2), W("too", 1.25, 1.5)])]
    rows, _ = assign_and_split(det, D((0.0, 0.55, "spk0"), (0.58, 0.95, "spk1"), (0.98, 1.6, "spk0")), max_speakers=2)
    assert [r["speaker"] for r in rows] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]


def test_inner_boundary_jitter_is_smoothed():
    # B 는 다른 문장에서 충분히 말해 화자로 남고, 이 문장 가운데 "so" 는 B 구간과 조금만(근거 약함) 겹침 → A 로 다듬음
    det = [S([W("I", 0.0, 0.2), W("think", 0.25, 0.6), W("so", 0.65, 0.9), W("too", 0.95, 1.2)]),
           S([W("Right", 3.0, 3.5), W("then", 3.6, 4.0)])]
    diar = D((0.0, 0.66, "spk0"), (0.66, 0.76, "spk1"), (0.84, 1.3, "spk0"), (2.9, 4.1, "spk1"))
    from pipeline import speakers as SP
    turns = SP.load_turns(diar)
    names, _ = SP.select_speakers(turns, det, 2)
    kept = {names[k]: turns[k] for k in names}
    raw, ev = SP._assign_words(det[0]["words"], kept, None)
    assert raw == ["SPEAKER_00", "SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]  # 다듬기 전에는 A-B-A
    rows, _ = assign_and_split(det, diar, max_speakers=2)
    assert rows[0]["speaker"] == "SPEAKER_00" and rows[0]["text"] == "I think so too"


def test_fake_channel_without_words_is_dropped():
    det = [S([W("Hello", 0.0, 0.4), W("there", 0.5, 0.9)])]
    rows, info = assign_and_split(det, D((0.0, 1.0, "spk0"), (2.0, 6.0, "spk1")), max_speakers=2)
    assert info["speakers"] == ["SPEAKER_00"] and "spk1" in info["dropped"]
    assert rows[0]["speaker"] == "SPEAKER_00"


def test_cap_to_two_keeps_real_short_speaker():
    det = [S([W("a", 0, 1), W("b", 1, 2), W("c", 2, 3)]), S([W("Yes.", 4.0, 4.5)]), S([W("d", 6, 7)])]
    diar = D((0, 3, "spk0"), (4.0, 4.5, "spk1"), (6, 7, "spk0"), (6.2, 6.4, "spk2"))
    rows, info = assign_and_split(det, diar, max_speakers=2)
    assert info["speakers"] == ["SPEAKER_00", "SPEAKER_01"]
    assert rows[1]["speaker"] == "SPEAKER_01"
    assert "spk2" in info["dropped"]


def test_text_mismatch_is_not_split():
    seg = S([W("You", 0.0, 0.3), W("Yes.", 1.0, 1.3)])
    seg["text"] = "You 42 Yes."  # 낱말에 없는 글자가 원문에 있음
    rows, _ = assign_and_split([seg], D((0.0, 0.5, "spk0"), (0.9, 1.4, "spk1")), max_speakers=2)
    assert len(rows) == 1 and rows[0]["text"] == "You 42 Yes."


def test_untimed_words_inherit():
    det = [S([W("Hi", 0.0, 0.3), W("1990", None, None), W("ok", 0.6, 0.9)])]
    rows, _ = assign_and_split(det, D((0.0, 1.0, "spk0")), max_speakers=2)
    assert len(rows) == 1 and rows[0]["speaker"] == "SPEAKER_00"


def _refs(det, diar):
    rows, info = assign_and_split(det, diar, max_speakers=2)
    raw = {k: [tuple(x) for x in v] for k, v in info["raw_turns"].items()}
    return rows, info, {spk: exclusive_windows(rows, raw, info["channel_of"][spk], spk) for spk in info["speakers"]}


def test_speech_and_windows():
    det = [S([W("You", 0.0, 0.3), W("ready?", 0.35, 0.8), W("Yes.", 1.0, 1.3)])]
    rows, info, wins = _refs(det, D((0.0, 0.85, "spk0"), (0.95, 1.4, "spk1")))
    sp = speech_by_speaker(rows)
    assert abs(sp["SPEAKER_00"] - 0.75) < 1e-6 and abs(sp["SPEAKER_01"] - 0.3) < 1e-6
    assert wins["SPEAKER_01"] == [(1.0, 1.3)]


def test_short_answer_float_edge_keeps_own_ref():
    # 2.3 - 2.0 같은 부동소수 오차로 화자 선택과 참고 구간이 어긋나지 않음
    det = [S([W("a", 0.0, 1.0), W("b", 1.0, 1.9)]), S([W("Yes.", 2.0, 2.3)])]
    rows, info, wins = _refs(det, D((0.0, 1.95, "spk0"), (2.0, 2.3, "spk1")))
    assert info["speakers"] == ["SPEAKER_00", "SPEAKER_01"]
    assert wins["SPEAKER_01"] == [(2.0, 2.3)]


def test_two_tiny_answers_both_kept_for_ref():
    det = [S([W("a", 0.0, 1.0), W("b", 1.0, 1.9)]), S([W("Yes.", 2.0, 2.2)]), S([W("c", 2.5, 2.9)]), S([W("No.", 3.0, 3.2)])]
    rows, info, wins = _refs(det, D((0.0, 1.95, "spk0"), (2.0, 2.2, "spk1"), (2.45, 2.95, "spk0"), (3.0, 3.2, "spk1")))
    assert wins["SPEAKER_01"] == [(2.0, 2.2), (3.0, 3.2)]


def test_dropped_channel_not_in_refs():
    det = [S([W("a", 0.0, 1.5), W("b", 1.5, 3.0)]), S([W("c", 4.0, 5.0), W("d", 5.0, 6.0)]), S([W("e", 9.0, 9.4)])]
    diar = D((0.0, 3.0, "spk0"), (4.0, 6.0, "spk1"), (9.0, 10.0, "spk2"), (9.0, 9.2, "spk0"))
    rows, info, wins = _refs(det, diar)
    assert "spk2" in info["dropped"]
    for spk, ws in wins.items():
        assert all(b <= 9.0 or a >= 10.0 for a, b in ws), (spk, ws)


def test_untimed_sentence_uses_sentence_span():
    det = [S([W("Hi", 0.0, 1.0)]),
           {"start": 2.0, "end": 3.0, "text": "1990", "words": [W("1990", None, None)]},
           S([W("Yes", 3.0, 4.0)])]
    rows, _ = assign_and_split(det, D((0.0, 1.0, "spk0"), (2.0, 4.0, "spk1")), max_speakers=2)
    assert [r["speaker"] for r in rows] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_01"]


def test_leading_untimed_word_joins_its_sentence_speaker():
    det = [S([W("Hi", 0.0, 1.0)]),
           {"start": 2.0, "end": 3.0, "text": "1990 now", "words": [W("1990", None, None), W("now", 2.5, 3.0)]}]
    rows, _ = assign_and_split(det, D((0.0, 1.0, "spk0"), (2.0, 3.0, "spk1")), max_speakers=2)
    assert len(rows) == 2 and rows[1]["speaker"] == "SPEAKER_01" and rows[1]["text"] == "1990 now"


def test_majority_on_mismatch_is_deterministic():
    seg = S([W("You", 0.0, 0.3), W("Yes.", 1.0, 1.3)])
    seg["text"] = "You 42 Yes."
    out = set()
    for _ in range(5):
        rows, _ = assign_and_split([dict(seg)], D((0.0, 0.5, "spk0"), (0.9, 1.4, "spk1")), max_speakers=2)
        out.add(rows[0]["speaker"])
    assert len(out) == 1  # 동률이어도 늘 같은 결과


def test_selection_and_refs_use_same_pieces():
    # B 의 혼자 말한 조각: 0.18초 하나 + 0.04초 셋(50ms 이하는 참고 음성에 못 씀) → 쓸 수 있는 건 0.18초뿐이라 화자로 안 침
    det = [S([W("a", 0.0, 1.0), W("b", 1.0, 2.0)]),
           S([W("x", 3.0, 3.18), W("y", 3.3, 3.34), W("z", 3.5, 3.54), W("w", 3.7, 3.74)])]
    diar = D((0.0, 2.0, "spk0"), (3.0, 3.18, "spk1"), (3.3, 3.34, "spk1"), (3.5, 3.54, "spk1"), (3.7, 3.74, "spk1"))
    rows, info, wins = _refs(det, diar)
    assert info["speakers"] == ["SPEAKER_00"]
