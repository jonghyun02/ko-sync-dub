"""Regression tests for offline face grouping and speaker assignment."""

import unittest

import numpy as np

from pipeline.lipsync.active_speaker import edit_targets, make_rows
from pipeline.lipsync.context_asd import associate, match_speakers, summarize
from pipeline.lipsync.identity import consolidate
from pipeline.lipsync.voice_groups import cluster, fbank


class ContextTests(unittest.TestCase):
    def test_voice_ids_do_not_use_original_labels(self):
        rows = [{"speaker": k} for k in (9, 4, 3, 9)]
        similarity = np.array([[1, 0.6, 0], [0.6, 1, 0.05], [0, 0.05, 1]])
        cluster(rows, [0, 1, 2], similarity)
        self.assertEqual(rows[0]["speaker"], rows[1]["speaker"])
        self.assertNotEqual(rows[1]["speaker"], rows[2]["speaker"])
        self.assertEqual(rows[3]["speaker"], "single-3")
        x = fbank(np.random.default_rng(5).integers(-200, 200, 16000, dtype=np.int16))
        self.assertEqual(x.shape, (98, 80))
        np.testing.assert_allclose(x.mean(0), 0, atol=1e-5)

    def test_two_estimated_clusters_can_share_one_face(self):
        rows = [
            {"start": 0, "end": 50, "speaker": "a"},
            {"start": 50, "end": 100, "speaker": "b"},
        ]
        index = np.array([[i, 19] for i in range(100)])
        summarize(index, np.full((100, 2), 3.0), {19: 19}, rows)
        associate(rows, estimated=True)
        self.assertEqual([r["selected"] for r in rows], [19, 19])
        # Weak or missing local support must not borrow a strong global prediction.
        rows[1]["speaker"] = "a"
        rows[1]["candidates"][0].update(av=-6.0, visual=-6.0)
        associate(rows, estimated=True)
        self.assertIsNone(rows[1]["selected"])

    def test_cannot_link_is_transitive(self):
        # 0 and 2 co-occur. Even a shared strong match to 1 cannot merge them.
        index = np.array([[0, 0], [0, 2], [1, 1]])
        groups = consolidate(index, [(0.87, 0, 1), (0.78, 2, 1)])
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])
        self.assertEqual(consolidate(index, []), {0: 0, 1: 1, 2: 2})
        self.assertEqual(consolidate(np.empty((0, 2)), []), {})

    def test_assignment_has_explicit_abstention_and_no_duplicate_faces(self):
        votes = {
            ("alice", 0): 4.0,
            ("alice", 1): 3.0,
            ("bob", 0): 3.0,
            ("bob", 1): 0.2,
            ("unknown", 1): 0.5,
        }
        self.assertEqual(match_speakers(votes, 1.0), {"alice": 1, "bob": 0})
        self.assertEqual(match_speakers({}, 1.0), {})
        self.assertEqual(match_speakers({("speaker", 42): 1.0}, 1.0), {})

    def test_short_turn_can_inherit_but_not_fill_missing_frames(self):
        segments = [
            {"start_sec": 0.0, "end_sec": 2.0, "speaker_id": "A"},
            {"start_sec": 2.0, "end_sec": 2.4, "speaker_id": "A"},
        ]
        shots = np.zeros(60, dtype=int)
        pcm = np.arange(60 * 640, dtype=np.int16)
        rows = make_rows(segments, 60, 0, shots, pcm)
        index = np.array([[i, 0 if i < 50 else 1] for i in range(60) if i != 54])
        groups = {0: 0, 1: 0}
        scores = np.full((len(index), 2), 4.0)
        scores[50:] = np.nan
        summarize(index, scores, groups, rows)
        associate(rows)
        self.assertEqual([r["selected"] for r in rows], [0, 0])
        data = {
            "index": index,
            "boxes": np.ones((len(index), 4)),
            "landmarks": np.zeros((len(index), 106, 2)),
        }
        result = edit_targets(rows, data, groups, segments, 0, np.ones(60 * 640))
        self.assertNotIn(54, result)
        self.assertIn(55, result)
        self.assertNotEqual(result[49][0], result[50][0])
        self.assertFalse(
            edit_targets(rows, data, groups, segments, 0, np.zeros(60 * 640))
        )

    def test_silence_overlap_and_missing_identity(self):
        segments = [
            {"start_sec": 0.0, "end_sec": 2.0, "speaker_id": "A"},
            {"start_sec": 1.0, "end_sec": 3.0, "speaker_id": "B"},
        ]
        shots = np.repeat([0, 1], [12, 63])
        rows = make_rows(segments, 75, 0, shots, np.zeros(75 * 640))
        self.assertEqual(
            [(r["start"], r["end"]) for r in rows], [(0, 12), (12, 25), (50, 75)]
        )
        index = np.array([[i, 0] for i in range(75)])
        summarize(index, np.ones((75, 2)), {0: 0}, rows)
        self.assertFalse(associate(rows))
        self.assertTrue(all(r["selected"] is None for r in rows))

    def test_reject_low_evidence_and_unseen_face(self):
        rows = [
            {"start": 0, "end": 60, "speaker": 0},
            {"start": 60, "end": 100, "speaker": 0},
            {"start": 100, "end": 150, "speaker": "other"},
        ]
        index = np.array([[i, int(i >= 60)] for i in range(150)])
        scores = np.full((150, 2), -5.0)
        scores[:60] = 5.0
        summarize(index, scores, {0: 0, 1: 1}, rows)
        associate(rows)
        self.assertEqual([r["selected"] for r in rows], [0, None, None])
        self.assertEqual(rows[1]["reason"], "not_visible")
        self.assertEqual(rows[2]["reason"], "unassigned")


if __name__ == "__main__":
    unittest.main()
