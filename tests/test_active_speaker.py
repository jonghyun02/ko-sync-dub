"""Run with python -m unittest discover -s tests -p test_active_speaker.py."""
import unittest

import numpy as np
from pipeline.lipsync.active_speaker import choose, link, windows, iou, learn_map, route
from pipeline.lipsync.face_tracks import assign


class SpeakerTests(unittest.TestCase):
    def test_pan_and_ambiguous_crossing(self):
        a = np.array([0,0,20,20])
        b = a + [100,0,100,0]
        shift = [15,0,15,0]
        self.assertEqual(assign({1:a,2:b}, [b+shift,a+shift], 3, None, iou), ([2,1],3))
        matrix = np.array([[1,0,15],[0,1,0]])
        self.assertEqual(assign({1:a}, [a+shift], 2, matrix, iou), ([1],2))
        self.assertEqual(assign({1:a,2:a}, [a], 3, None, iou), ([3],4))

    def test_mapping_requires_independent_evidence(self):
        row = dict(shot=0, speaker="A", turn=1, candidates=[
            dict(id=7, raw=1, delta=.3), dict(id=2, raw=-2, delta=.1)])
        self.assertFalse(learn_map([row, row]))
        self.assertFalse(learn_map([row, dict(row, turn=2, shot=1)]))
        rows = [row, dict(row, turn=2)]
        mapping = learn_map(rows)
        self.assertEqual(mapping, {(0,"A"):7})
        self.assertFalse(learn_map(rows + [dict(r, speaker="B") for r in rows]))
        weak = dict(row, candidates=[dict(id=7, raw=-.7, delta=0), row["candidates"][1]])
        self.assertIsNone(route(weak, mapping)[0])
        self.assertIsNone(route(row, {(0,"A"):2})[0])
        self.assertIsNone(route(dict(row, candidates=[]), mapping)[0])
        self.assertEqual(route(row, mapping)[0], 7)

    def test_overlapping_or_missing_speech_is_not_assigned(self):
        segments = [dict(start_sec=0, end_sec=2), dict(start_sec=1, end_sec=3)]
        self.assertEqual([(a,b) for a,b,_ in windows(segments, 100, 0)], [(0,25),(50,75)])

    def test_trim_and_bound_long_turns(self):
        segments = [dict(start_sec=0, end_sec=14)]
        spans = [(a,b) for a,b,_ in windows(segments, 300, 3)]
        self.assertEqual(spans, [(0,92),(92,184),(184,275)])

    def test_disambiguation_and_abstention(self):
        self.assertIsNone(choose([]))
        self.assertIsNone(choose([dict(id=0, raw=-2, delta=.4)]))
        self.assertIsNone(choose([dict(id=0, raw=2, delta=.02)]))
        self.assertIsNone(choose([dict(id=0, raw=2, delta=.34),dict(id=1, raw=2, delta=.31)]))
        self.assertEqual(choose([dict(id=0, raw=2, delta=.1),dict(id=1, raw=1, delta=.6)]),1)
        self.assertEqual(choose([dict(id=0, raw=.2, delta=-.4),dict(id=1, raw=2, delta=-.03)]),1)

    def test_track_survives_detection_order_change_but_not_a_gap(self):
        left = (np.array([0,0,10,10]), None)
        right = (np.array([20,0,30,10]), None)
        tracks = []
        link(tracks, [left,right], 0)
        link(tracks, [right,left], 1)
        link(tracks, [left], 3)
        self.assertEqual([len(t) for t in tracks], [2,2,1])
        self.assertEqual(tracks[0][1][1][0], 0)
