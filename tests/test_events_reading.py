import unittest

import numpy as np

from gazetrack.events import Away, Blink, EventDetector, Fixation, Saccade, SaccadeKind, classify_saccade
from gazetrack.filtering import OneEuroFilter
from gazetrack.reading import ReadingModel
from gazetrack.simulation import scanpath

W, H = 1920, 1080


def detect(frames, noise=20.0, seed=0):
    rng = np.random.default_rng(seed)
    detector, smoother, reading = EventDetector(W, H, error_px=noise), OneEuroFilter(), ReadingModel()
    events = []
    for f in frames:
        gaze = None if f.gaze is None else smoother(f.gaze + rng.normal(0, noise, 2), f.t)
        for event in detector.update(f.t, gaze, f.openness):
            reading.observe(event)
            events.append(event)
    return events, reading


class EventTest(unittest.TestCase):
    def test_classification(self):
        self.assertEqual(classify_saccade(np.array([-1200, 60]), W, H), SaccadeKind.RETURN)
        self.assertEqual(classify_saccade(np.array([150, 10]), W, H), SaccadeKind.FORWARD)
        self.assertEqual(classify_saccade(np.array([-150, 10]), W, H), SaccadeKind.REGRESSION)
        self.assertEqual(classify_saccade(np.array([200, 900]), W, H), SaccadeKind.LARGE)
        self.assertEqual(classify_saccade(np.array([20, 200]), W, H), SaccadeKind.OTHER)

    def test_single_noisy_frame_does_not_end_a_fixation(self):
        detector = EventDetector(W, H, error_px=20)
        events = []
        for i in range(30):
            point = np.array([500.0, 500.0]) if i != 10 else np.array([1500.0, 500.0])
            events += detector.update(i / 30, point, 0.3)
        events += detector.flush()
        self.assertEqual(sum(isinstance(e, Fixation) for e in events), 1)

    def test_reading_scanpath(self):
        frames = scanpath(120, W, H, seed=3)
        events, reading = detect(frames)
        kinds = [e.kind for e in events if isinstance(e, Saccade)]
        self.assertGreater(sum(isinstance(e, Blink) for e in events), 10)
        self.assertGreater(kinds.count(SaccadeKind.RETURN), 15)
        self.assertGreater(reading.line_following(), 0.7)
        self.assertGreater(reading.skill(), 0.3)  # beats "stay put"

    def test_lapse_scanpath_is_not_reading(self):
        frames = scanpath(120, W, H, lapses=[(0, 120)], seed=4)
        events, reading = detect(frames)
        self.assertGreater(sum(isinstance(e, Away) for e in events), 2)
        self.assertLess(reading.line_following(), 0.5)


if __name__ == "__main__":
    unittest.main()
