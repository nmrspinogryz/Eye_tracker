"""End to end: a synthetic user trains the tracker by clicking, reads, drifts once,
and the session is recorded and analysed."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from gazetrack.analysis.__main__ import main as analyse
from gazetrack.recording import load_session
from gazetrack.simulation import simulate_session


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.log = simulate_session(duration=360, lapses=[(220.0, 280.0)], seed=0, root=Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def in_lapse(self, t, slack=0.0):
        return any(a <= t <= b + slack for a, b in self.log.lapses)

    def test_tracking_accuracy(self):
        errors = np.array([e for _, e in self.log.tracking])
        self.assertLess(np.median(errors), 80)

    def test_baseline_freezes_the_fixation_radius(self):
        baseline = self.log.pipeline.focus.baseline
        self.assertTrue(baseline.learned)
        detector = self.log.pipeline.detector
        self.assertAlmostEqual(detector.radius, baseline.radius_fraction * detector.diagonal)

    def test_risk_separates_lapse_from_reading(self):
        start = self.log.reading_start + 140  # after the baseline
        inside = [s.risk for t, s in self.log.states if self.in_lapse(t) and s.risk is not None]
        outside = [s.risk for t, s in self.log.states if t > start and not self.in_lapse(t, 30) and s.risk is not None]
        self.assertGreater(np.median(inside), 2 * np.median(outside))

    def test_reminders_only_during_the_lapse(self):
        reminders = [t for t, d in self.log.decisions if d == "remind"]
        self.assertTrue(reminders)
        for t in reminders:
            self.assertTrue(self.in_lapse(t, slack=30), t - self.log.reading_start)

    def test_recording_and_analysis(self):
        session = load_session(self.log.folder)
        self.assertEqual(len(session.of_type("self_report")), 1)
        self.assertGreater(len(session.of_type("model")), 10)
        self.assertEqual(session.features.shape[1], 1024)
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(analyse([str(self.log.folder)]), 0)
        out = self.log.folder / "analysis"
        for name in ("report.md", "geometry.png", "sfa.png", "newton.png", "events.png", "focus.png"):
            self.assertTrue((out / name).exists(), name)
        self.assertIn("Spearman", output.getvalue())


if __name__ == "__main__":
    unittest.main()
