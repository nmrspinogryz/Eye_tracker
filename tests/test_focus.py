import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gazetrack.focus import Baseline, fit_trend, risk_score


class FocusTest(unittest.TestCase):
    def test_risk_is_zero_when_at_or_better_than_baseline(self):
        self.assertEqual(risk_score({"jumps": -1.0, "away": 0.0}), 0.0)
        self.assertAlmostEqual(risk_score({"jumps": 3.0, "away": 0.0, "reading": -2.0}), math.sqrt(3.0))

    def test_signs(self):
        z = Baseline.default().standardise({"jumps": 100.0, "reading": 0.0, "fixation": None})
        self.assertGreater(z["jumps"], 0)
        self.assertGreater(z["reading"], 0)  # less reading is worse
        self.assertNotIn("fixation", z)

    def test_trend_recovers_slope_and_crossing_time(self):
        rng = np.random.default_rng(0)
        times = np.arange(0.0, 20.0)
        values = 0.3 + 0.05 * times + rng.normal(0, 0.02, len(times))
        trend = fit_trend(times, values, now=19.0, threshold=1.4)
        self.assertAlmostEqual(trend.slope, 0.05, delta=0.01)
        self.assertGreater(trend.t_statistic, 2)
        self.assertAlmostEqual(trend.seconds_to_threshold, (1.4 - 1.25) / 0.05, delta=1.0)
        above = fit_trend(times, values + 0.5, now=19.0, threshold=1.4)
        self.assertIsNone(above.seconds_to_threshold)  # already above: nothing to predict

    def test_flat_noise_has_no_significant_trend(self):
        rng = np.random.default_rng(1)
        times = np.arange(0.0, 20.0)
        trend = fit_trend(times, 0.7 + rng.normal(0, 0.1, 20), now=19.0, threshold=1.4)
        self.assertLess(abs(trend.t_statistic), 3)

    def test_baseline_learn_save_load(self):
        samples = [{"jumps": 5.0 + i % 3, "away": 0.1, "fixation": -1.0, "blinks": 12.0, "reading": 0.8} for i in range(30)]
        baseline = Baseline.learn(samples, radius_fraction=0.05)
        self.assertEqual(baseline.mean["jumps"], 6.0)
        self.assertEqual(baseline.scale["away"], 0.05)  # floor
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "b.json"
            self.assertTrue(baseline.save(path))
            loaded = Baseline.load(path)
        self.assertEqual(loaded.mean, baseline.mean)
        self.assertEqual(loaded.radius_fraction, 0.05)
        self.assertFalse(Baseline.load(Path("does-not-exist.json")).learned)


if __name__ == "__main__":
    unittest.main()
