import unittest
from math import comb

import numpy as np

from gazetrack.analysis import geometry, prediction, sfa


class NewtonTest(unittest.TestCase):
    def test_coefficients(self):
        np.testing.assert_array_equal(prediction.newton_coefficients(1), [2, -1])
        np.testing.assert_array_equal(prediction.newton_coefficients(2), [3, -3, 1])

    def test_noise_amplification_matches_theory(self):
        rng = np.random.default_rng(0)
        sigma = 10.0
        series = [rng.normal(0, sigma, (2000, 2)) + 500.0]
        errors = prediction.newton_errors(series, 3)
        for k in range(4):
            noise_only = np.sqrt(2) * sigma * prediction.noise_gain(k)
            self.assertAlmostEqual(prediction.noise_gain(k) ** 2, comb(2 * k + 2, k + 1))
            self.assertAlmostEqual(errors[k] / noise_only, 1.0, delta=0.06)
        self.assertAlmostEqual(prediction.noise_sigma(series) / sigma, 1.0, delta=0.05)
        jumps = series[0].copy()
        jumps[::25] += 800.0  # saccades every 25 frames barely move the median estimate
        self.assertAlmostEqual(prediction.noise_sigma([jumps]) / sigma, 1.0, delta=0.25)

    def test_runs_split_on_gaps_and_nans(self):
        t = np.arange(20) / 30.0
        t[10:] += 1.0
        x = np.ones((20, 2))
        x[3] = np.nan
        self.assertEqual([len(r) for r in prediction.runs(t, x, min_length=3)], [3, 6, 10])


class SlowFeatureTest(unittest.TestCase):
    def test_recovers_slow_latent_mixed_with_faster_variance(self):
        rng = np.random.default_rng(0)
        n = 4000
        slow = np.cumsum(rng.normal(0, 1, (n, 2)), axis=0)
        slow = (slow - slow.mean(0)) / slow.std(0)
        fast = rng.normal(0, 3, (n, 20))  # more variance than the slow signal, but white
        mixing = rng.normal(size=(22, 60))
        x = np.hstack([slow, fast]) @ mixing
        model = sfa.fit_slow_features(x, np.zeros(n, int), components=22, slow=4)
        result = sfa.compare_with_gaze(model, x, slow, max_k=2)
        self.assertGreater(result["sfa"][1].min(), 0.95)
        self.assertLess(result["pca"][1].min(), result["sfa"][1].min())


class GeometryTest(unittest.TestCase):
    def test_saturating_fit_recovers_parameters(self):
        rng = np.random.default_rng(0)
        delta = rng.uniform(0, 2000, 3000)
        d2 = 100 + 900 * (1 - np.exp(-delta**2 / (4 * 300.0**2))) + rng.normal(0, 30, 3000)
        fit = geometry.fit_saturation(delta, d2)
        self.assertAlmostEqual(fit["ell"], 300, delta=30)
        self.assertAlmostEqual(fit["c0"], 100, delta=30)


if __name__ == "__main__":
    unittest.main()
