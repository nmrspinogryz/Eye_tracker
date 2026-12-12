import unittest

import numpy as np

from gazetrack.mapping import GazeMapper, recency_weights, squared_distances
from gazetrack.simulation import EyeRenderer

W, H = 1920, 1080


class MappingTest(unittest.TestCase):
    def test_leave_one_out_shortcut_is_exact(self):
        """-alpha_i / (A^-1)_ii equals refitting without click i (offset b held fixed)."""
        rng = np.random.default_rng(0)
        x = rng.normal(size=(25, 8))
        s = rng.uniform(0, 1000, (25, 2))
        w = recency_weights(25)
        d2 = squared_distances(x, x)
        h, lam = 2.5, 0.05
        alpha, b, loo = GazeMapper._solve(GazeMapper._factor(d2, w, h), s, w, lam)
        kernel = np.exp(-d2 / (2 * h * h))
        d = np.diag(w.max() / w)
        for i in range(25):
            keep = np.arange(25) != i
            a_i = np.linalg.solve(kernel[np.ix_(keep, keep)] + lam * d[np.ix_(keep, keep)], s[keep] - b)
            brute = kernel[i, keep] @ a_i + b - s[i]
            np.testing.assert_allclose(loo[i], brute, rtol=1e-6, atol=1e-6)

    def test_learns_synthetic_eyes_and_rejects_no_look_clicks(self):
        rng = np.random.default_rng(1)
        renderer = EyeRenderer(W, H, seed=1)
        targets = rng.uniform([0, 0], [W, H], (100, 2))
        features = np.array([renderer.features(t) for t in targets])
        clicked = targets.copy()
        bad = rng.random(100) < 0.15
        clicked[bad] = rng.uniform([0, 0], [W, H], (bad.sum(), 2))
        mapper = GazeMapper()
        mapper.fit(features, clicked, recency_weights(100))
        self.assertGreater((~mapper.keep[bad]).mean(), 0.7)  # most no-look clicks dropped
        tests = rng.uniform([150, 100], [W - 150, H - 100], (40, 2))
        errors = [np.linalg.norm(mapper.predict(renderer.features(t)) - t) for t in tests]
        self.assertLess(np.median(errors), 60)

    def test_novel_frames_get_no_estimate(self):
        rng = np.random.default_rng(2)
        renderer = EyeRenderer(W, H, seed=2)
        targets = rng.uniform([0, 0], [W, H], (60, 2))
        mapper = GazeMapper()
        mapper.fit(np.array([renderer.features(t) for t in targets]), targets, recency_weights(60))
        renderer.head_offset[:] = (2.0, 0.0)  # eyes turned far off the screen
        self.assertIsNone(mapper.predict(renderer.features(np.array([W / 2, H / 2]))))


if __name__ == "__main__":
    unittest.main()
