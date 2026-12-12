import math
import unittest

import cv2
import numpy as np

from gazetrack import representation as R
from gazetrack.config import PATCH_H, PATCH_W


def eye_image(size=(720, 1280), centre=(640.0, 360.0), width=120.0, angle_deg=0.0, iris=0.0):
    """A synthetic eye: lid ellipse, dark iris shifted by `iris` eye widths, then rotated."""
    image = np.full(size, 120, np.uint8)
    cx, cy = centre
    cv2.ellipse(image, (int(cx), int(cy)), (int(width / 2), int(width / 5)), 0, 0, 360, 220, -1)
    cv2.circle(image, (int(cx + iris * width), int(cy)), int(width / 7), 50, -1)
    rotation = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    image = cv2.warpAffine(image, rotation, (size[1], size[0]), borderMode=cv2.BORDER_REPLICATE)
    theta = math.radians(-angle_deg)
    offset = np.array([math.cos(theta), math.sin(theta)]) * width / 2
    return image, np.array(centre) - offset, np.array(centre) + offset


class RepresentationTest(unittest.TestCase):
    def test_every_vector_has_the_same_norm(self):
        """Proposition 1.1: |x_e|^2 = sum(m) for any patch."""
        rng = np.random.default_rng(0)
        for _ in range(5):
            x = R.normalise_patch(rng.uniform(0, 255, (PATCH_H, PATCH_W)))
            self.assertAlmostEqual(float(x @ x) / R.WEIGHTS.sum(), 1.0, places=4)

    def test_euclidean_and_cosine_agree(self):
        """|a - b|^2 = 2E (1 - cos(a, b)) when |a|^2 = |b|^2 = E."""
        rng = np.random.default_rng(1)
        a, b = (R.normalise_patch(rng.uniform(0, 255, (PATCH_H, PATCH_W))) for _ in range(2))
        energy = float(R.WEIGHTS.sum())
        cosine = float(a @ b) / math.sqrt(float(a @ a) * float(b @ b))
        self.assertAlmostEqual(float((a - b) @ (a - b)), 2 * energy * (1 - cosine), places=2)

    def test_brightness_and_contrast_do_not_matter(self):
        rng = np.random.default_rng(2)
        patch = rng.uniform(50, 200, (PATCH_H, PATCH_W))
        np.testing.assert_allclose(R.normalise_patch(patch), R.normalise_patch(0.6 * patch + 30), atol=1e-4)

    def test_alignment_removes_head_roll_and_distance(self):
        """The same gaze under a rolled head and a different camera distance gives the same patch."""
        reference_image, a, b = eye_image()
        reference = R.normalise_patch(R.crop_eye(reference_image, a, b))
        image, a, b = eye_image(width=90.0, angle_deg=12.0, centre=(500.0, 300.0))
        moved = R.normalise_patch(R.crop_eye(image, a, b))
        self.assertGreater(float(np.corrcoef(reference, moved)[0, 1]), 0.95)

    def test_gaze_changes_the_patch(self):
        image, a, b = eye_image(iris=0.0)
        left_image, _, _ = eye_image(iris=-0.2)
        centre = R.normalise_patch(R.crop_eye(image, a, b))
        left = R.normalise_patch(R.crop_eye(left_image, a, b))
        self.assertLess(float(np.corrcoef(centre, left)[0, 1]), 0.9)

    def test_closed_eyes_give_openness_but_no_vector(self):
        points = np.zeros((478, 2))
        for (c1, c2), (upper, lower) in (R.LEFT_EYE, R.RIGHT_EYE):
            points[c1], points[c2] = (500, 300), (560, 300)
            points[upper], points[lower] = (530, 298), (530, 302)  # gap 4 / width 60
        gray = np.full((720, 1280), 128, np.uint8)
        observation = R.observe(points, gray, 1.0)
        self.assertIsNone(observation.features)
        self.assertAlmostEqual(observation.openness, 4 / 60)
        for (_, _), (upper, lower) in (R.LEFT_EYE, R.RIGHT_EYE):
            points[upper], points[lower] = (530, 290), (530, 310)
        observation = R.observe(points, gray, 1.0)
        self.assertEqual(observation.features.shape, (R.FEATURE_DIM,))


if __name__ == "__main__":
    unittest.main()
