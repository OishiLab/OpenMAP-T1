"""Run with PYTHONPATH=src python -m unittest discover -s tests."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from scipy import ndimage

from utils.pipeline import parcellate
from utils.pipeline.infer import Runner, clean_mask, mask_bounds, mask_centroid
from utils.pipeline.labels import load_label_space
from utils.pipeline.preprocessing import grow_mask, normalize_intensity


class PipelineTests(unittest.TestCase):
    def test_normalization_preserves_input_and_values(self):
        rng = np.random.default_rng(7)
        volume = rng.normal(size=(17, 15, 10)).astype(np.float32)
        volume[0, 0, :3] = np.nan, np.inf, -np.inf
        original = volume.copy()
        cleaned = np.maximum(np.where(np.isfinite(volume), volume, 0.0), 0.0)
        hi = float(np.percentile(cleaned[cleaned > 0], 99.5))
        expected = np.clip(cleaned / hi, 0.0, 2.0).astype(np.float32)
        np.testing.assert_array_equal(normalize_intensity(volume), expected)
        np.testing.assert_array_equal(volume, original)
        np.testing.assert_array_equal(normalize_intensity(-np.ones_like(volume)), np.zeros_like(volume))

    def test_mask_growth_matches_euclidean_distance(self):
        rng = np.random.default_rng(18)
        mask = np.zeros((35, 41, 45), bool)
        mask[0, 0, 0] = mask[17, 20, 22] = True
        for m in (mask, mask[::2, ::2, ::2], rng.random(mask.shape) < 0.002, ~mask, np.ones_like(mask)):
            for spacing, mm in ((1, 4), (2, 20)):
                expected = ndimage.distance_transform_edt(~m, sampling=spacing) <= mm
                np.testing.assert_array_equal(grow_mask(m, mm / spacing), expected)

    def test_mask_geometry(self):
        rng = np.random.default_rng(42)
        mask = np.zeros((11, 8, 7), bool)
        np.testing.assert_array_equal(clean_mask(mask), mask)
        mask[0, -1, 4] = True
        for m in (mask, ~mask, rng.random(mask.shape) < 0.1, mask.transpose(2, 0, 1)):
            coords = np.argwhere(m)
            np.testing.assert_array_equal(mask_centroid(m), coords.mean(0))
            np.testing.assert_array_equal(mask_bounds(m), (coords.min(0), coords.max(0) + 1))

    def test_plane_averages_with_blank_slices(self):
        class Model:
            n_slices = 3
            heads = {"parc": 2, "hemi": 2}

            def __call__(self, x):
                logits = x[:, (1, 3)]
                return {"parc": logits, "hemi": logits.flip(1)}

        volume = np.zeros((8, 8, 8), np.float32)
        volume[3, 4, 2] = 1
        box = (np.array([1, 0, 1]), np.array([7, 8, 6]))
        result = Runner(Model(), torch.device("cpu"), batch_size=2).probabilities(
            volume, {"parc": (0, 1, 2), "hemi": (1, 2)}, box
        )
        v = torch.from_numpy(volume[1:7, :, 1:6])
        planes = [torch.stack((v, torch.full_like(v, d))).softmax(0) for d in (0, -1, 1)]
        self.assertTrue(torch.equal(result["parc"], sum(planes) / 3))
        self.assertTrue(torch.equal(result["hemi"], sum(planes[1:]).flip(0) / 2))

    def test_foreground_selection_with_ties(self):
        # Background wins, ties with foreground, or loses. Two foreground classes also tie.
        parc = torch.tensor([[6, 4, 1], [2, 4, 3], [3, 4, 5]], dtype=torch.float32)
        parc = parc[:, :, None, None].expand(3, 3, 3, 3)
        hemi = torch.zeros_like(parc)
        old = parc.argmax(0)
        expected = torch.where(old > 0, old, parc[1:].argmax(0) + 1).numpy()
        labels = load_label_space().compose(expected, np.ones_like(expected))
        mask = np.ones((3, 3, 3), bool)
        mask[0, 0, 0] = False
        runner = Mock(spec=Runner)
        runner.probabilities.return_value = {"parc": parc, "hemi": hemi}
        with (
            patch.object(parcellate, "SIZE", 3),
            patch.object(parcellate, "put_cube", lambda a, start: a),
            patch.object(parcellate, "split_sulci", lambda a: a),
        ):
            output = parcellate.parcellation(mask.astype(np.float32), mask, runner)
        np.testing.assert_array_equal(output, labels * mask)


if __name__ == "__main__":
    unittest.main()
