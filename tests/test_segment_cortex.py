import unittest

import numpy as np
from scipy import ndimage as ndi

from us3d.segment_cortex import (
    CorticalSegmentationConfig,
    segment_cortical_folds,
)


def _folded_phantom(spacing_mm=0.5):
    """Return intensity, brain, and known bright cortical-sheet candidates."""
    extent_mm = np.array((40.0, 40.0, 40.0))
    shape = tuple(int(round(v / spacing_mm)) for v in extent_mm)
    zz, yy, xx = np.meshgrid(
        *(np.arange(n) * spacing_mm for n in shape), indexing="ij")
    brain = (
        ((zz - 20.0) / 16.0) ** 2
        + ((yy - 21.0) / 15.0) ** 2
        + ((xx - 20.0) / 17.0) ** 2
        <= 1.0
    )
    depth = ndi.distance_transform_edt(brain, sampling=(spacing_mm,) * 3)
    cortical_band = brain & (depth >= 1.0) & (depth <= 8.0)

    sheet_a = np.abs(yy - (18.0 + 3.0 * np.sin((xx - 20.0) / 3.5))) <= 0.45
    sheet_b = np.abs(xx - (19.0 + 2.5 * np.sin((zz - 20.0) / 4.0))) <= 0.45
    folds = cortical_band & (sheet_a | sheet_b)

    rng = np.random.default_rng(20260826)
    values = np.full(shape, 0.03, dtype=np.float32)
    values[brain] = 0.48
    values[folds] = 0.88
    # Multiplicative speckle in tissue plus disconnected bright fixture planes.
    values[brain] *= rng.gamma(shape=5.0, scale=0.2, size=int(brain.sum()))
    fixture = (zz < 2.0) & ((np.mod(yy, 4.0) < 0.8) | (np.mod(xx, 5.0) < 0.8))
    values[fixture] = 0.95
    values += rng.normal(0.0, 0.018, shape)
    return np.clip(values, 0.0, 1.0), brain, folds, fixture


class SegmentCorticalFoldsTest(unittest.TestCase):
    def test_rejects_external_fixture_and_recovers_outer_envelope(self):
        values, brain, _, fixture = _folded_phantom()
        result = segment_cortical_folds(values, (0.5, 0.5, 0.5))

        envelope = result.outer_envelope.astype(bool)
        dice = 2 * np.logical_and(envelope, brain).sum() / (
            envelope.sum() + brain.sum())
        self.assertGreater(dice, 0.88)
        self.assertLess(np.logical_and(envelope, fixture).sum(), 50)
        self.assertEqual(ndi.label(envelope)[1], 1)
        self.assertLess(result.fold_candidates.sum() / envelope.sum(), 0.03)

    def test_fold_candidates_are_confined_and_recall_bright_sheets(self):
        values, _, reference_folds, _ = _folded_phantom()
        config = CorticalSegmentationConfig(
            cortical_depth_min_mm=0.75,
            cortical_depth_max_mm=9.0,
            fold_percentile=80.0,
            min_fold_volume_mm3=0.75,
        )
        result = segment_cortical_folds(
            values, (0.5, 0.5, 0.5), config=config)

        predicted = result.fold_candidates.astype(bool)
        self.assertTrue(np.all(~predicted | result.cortical_band.astype(bool)))
        recall = np.logical_and(predicted, reference_folds).sum() / reference_folds.sum()
        self.assertGreater(recall, 0.45)
        nonfold_band = result.cortical_band.astype(bool) & ~reference_folds
        self.assertGreater(
            float(result.fold_confidence[reference_folds].mean()),
            2.0 * float(result.fold_confidence[nonfold_band].mean()),
        )
        self.assertGreater(result.diagnostics["fold_component_count"], 0)

    def test_physical_parameters_remain_stable_when_voxel_spacing_changes(self):
        config = CorticalSegmentationConfig(
            cortical_depth_min_mm=0.75,
            cortical_depth_max_mm=9.0,
            fold_percentile=80.0,
            min_fold_volume_mm3=0.75,
        )
        observed = []
        for spacing in (0.5, 1.0):
            values, brain, folds, _ = _folded_phantom(spacing)
            result = segment_cortical_folds(
                values, (spacing, spacing, spacing), config=config)
            envelope = result.outer_envelope.astype(bool)
            fold_mask = result.fold_candidates.astype(bool)
            envelope_dice = 2 * np.logical_and(envelope, brain).sum() / (
                envelope.sum() + brain.sum())
            recall = np.logical_and(fold_mask, folds).sum() / folds.sum()
            observed.append((envelope_dice, recall))

        self.assertLess(abs(observed[0][0] - observed[1][0]), 0.08)
        self.assertLess(abs(observed[0][1] - observed[1][1]), 0.20)


if __name__ == "__main__":
    unittest.main()
