import unittest

import numpy as np
from scipy import ndimage as ndi

from us3d.brain import (
    insert_cylindrical_tunnel, insert_helicoidal_tunnel, insert_screw_track,
)
from us3d.segment_damage import segment_damage


class SegmentDamageTest(unittest.TestCase):
    def test_screw_track_has_two_mm_core_and_three_mm_outer_span(self):
        shape = (96, 96, 96)
        spacing = 0.5
        zz, yy, xx = np.ogrid[:shape[0], :shape[1], :shape[2]]
        brain = ((zz - 48) ** 2 + (yy - 48) ** 2 +
                 (xx - 48) ** 2) <= 40 ** 2
        lab = brain.astype(np.uint8)
        vol = brain.astype(np.float32) * 0.55
        damaged, mask, rim, metadata = insert_screw_track(
            vol, lab, spacing_mm=spacing,
            entry_rel=(0.76, 0.52, 0.96),
            direction=(-0.45, -0.05, -0.89),
            axial_length_mm=30.0, core_diameter_mm=2.0,
            outer_diameter_mm=3.0, pitch_mm=0.5,
            thread_axial_width_mm=0.25, supersample=4)

        self.assertEqual(metadata["core_diameter_mm"], 2.0)
        self.assertEqual(metadata["outer_diameter_mm"], 3.0)
        self.assertEqual(metadata["thread_radial_height_mm"], 0.5)
        self.assertEqual(metadata["turns"], 60.0)
        self.assertGreater(mask.sum(), 0)
        self.assertEqual(rim.sum(), 0)
        self.assertTrue(metadata["opens_to_exterior"])
        ratio = (metadata["partial_volume_damage_mm3"] /
                 metadata["theoretical_total_mm3"])
        self.assertGreater(ratio, 0.70)
        self.assertLess(ratio, 1.10)
        self.assertTrue(np.any(damaged != vol))

    def test_partial_volume_helicoidal_geometry(self):
        shape = (96, 96, 96)
        zz, yy, xx = np.ogrid[:shape[0], :shape[1], :shape[2]]
        brain = ((zz - 48) ** 2 + (yy - 48) ** 2 +
                 (xx - 48) ** 2) <= 40 ** 2
        lab = brain.astype(np.uint8)
        vol = brain.astype(np.float32) * 0.55
        damaged, core, rim, metadata = insert_helicoidal_tunnel(
            vol, lab, spacing_mm=1.0,
            entry_rel=(0.76, 0.52, 0.96),
            direction=(-0.45, -0.05, -0.89),
            axial_length_mm=30.0, core_radius_mm=2.0,
            tube_radius_mm=0.5, pitch_mm=5.0,
            rim_thickness_mm=0.25, supersample=3)

        self.assertGreater(core.sum(), 0)
        self.assertGreater(rim.sum(), 0)
        self.assertEqual(metadata["turns"], 6.0)
        self.assertAlmostEqual(metadata["axial_length_mm"], 30.0)
        self.assertAlmostEqual(metadata["core_radius_mm"], 2.0)
        ratio = (metadata["partial_volume_core_mm3"] /
                 metadata["theoretical_core_mm3"])
        self.assertGreater(ratio, 0.45)
        self.assertLess(ratio, 1.25)
        self.assertTrue(np.any(damaged != vol))

    def test_finds_surface_connected_bright_rimmed_track_not_ventricle(self):
        shape = (96, 96, 96)
        zz, yy, xx = np.ogrid[:shape[0], :shape[1], :shape[2]]
        brain = ((zz - 48) ** 2 / 40 ** 2 +
                 (yy - 48) ** 2 / 38 ** 2 +
                 (xx - 48) ** 2 / 36 ** 2) <= 1
        lab = brain.astype(np.uint8)
        vol = brain.astype(np.float32) * 0.55
        ventricle = ((zz - 48) ** 2 + (yy - 48) ** 2 +
                     (xx - 43) ** 2) <= 9 ** 2
        vol[ventricle] = 0.15
        damaged, reference, _, _ = insert_cylindrical_tunnel(
            vol, lab, spacing_mm=1.0,
            entry_rel=(0.76, 0.52, 0.96),
            direction=(-0.45, -0.05, -0.89),
            depth_mm=38.0, radius_mm=4.0, rim_thickness_mm=1.0)
        rng = np.random.default_rng(7)
        observed = ndi.gaussian_filter(damaged, sigma=0.55)
        observed += rng.normal(0.0, 0.018, observed.shape)
        observed = np.clip(observed, 0.0, 1.0).astype(np.float32)

        result = segment_damage(observed, spacing_zyx=(1.0, 1.0, 1.0))
        predicted = result.damage_mask.astype(bool)
        reference = reference.astype(bool)
        overlap = np.logical_and(predicted, reference).sum()
        dice = 2 * overlap / (predicted.sum() + reference.sum())

        self.assertGreater(dice, 0.65)
        self.assertLess(np.logical_and(predicted, ventricle).sum(), 20)
        self.assertGreaterEqual(len(result.components), 1)


if __name__ == "__main__":
    unittest.main()
