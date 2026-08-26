import unittest

import numpy as np
from scipy import ndimage as ndi

from us3d.segment_interfaces import (
    InterfaceSegmentationConfig,
    segment_interfaces,
)


class SegmentInterfacesTest(unittest.TestCase):
    def test_separates_background_and_recovers_bright_curved_lines(self):
        yy, xx = np.mgrid[:180, :220]
        tissue = ((yy - 105) / 68) ** 2 + ((xx - 112) / 91) ** 2 <= 1
        line_a = tissue & (np.abs(yy - (92 + 12 * np.sin(xx / 24))) <= 2)
        line_b = tissue & (np.abs(xx - (112 + 10 * np.sin(yy / 19))) <= 2)
        reference = line_a | line_b
        rng = np.random.default_rng(260826)
        image = np.full(tissue.shape, 0.02, dtype=np.float32)
        image[tissue] = 0.42
        image[reference] = 0.78
        image[tissue] *= rng.gamma(5.0, 0.2, int(tissue.sum()))
        image += rng.normal(0, 0.015, image.shape)
        image = np.clip(image, 0, 1)

        result = segment_interfaces(
            image,
            InterfaceSegmentationConfig(
                foreground_sigma_px=5,
                foreground_closing_px=7,
                exclude_top_fraction=0,
                ridge_scales_px=(1.5, 2.5, 4.0),
                local_contrast_sigma_px=9,
                high_percentile=93,
                low_percentile=85,
                min_component_pixels=15,
            ),
        )
        predicted_tissue = result.tissue_mask.astype(bool)
        dice = 2 * np.logical_and(predicted_tissue, tissue).sum() / (
            predicted_tissue.sum() + tissue.sum())
        predicted_lines = result.interface_candidates.astype(bool)
        tolerant_reference = ndi.binary_dilation(reference, iterations=3)
        precision = np.logical_and(predicted_lines, tolerant_reference).sum() / max(
            int(predicted_lines.sum()), 1)

        self.assertGreater(dice, 0.9)
        self.assertGreater(precision, 0.55)
        self.assertTrue(np.all(~predicted_lines | predicted_tissue))


if __name__ == "__main__":
    unittest.main()
