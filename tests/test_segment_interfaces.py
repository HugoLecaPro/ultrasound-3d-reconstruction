import unittest

import numpy as np
from scipy import ndimage as ndi

from us3d.segment_interfaces import (
    InterfaceSegmentationConfig,
    segment_interfaces,
    segment_interface_stack,
)


class SegmentInterfacesTest(unittest.TestCase):
    def test_classifies_external_echo_separately_from_internal_line(self):
        yy, xx = np.mgrid[:150, :190]
        tissue = ((yy - 84) / 58) ** 2 + ((xx - 96) / 78) ** 2 <= 1
        depth = ndi.distance_transform_edt(tissue)
        exterior = tissue & (depth <= 3)
        internal = tissue & (depth > 12) & (
            np.abs(yy - (78 + 9 * np.sin(xx / 25))) <= 2)
        image = np.full(tissue.shape, 0.02, dtype=np.float32)
        image[tissue] = 0.40
        image[exterior] = 0.90
        image[internal] = 0.78
        result = segment_interfaces(
            image,
            InterfaceSegmentationConfig(
                foreground_sigma_px=4,
                foreground_closing_px=6,
                exclude_top_fraction=0,
                ridge_scales_px=(1.5, 2.5, 4.0),
                local_contrast_sigma_px=8,
                high_percentile=88,
                low_percentile=72,
                min_component_pixels=15,
                interior_margin_px=1,
                exterior_proximity_px=9,
                max_exterior_component_fraction=0.5,
            ),
        )
        predicted_internal = result.interface_candidates.astype(bool)
        predicted_exterior = result.exterior_interface_candidates.astype(bool)
        internal_recall = np.logical_and(
            predicted_internal, ndi.binary_dilation(internal, iterations=2)).sum() / max(
                int(internal.sum()), 1)
        exterior_recall = np.logical_and(
            predicted_exterior, ndi.binary_dilation(exterior, iterations=2)).sum() / max(
                int(exterior.sum()), 1)

        self.assertGreater(internal_recall, 0.45)
        self.assertGreater(exterior_recall, 0.20)
        self.assertEqual(np.logical_and(
            predicted_internal, predicted_exterior).sum(), 0)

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

    def test_temporal_persistence_rejects_transient_bright_fragments(self):
        frame_count = 15
        yy, xx = np.mgrid[:120, :150]
        tissue = ((yy - 67) / 49) ** 2 + ((xx - 75) / 64) ** 2 <= 1
        rng = np.random.default_rng(260827)
        stack = []
        references = []
        for frame in range(frame_count):
            shift = frame - frame_count // 2
            persistent = tissue & (
                np.abs(yy - (58 + 0.35 * shift + 8 * np.sin(xx / 22))) <= 1.8)
            transient = (
                (np.abs(yy - rng.integers(35, 95)) <= 1)
                & (xx >= rng.integers(25, 75))
                & (xx <= rng.integers(90, 135))
                & tissue
            )
            image = np.full(tissue.shape, 0.02, dtype=np.float32)
            image[tissue] = 0.42
            image[persistent] = 0.78
            image[transient] = 0.82
            image[tissue] *= rng.gamma(5.0, 0.2, int(tissue.sum()))
            image += rng.normal(0, 0.015, image.shape)
            stack.append(np.clip(image, 0, 1))
            references.append(persistent)

        config = InterfaceSegmentationConfig(
            foreground_sigma_px=4,
            foreground_closing_px=6,
            exclude_top_fraction=0,
            ridge_scales_px=(1.5, 2.5, 4.0),
            local_contrast_sigma_px=8,
            high_percentile=94,
            low_percentile=87,
            min_component_pixels=12,
            temporal_sigma_frames=2.0,
            min_temporal_span_frames=7,
            min_temporal_component_voxels=80,
        )
        stack = np.asarray(stack)
        temporal = segment_interface_stack(stack, config=config)
        center = frame_count // 2
        predicted = temporal.interface_candidates[center].astype(bool)
        reference = ndi.binary_dilation(references[center], iterations=3)
        precision = np.logical_and(predicted, reference).sum() / max(
            int(predicted.sum()), 1)
        recall = np.logical_and(predicted, reference).sum() / max(
            int(references[center].sum()), 1)

        self.assertGreater(precision, 0.72)
        self.assertGreater(recall, 0.45)
        self.assertGreater(
            temporal.diagnostics["rejected_temporally_incoherent_components"], 0)


if __name__ == "__main__":
    unittest.main()
