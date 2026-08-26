#!/usr/bin/env python3
"""Evaluate an inferred damage mask after inference has completed."""
import argparse
import json

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prediction")
    parser.add_argument("reference")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    pred_image = sitk.ReadImage(args.prediction)
    ref_image = sitk.ReadImage(args.reference)
    if (pred_image.GetSize() != ref_image.GetSize() or
            pred_image.GetSpacing() != ref_image.GetSpacing() or
            pred_image.GetOrigin() != ref_image.GetOrigin()):
        ref_image = sitk.Resample(
            ref_image, pred_image, sitk.Transform(),
            sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    prediction = sitk.GetArrayFromImage(pred_image) > 0
    reference = sitk.GetArrayFromImage(ref_image) > 0
    spacing_zyx = np.asarray(pred_image.GetSpacing()[::-1], dtype=float)
    voxel_volume = float(np.prod(spacing_zyx))

    true_positive = int(np.logical_and(prediction, reference).sum())
    false_positive = int(np.logical_and(prediction, ~reference).sum())
    false_negative = int(np.logical_and(~prediction, reference).sum())
    dice = float(2 * true_positive /
                 max(2 * true_positive + false_positive + false_negative, 1))
    precision = float(true_positive / max(true_positive + false_positive, 1))
    recall = float(true_positive / max(true_positive + false_negative, 1))

    pred_surface = prediction ^ ndi.binary_erosion(prediction)
    ref_surface = reference ^ ndi.binary_erosion(reference)
    surface_distances = []
    if np.any(pred_surface) and np.any(ref_surface):
        distance_to_reference = ndi.distance_transform_edt(
            ~ref_surface, sampling=spacing_zyx)
        distance_to_prediction = ndi.distance_transform_edt(
            ~pred_surface, sampling=spacing_zyx)
        surface_distances = np.concatenate((
            distance_to_reference[pred_surface],
            distance_to_prediction[ref_surface]))
    hausdorff95 = (float(np.percentile(surface_distances, 95))
                   if len(surface_distances) else None)
    metrics = {
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "hausdorff_95_mm": hausdorff95,
        "prediction_volume_mm3": float(prediction.sum() * voxel_volume),
        "reference_volume_mm3": float(reference.sum() * voxel_volume),
        "volume_error_percent": float(
            100 * (prediction.sum() - reference.sum()) /
            max(reference.sum(), 1)),
    }
    print(json.dumps(metrics, indent=2))
    if args.out:
        with open(args.out, "w") as file:
            json.dump(metrics, file, indent=2)


if __name__ == "__main__":
    main()
