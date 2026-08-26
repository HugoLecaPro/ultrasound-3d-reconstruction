#!/usr/bin/env python3
"""Create inspectable 2D tissue/interface overlays from ultrasound PNGs."""
import argparse
import json
import os

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from PIL import Image

from us3d.segment_interfaces import (
    InterfaceSegmentationConfig,
    segment_interfaces,
)


def _read_grayscale(path):
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _save_overlay(path, image, result, title):
    figure, axes = plt.subplots(1, 4, figsize=(18, 5), constrained_layout=True)
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Raw")
    axes[1].imshow(image, cmap="gray")
    axes[1].contour(
        result.tissue_boundary, levels=[0.5], colors=["#00d5ff"],
        linewidths=1.0)
    axes[1].set_title("Tissue/background only · cyan")
    axes[2].imshow(result.interface_response, cmap="inferno", vmin=0, vmax=1)
    axes[2].set_title("Bright-line response · no depth band")
    axes[3].imshow(image, cmap="gray")
    candidate_overlay = np.ma.masked_where(
        ~result.interface_candidates.astype(bool),
        result.interface_candidates)
    axes[3].imshow(
        candidate_overlay, cmap=ListedColormap(["#e326a6"]),
        alpha=0.85, vmin=0, vmax=1)
    axes[3].set_title("Strict candidates · magenta")
    for axis in axes:
        axis.set_axis_off()
    figure.suptitle(
        f"{title} · exploratory image features, pending human definition",
        fontsize=12)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--high-percentile", type=float, default=97.5)
    parser.add_argument("--low-percentile", type=float, default=93.0)
    parser.add_argument("--min-component-pixels", type=int, default=45)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    config = InterfaceSegmentationConfig(
        high_percentile=args.high_percentile,
        low_percentile=args.low_percentile,
        min_component_pixels=args.min_component_pixels,
    )
    report = {
        "method": "2D bright-line interface prototype",
        "temporal_coherence_used": False,
        "warning": (
            "Candidates are image features, not anatomical labels or insertion "
            "guidance. Human definition is required before temporal tracking."
        ),
        "images": [],
    }
    for image_path in args.images:
        image = _read_grayscale(image_path)
        result = segment_interfaces(image, config=config)
        stem = os.path.splitext(os.path.basename(image_path))[0]
        overlay_path = os.path.join(args.out_dir, f"{stem}_prototype.png")
        _save_overlay(overlay_path, image, result, stem)
        Image.fromarray(result.tissue_mask * 255).save(
            os.path.join(args.out_dir, f"{stem}_tissue_mask.png"))
        Image.fromarray(result.interface_candidates * 255).save(
            os.path.join(args.out_dir, f"{stem}_interface_candidates.png"))
        report["images"].append({
            "input": os.path.abspath(image_path),
            "overlay": os.path.abspath(overlay_path),
            "diagnostics": result.diagnostics,
        })
    with open(os.path.join(args.out_dir, "prototype_metrics.json"), "w",
              encoding="utf-8") as output:
        json.dump(report, output, indent=2)


if __name__ == "__main__":
    main()
