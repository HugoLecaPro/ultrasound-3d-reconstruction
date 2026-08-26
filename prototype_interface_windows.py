#!/usr/bin/env python3
"""Compare isolated 2D and adjacent-frame interface segmentation."""
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from PIL import Image

from us3d.segment_interfaces import (
    InterfaceSegmentationConfig,
    segment_interface_stack,
    segment_interfaces,
)


MAGENTA = ListedColormap(["#e326a6"])


def _read_grayscale(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def _overlay(axis, image, mask, title):
    axis.imshow(image, cmap="gray")
    visible = np.ma.masked_where(~mask.astype(bool), mask)
    axis.imshow(visible, cmap=MAGENTA, alpha=0.85, vmin=0, vmax=1)
    axis.set_title(title)
    axis.set_axis_off()


def _save_comparison(path, center_image, single, temporal, center, title):
    figure, axes = plt.subplots(1, 5, figsize=(22, 5), constrained_layout=True)
    axes[0].imshow(center_image, cmap="gray")
    axes[0].set_title("Raw center frame")
    axes[0].set_axis_off()
    axes[1].imshow(center_image, cmap="gray")
    axes[1].contour(
        temporal.tissue_boundary[center], levels=[0.5],
        colors=["#00d5ff"], linewidths=1.0)
    axes[1].set_title("Independent foreground · cyan")
    axes[1].set_axis_off()
    _overlay(
        axes[2], center_image, single.interface_candidates,
        "Isolated 2D candidates")
    axes[3].imshow(
        temporal.temporal_support[center], cmap="inferno", vmin=0, vmax=1)
    axes[3].set_title("Adjacent-frame support")
    axes[3].set_axis_off()
    _overlay(
        axes[4], center_image, temporal.interface_candidates[center],
        "Persistent candidates")
    figure.suptitle(
        f"{title} · magenta=image interfaces, not anatomical labels",
        fontsize=12)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("window_dirs", nargs="+")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--high-percentile", type=float, default=99.0)
    parser.add_argument("--low-percentile", type=float, default=96.0)
    parser.add_argument("--min-component-pixels", type=int, default=100)
    parser.add_argument("--link-gap-px", type=int, default=0)
    parser.add_argument("--min-major-extent-px", type=float, default=50.0)
    parser.add_argument("--min-elongation", type=float, default=2.5)
    parser.add_argument("--min-temporal-span-frames", type=int, default=7)
    parser.add_argument("--min-temporal-component-voxels", type=int, default=180)
    parser.add_argument("--tracking-tolerance-px", type=int, default=0)
    parser.add_argument("--exterior-proximity-px", type=int, default=8)
    parser.add_argument("--max-exterior-fraction", type=float, default=0.60)
    parser.add_argument(
        "--center-indices", nargs="+", type=int,
        help="optional zero-based display frame for each window")
    args = parser.parse_args()
    if args.center_indices and len(args.center_indices) != len(args.window_dirs):
        parser.error("--center-indices count must match window directory count")
    os.makedirs(args.out_dir, exist_ok=True)
    config = InterfaceSegmentationConfig(
        high_percentile=args.high_percentile,
        low_percentile=args.low_percentile,
        min_component_pixels=args.min_component_pixels,
        candidate_link_gap_px=args.link_gap_px,
        min_component_major_extent_px=args.min_major_extent_px,
        min_component_elongation=args.min_elongation,
        min_temporal_span_frames=args.min_temporal_span_frames,
        min_temporal_component_voxels=args.min_temporal_component_voxels,
        temporal_tracking_tolerance_px=args.tracking_tolerance_px,
        exterior_proximity_px=args.exterior_proximity_px,
        max_exterior_component_fraction=args.max_exterior_fraction,
    )
    report = {
        "method": "2D candidates followed by adjacent-frame connectivity",
        "warning": "Image interfaces only; no anatomical or trajectory inference.",
        "windows": [],
    }
    for window_number, window_dir in enumerate(args.window_dirs):
        frame_paths = sorted(glob.glob(os.path.join(window_dir, "frame_*.png")))
        if len(frame_paths) < 3:
            raise ValueError(f"need at least three frames in {window_dir}")
        stack = np.stack([_read_grayscale(path) for path in frame_paths])
        center = (
            args.center_indices[window_number]
            if args.center_indices else len(frame_paths) // 2)
        if not 0 <= center < len(frame_paths):
            raise ValueError(f"center index {center} outside {window_dir}")
        single = segment_interfaces(stack[center], config=config)
        temporal = segment_interface_stack(stack, config=config)
        name = os.path.basename(os.path.normpath(window_dir))
        comparison_path = os.path.join(
            args.out_dir, f"{name}_temporal_comparison.png")
        _save_comparison(
            comparison_path, stack[center], single, temporal, center, name)
        Image.fromarray(
            temporal.interface_candidates[center] * 255).save(os.path.join(
                args.out_dir, f"{name}_persistent_center_mask.png"))
        report["windows"].append({
            "name": name,
            "frame_count": len(frame_paths),
            "center_frame": os.path.abspath(frame_paths[center]),
            "comparison": os.path.abspath(comparison_path),
            "isolated_2d_candidate_pixels": int(
                single.interface_candidates.sum()),
            "persistent_center_candidate_pixels": int(
                temporal.interface_candidates[center].sum()),
            "diagnostics": temporal.diagnostics,
        })
    with open(os.path.join(args.out_dir, "temporal_metrics.json"), "w",
              encoding="utf-8") as output:
        json.dump(report, output, indent=2)


if __name__ == "__main__":
    main()
