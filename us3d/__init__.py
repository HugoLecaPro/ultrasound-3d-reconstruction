"""us3d — ultrasound serial-plane 3D reconstruction for fixed samples.

Real use: load parallel frames (us3d.io), reconstruct (us3d.reconstruct),
view/export (us3d.view). Synthetic validation lives in us3d.synth.
"""
from .reconstruct import (
    Spacing, build_volume, denoise, segment,
    resample_isotropic, object_volume_mm3, reconstruct,
)
from .segment_damage import DamageSegmentationConfig, segment_damage
from .segment_cortex import CorticalSegmentationConfig, segment_cortical_folds
from .segment_interfaces import (
    InterfaceSegmentationConfig, segment_interfaces, segment_interface_stack,
)
from . import io, view

__all__ = [
    "Spacing", "build_volume", "denoise", "segment",
    "resample_isotropic", "object_volume_mm3", "reconstruct",
    "DamageSegmentationConfig", "segment_damage",
    "CorticalSegmentationConfig", "segment_cortical_folds",
    "InterfaceSegmentationConfig", "segment_interfaces",
    "segment_interface_stack",
    "io", "view",
]
__version__ = "1.1.0"
