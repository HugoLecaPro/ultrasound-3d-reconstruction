# US3D — ultrasound serial-plane 3D reconstruction POC

Proof of concept for reconstructing a fixed biological sample from an ordered
ultrasound sweep, locating surgical damage, exporting that damage as a 3D
object, and exploring the result in linked orthogonal and 3D cut views.

Repository contains software only. Brain meshes, ultrasound acquisitions,
generated volumes, renders, and result meshes are intentionally excluded.

## Workflow

```text
composite ground-truth STL
        ↓ voxelize anatomy
optional synthetic damage (cylinder, helix, or screw)
        ↓ virtual ultrasound PSF + texture + noise + attenuation
ordered parallel 2D slices with known physical spacing
        ↓ reconstruct and segment
NRRD volumes + damage mask + standalone STL/VTP + measurements
        ↓
linked axial/coronal/sagittal views + interactive 3D cutaway
```

Two entry points cover different stages:

- `poc_internal_structure.py`: synthetic end-to-end validation from a
  composite brain STL.
- `run_pipeline.py real`: reconstruction from real ordered image frames,
  multipage TIFF, DICOM, or NumPy data.

Research POC software; not a clinical or diagnostic device.

## Install

Python 3.9 or newer required. GUI needs working OpenGL support.

```bash
git clone https://github.com/HugoLecaPro/ultrasound-3d-reconstruction.git
cd ultrasound-3d-reconstruction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[viewer]'
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

Verify installation:

```bash
python -m unittest discover -s tests -v
python poc_internal_structure.py --help
python run_pipeline.py real --help
```

## 1. Prepare a ground-truth STL

Supply STL yourself; no anatomical data is distributed here.

Expected input:

- Coordinates and dimensions in millimetres.
- Meshes triangulated, closed, and watertight.
- Exterior and internal structures sharing one coordinate system.
- For internal anatomy, each structure stored as a separate connected,
  watertight component inside one composite STL.
- Accidental disconnected fragments removed. Each connected component may be
  interpreted as another anatomical label.

A single closed exterior component works, but produces homogeneous internal
tissue. Composite STL required to validate reconstruction of ventricles and
other internal structures.

## 2. Run a baseline virtual sweep

Start without damage:

```bash
python poc_internal_structure.py \
  --stl /absolute/path/to/composite_brain.stl \
  --grid 160 \
  --slice-spacing-mm 0.100 \
  --in-plane-resolution-mm 0.500 \
  --elevational-resolution-mm 0.500 \
  --us-quality crisp \
  --out-dir results/baseline
```

For small damage geometry, use finer GT grid:

```bash
python poc_internal_structure.py \
  --stl /absolute/path/to/composite_brain.stl \
  --grid 320 \
  --slice-spacing-mm 0.100 \
  --in-plane-resolution-mm 0.500 \
  --elevational-resolution-mm 0.500 \
  --us-quality crisp \
  --out-dir results/high_resolution
```

### Resolution and acquisition parameters

| Parameter | Meaning | Important consequence |
|---|---|---|
| `--grid N` | Cubic ground-truth grid, `N × N × N` | Sets source anatomy voxel spacing. RAM and compute grow approximately as `N³`. Actual mm/voxel is printed in report. |
| `--slice-spacing-mm` | Physical stage motion between acquired images | `0.100` means one image every 100 µm. Smaller spacing increases frame count and overlap. |
| `--in-plane-resolution-mm` | Virtual US in-plane PSF FWHM | Models acoustic resolution within each image. |
| `--elevational-resolution-mm` | Virtual US PSF FWHM along sweep direction | Independent from stage spacing; adjacent 100 µm frames can overlap under a 0.5 mm PSF. |
| `--us-quality` | `pristine`, `crisp`, or `degraded` | Selects virtual imaging texture, speckle, attenuation, noise, and jitter. |
| `--denoise-iter` | Reconstruction denoising iterations | `0` disables denoising. Increase cautiously; small damage can be erased. |
| `--save-acquisition-stack` | Saves dense true-spacing virtual stack | Useful for debugging, but can create multi-gigabyte files. |

GT voxel spacing, acquisition slice spacing, and acoustic resolution are
different quantities. Sampling coarse GT every 0.100 mm creates dense
measurements, not new sub-voxel anatomy. Increase `--grid` when GT itself must
contain finer structures.

`pristine` isolates sampling/interpolation behavior. `crisp` is current
high-contrast default. `degraded` is deliberately difficult stress test.
Advanced preset values—texture, edge gain, speckle, attenuation, noise, and
jitter—are defined in `GREYSCALE_US_PRESETS` in `us3d/synth.py`.

## 3. Add synthetic damage

Damage is inserted into GT before virtual acquisition, so damage signal passes
through same sampling, ultrasound PSF, degradation, and reconstruction as
anatomy. `--tunnel`, `--helix`, and `--screw` are mutually exclusive.

All three use:

- `--tunnel-entry-rel X Y Z`: nominal entry in relative volume coordinates;
  each coordinate normally lies between 0 and 1.
- `--tunnel-direction DX DY DZ`: trajectory vector in XYZ order; normalized
  internally.
- `--tunnel-threshold`: GT-localized POC recovery threshold. This measures
  synthetic signal survival; it is not blind inference.

Default trajectory is superior-lateral and oblique toward deep anatomy:

```bash
--tunnel-entry-rel 0.78 0.55 0.94 \
--tunnel-direction -0.558 -0.170 -0.813
```

### Cylindrical tunnel

```bash
python poc_internal_structure.py \
  --stl /absolute/path/to/composite_brain.stl \
  --grid 160 \
  --slice-spacing-mm 0.100 \
  --in-plane-resolution-mm 0.500 \
  --elevational-resolution-mm 0.500 \
  --us-quality crisp \
  --tunnel \
  --tunnel-radius-mm 5 \
  --tunnel-depth-mm 95 \
  --tunnel-rim-mm 1 \
  --out-dir results/tunnel
```

Creates hypoechoic cylindrical core and optional echogenic rim.

### Free helicoidal tube

```bash
python poc_internal_structure.py \
  --stl /absolute/path/to/composite_brain.stl \
  --grid 320 \
  --slice-spacing-mm 0.100 \
  --in-plane-resolution-mm 0.500 \
  --elevational-resolution-mm 0.500 \
  --us-quality crisp \
  --helix \
  --helix-core-radius-mm 2.0 \
  --helix-tube-radius-mm 0.5 \
  --helix-length-mm 30 \
  --helix-pitch-mm 5 \
  --helix-rim-mm 0 \
  --helix-supersample 4 \
  --out-dir results/helix
```

`--helix-core-radius-mm` is radius of notional cylinder around which tube
winds. `--helix-tube-radius-mm` is tube cross-section radius.

### Solid screw track

```bash
python poc_internal_structure.py \
  --stl /absolute/path/to/composite_brain.stl \
  --grid 320 \
  --slice-spacing-mm 0.100 \
  --in-plane-resolution-mm 0.500 \
  --elevational-resolution-mm 0.500 \
  --us-quality crisp \
  --screw \
  --screw-core-diameter-mm 2.0 \
  --screw-outer-diameter-mm 3.0 \
  --screw-length-mm 30 \
  --screw-pitch-mm 0.5 \
  --screw-thread-width-mm 0.25 \
  --screw-supersample 4 \
  --tunnel-threshold 0.30 \
  --out-dir results/screw
```

Represents 2 mm-diameter solid cylindrical shaft with thread crests reaching
3 mm total diameter: 1.0 mm core radius, 1.5 mm outer radius, and 0.5 mm radial
thread height. The 0.5 mm pitch is inferred M3-like default; replace with real
tool pitch when known. Supersampling encodes partial volume for geometry near
or below GT voxel size.

## 4. Understand generated outputs

Main POC outputs under `--out-dir`:

| Output | Purpose |
|---|---|
| `ground_truth.nrrd` | Damaged GT intensity volume. |
| `ground_truth_clean.nrrd` | Original GT without damage. |
| `ground_truth_damage_mask.nrrd` | Exact inserted damage mask. |
| `recon_intensity.nrrd` | Reconstructed virtual-US intensity. |
| `recon_damage_mask.nrrd` | GT-localized threshold recovery mask. |
| `recon_classes.nrrd` | Placeholder tissue-class segmentation. |
| `pre_us_exact_recon.nrrd` | Exact-plane round trip; interpolation baseline. |
| `pre_us_sampling_recon.nrrd` | Requested stage pitch without US degradation. |
| `poc_internal.png` | Summary of GT, virtual image, reconstruction, and classes. |
| `trajectory_views.png` | Long-axis damage trajectory diagnostic. |
| `report.txt` | Spacing, PSF, errors, Dice scores, and geometry summary. |
| `tunnel.json`, `helix.json`, or `screw.json` | Physical damage metadata. |

`virtual_us_acquisition_100um.nrrd` is written only with
`--save-acquisition-stack`.

## 5. Explore volumes in GUI

Open reconstructed anatomy:

```bash
python gui.py results/screw/recon_intensity.nrrd
```

Open GT with exact damage mask:

```bash
python gui.py \
  results/screw/ground_truth.nrrd \
  results/screw/ground_truth_damage_mask.nrrd
```

Open reconstruction with selected damage mask:

```bash
python gui.py \
  results/screw/recon_intensity.nrrd \
  results/screw/recon_damage_mask.nrrd
```

GUI provides linked axial/acquired, coronal, and sagittal slices plus larger
registered 3D panel. Available 3D modes:

- surface;
- volume rendering;
- cutaway with active slice;
- three-plane orthogonal opening;
- damage focus with low-opacity brain and opaque red damage.

Slice dragging updates 2D views immediately. Expensive 3D cuts rebuild after
slider release. `Open volume`, `Center cuts`, and `Reset cameras` are available
from toolbar.

## 6. Reconstruct a real ordered sweep

Current real-data path expects already extracted, ordered parallel frames.

Image folder:

```bash
python run_pipeline.py real \
  --frames /absolute/path/to/frames \
  --format folder \
  --pattern '*.png' \
  --dz 0.100 \
  --dy 0.050 \
  --dx 0.050 \
  --seg otsu \
  --damage \
  --out-dir results/real_sample
```

Other inputs:

```bash
python run_pipeline.py real --frames sweep.tiff --format tiff \
  --dz 0.100 --dy 0.050 --dx 0.050 --out-dir results/from_tiff

python run_pipeline.py real --frames dicom_series/ --format dicom \
  --out-dir results/from_dicom

python run_pipeline.py real --frames sweep.npy --format npy \
  --dz 0.100 --dy 0.050 --dx 0.050 --out-dir results/from_numpy
```

`--dz` is inter-frame stage spacing. `--dy` and `--dx` are calibrated in-plane
pixel sizes, not image dimensions. DICOM spacing is used automatically when
present; otherwise provide all three values.

`--damage` invokes current GT-blind hypoechoic, echogenic-rim, and tubular
topology POC. It exports inferred mask, standalone STL/VTP damage object,
context render, and physical measurements under `results/real_sample/damage/`.
For manual thresholding, use `--seg manual --threshold VALUE`.

Standalone damage inference:

```bash
python segment_damage.py results/real_sample/recon_intensity.nrrd \
  --out-dir results/real_sample/damage
```

Inspect segmentation controls with `python segment_damage.py --help`.

### Exploratory outer envelope and cortical-interface candidates

Run the research-only cortical pipeline on a reconstructed intensity volume:

```bash
python segment_cortex.py results/real_sample/recon_intensity.nrrd \
  --out-dir results/real_sample/cortical
```

Defaults use log-domain, spacing-aware despeckling; one connected outer
envelope; a 2.5–8 mm inward cortical band; and strict in-plane Hessian ridge
coherence through neighboring sweep frames. Useful tuning controls include
`--despeckle-mm`, `--envelope-threshold`, `--cortical-depth-min-mm`,
`--cortical-depth-max-mm`, `--fold-percentile`, and
`--min-fold-volume-mm3`.

Outputs include standalone outer-envelope and candidate masks/meshes,
despeckled intensity, cortical-band constraint, raw fold-confidence volume,
component labels, QC renders, and `cortical_metrics.json`. The candidates are
non-semantic bright interfaces. Without manual anatomical labels they do not
identify gyri or sulci and must not be interpreted as insertion-safety or
trajectory-planning guidance.

Inspect candidate components as an isolated magenta overlay in the linked GUI:

```bash
python gui.py \
  results/real_sample/recon_intensity.nrrd \
  results/real_sample/cortical/fold_candidates.nrrd \
  --overlay-name "cortical candidates" \
  --overlay-color "#e326a6"
```

For real B-mode frames, use the newer interface prototype before any 3D
meshing. It separates tissue/background extraction from internal bright-line
detection and does not use the cortical-depth band. Each input directory must
contain ordered neighboring frames named `frame_*.png`:

```bash
python prototype_interface_windows.py /path/to/window_* \
  --out-dir results/interface_review \
  --high-percentile 98 \
  --low-percentile 94 \
  --link-gap-px 3 \
  --min-major-extent-px 40 \
  --min-temporal-span-frames 10 \
  --tracking-tolerance-px 2
```

Outputs compare isolated 2D detections with features that remain connected
through neighboring sweep frames. External tissue/water echoes are classified
separately at component level. Parameters remain pixel/frame based until the
video and stage positions receive independent spatial calibration.

## Current limits

- Virtual ultrasound is controlled image-degradation model, not calibrated
  acoustic wave simulation.
- Internal tissue classification is nearest-intensity placeholder.
- Blind damage segmentation was validated for larger, bright-rimmed tunnel;
  2–3 mm screw track can still be confused with normal anatomy.
- Cortical-interface output is exploratory and non-semantic; non-target tissue
  interfaces, specimen/support boundaries, specular echoes, reverberation,
  shadow edges, and speckle can be selected as candidates.
- Continuous echographic video ingestion, frame-to-position synchronization,
  motion correction, and speed-aware reconstruction are not implemented yet.
- Quantitative results depend on correct stage and pixel calibration.
- Real calf-brain validation remains future work.

## Data policy

Medical data, GT meshes, acquisitions, movies, generated NRRD volumes, renders,
and output meshes are ignored by Git. Keep them outside version control or in
separate controlled data store. Review `git status` before every commit; never
force-add sensitive or identifiable data.
