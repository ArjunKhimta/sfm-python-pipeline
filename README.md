<div align="center">

# 🚜 SfM Tractor: Structure-from-Motion from Scratch

**A from-scratch incremental Structure-from-Motion pipeline in Python that rebuilds a sparse 3D point cloud from 30 ordinary photos, with a COLMAP baseline for comparison and a case study on where classical SfM breaks down.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![PyVista](https://img.shields.io/badge/PyVista-3D%20viewer-2E86C1)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

<img src="assets/perspective.png" width="640" alt="Sparse reconstruction, perspective view">

</div>

---

## Table of Contents

- [Overview](#overview)
- [Headline Numbers](#headline-numbers)
- [Pipeline](#pipeline)
- [Project Structure](#project-structure)
- [Module Guide](#module-guide)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Results](#results)
- [Analysis: Where Classical SfM Runs Out of Runway](#analysis-where-classical-sfm-runs-out-of-runway)
- [Tech Stack](#tech-stack)
- [License](#license)

## Overview

This project reconstructs a sparse 3D point cloud of a John Deere tractor from **30 internet-sourced 2D photos**. It uses NumPy, SciPy, OpenCV primitives (SIFT, BFMatcher) and PyVista. The core multi-view geometry is **implemented in readable code rather than called as black boxes**:

- the normalised 8-point algorithm
- RANSAC with Sampson distance
- DLT triangulation
- sparse bundle adjustment

A COLMAP wrapper (`run_colmap.py`) ships alongside as a production baseline for comparison.

## Headline Numbers

From the last full run on 30 images:

| Metric | Value |
|---|---|
| Cameras registered | **30 / 30** (0 skipped) |
| Triangulated 3D points | **10,833** raw → 10,395 after outlier filter |
| Reprojection RMSE | **1.78 px → 1.39 px** after bundle adjustment (22% reduction) |
| Bundle adjustment | 25,599 observations, 32,673 free parameters, ~27 s |

## Pipeline

```mermaid
flowchart LR
    A[📷 Ordered images] --> B[SIFT features +<br/>Lowe ratio matching]
    B --> C[Essential matrix<br/>RANSAC]
    C --> D[Pose recovery<br/>image 0 ↔ 1]
    D --> E[DLT triangulation<br/>initial cloud]
    E --> F{More images?}
    F -- yes --> G[Match i ↔ i−1<br/>PnP-RANSAC pose]
    G --> H[Triangulate<br/>new points]
    H --> F
    F -- no --> I[Sparse bundle<br/>adjustment]
    I --> J[Outlier filter]
    J --> K[🧊 Coloured .ply +<br/>4-view renders]
```

1. **Features**: SIFT keypoints and descriptors, matched by brute force with Lowe's ratio test.
2. **Two-view initialisation**: the essential matrix comes from RANSAC and `recoverPose` resolves the cheirality ambiguity. Images 0 and 1 define the world frame.
3. **Incremental registration**: each new image is matched against the previous one. `solvePnPRansac` on already-triangulated points fixes its pose, then the remaining matches are triangulated.
4. **Bundle adjustment**: all camera poses and 3D points are refined jointly with `scipy.optimize.least_squares`, using an explicit Jacobian sparsity pattern. Camera 0 is fixed to remove the gauge freedom.
5. **Output**: percentile-based outlier filtering, a coloured `.ply` export and offscreen PyVista renders.

## Project Structure

```
sfm-python-pipeline/
├── run_sfm.py               # Main entry point: full from-scratch reconstruction
├── run_colmap.py            # COLMAP CLI wrapper (baseline for comparison)
│
├── sfm/                     # The from-scratch SfM package
│   ├── __init__.py
│   ├── io_utils.py          # Image loading, intrinsics estimate, .ply writer
│   ├── features.py          # SIFT detection, ratio-test matching, match drawing
│   ├── geometry.py          # 8-point F, RANSAC (Sampson), essential matrix, pose recovery
│   ├── triangulation.py     # DLT triangulation, reprojection error, cheirality, colour sampling
│   ├── pipeline.py          # Reconstruction dataclass + incremental SfM loop
│   ├── bundle_adjustment.py # Sparse global refinement with explicit Jacobian sparsity
│   └── viewer.py            # PyVista viewer, 4-view screenshots, outlier filter
│
├── demos/                   # Step-by-step walkthroughs on a single image pair
│   ├── features.py          # Step 1: SIFT + match visualisation
│   ├── geometry.py          # Step 2: from-scratch 8-point F + RANSAC vs OpenCV
│   └── triangulation.py     # Step 3: two-view pose + first triangulated cloud
│
├── samples/                 # 5 reference frames (0000.jpg – 0004.jpg)
├── assets/                  # Rendered result images used in this README
├── requirements.txt
└── LICENSE
```

Folders created at runtime (all git-ignored): `images/` for your input photos, `output/` for pipeline results and `workspace/` for COLMAP's working files.

## Module Guide

Each module is small enough to read from start to finish:

| Module | Responsibility |
|---|---|
| `sfm/io_utils.py` | Loads images, lists an image directory, estimates intrinsics `K` from image dimensions and writes coloured `.ply` clouds. |
| `sfm/features.py` | SIFT detection, Lowe-ratio brute-force matching and match visualisation for debugging. |
| `sfm/geometry.py` | From-scratch **normalised 8-point** fundamental matrix, RANSAC with Sampson distance and an adaptive iteration count, and `E = KᵀFK`. The pipeline itself uses `cv2.findEssentialMat` (Nistér 5-point) for accuracy; the from-scratch 8-point stays as an educational comparison in the demo. Pose recovery uses `cv2.recoverPose` to handle the cheirality bookkeeping. |
| `sfm/triangulation.py` | **DLT triangulation** from scratch (a 4×4 SVD per point), reprojection error, cheirality check and per-point colour sampling. |
| `sfm/pipeline.py` | The `Reconstruction` dataclass and the incremental SfM loop. `initialize_pair` bootstraps the world frame from images 0 and 1. `add_image` matches image *i* against *i−1*, runs `solvePnPRansac` on already-triangulated features to fix the new pose, then triangulates the remaining matches. |
| `sfm/bundle_adjustment.py` | Sparse global refinement via `scipy.optimize.least_squares` with an explicit Jacobian sparsity pattern. Camera 0 is fixed to remove gauge ambiguity. All other camera poses and 3D points are optimised jointly against every 2D observation. |
| `sfm/viewer.py` | PyVista interactive viewer, offscreen 4-view screenshots (front, side, top and perspective) and a percentile-based outlier filter. |

## Getting Started

### Prerequisites

- Python **3.11+** (developed on 3.13)
- *(Optional)* [COLMAP](https://colmap.github.io/) for the baseline comparison. On macOS: `brew install colmap`.

### Installation

```bash
git clone https://github.com/ArjunKhimta/sfm-python-pipeline.git
cd sfm-python-pipeline

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Input images

The 30 tractor photos were sourced from the web and are **not redistributed** here. `samples/` holds 5 frames for reference and for the demos.

To run the full pipeline, supply your own sequence:

- **20–40 photos** of a single rigid object, shot in one session
- Walk around the object with **heavy overlap** between consecutive frames
- **Name the files in shooting order** (alphabetical order must match), because `add_image` registers each frame against the previous one
- Put them in `images/`

## Usage

### Full reconstruction

```bash
python3 run_sfm.py --refine --screenshots      # reconstruct, bundle adjust, save 4-view PNGs
python3 run_sfm.py --refine --show             # ...and open the interactive PyVista window
```

| Flag | Default | Description |
|---|---|---|
| `--image-dir` | `images` | Folder of ordered input photos |
| `--output` | `output/tractor_sparse.ply` | Output point cloud |
| `--save-state` | `output/reconstruction.pkl` | Pickled `Reconstruction` (cameras + observations) |
| `--max-dim` | `1024` | Longest image side after resizing |
| `--ratio` | `0.75` | Lowe ratio-test threshold |
| `--ransac-thresh` | `1.0` | RANSAC inlier threshold (px) |
| `--reproj-thresh` | `4.0` | Max reprojection error for new 3D points (px) |
| `--refine` | off | Run bundle adjustment |
| `--ba-iters` | `50` | Bundle adjustment iterations |
| `--screenshots` | off | Render front/side/top/perspective PNGs to `output/views/` |
| `--show` | off | Open the interactive 3D viewer |

**Outputs** (in `output/`):

- `tractor_sparse.ply`: the coloured 3D point cloud
- `reconstruction.pkl`: the pickled `Reconstruction`, for re-analysis
- `views/{front,side,top,perspective}.png`: the standard-view screenshots

### Step-by-step demos

Run these from the project root. They use the sample pair by default:

```bash
python3 -m demos.features          # SIFT + matches side by side
python3 -m demos.geometry          # 8-point F + RANSAC vs OpenCV
python3 -m demos.triangulation     # first triangulated cloud -> output/pair_cloud.ply
```

Every demo also accepts `--img1` and `--img2`, for example `--img1 samples/0002.jpg --img2 samples/0003.jpg`.

### COLMAP baseline

```bash
python3 run_colmap.py
```

This runs COLMAP's feature extraction, exhaustive matching and sparse mapper on `images/` (CPU only), then exports `workspace/tractor_sparse.ply`. The focus of the project is the from-scratch pipeline. COLMAP is kept only as a sanity benchmark.

## Results

These screenshots were rendered offscreen by `sfm/viewer.py` from the sparse cloud after bundle adjustment.

| Front | Side | Top | Perspective |
|---|---|---|---|
| ![front](assets/front.png) | ![side](assets/side.png) | ![top](assets/top.png) | ![perspective](assets/perspective.png) |

**The full sparse cloud.** The courtyard walls resolve into a clean rectangular footprint, while the tractor at the centre is sparse by comparison. The [analysis](#analysis-where-classical-sfm-runs-out-of-runway) explains why.

![sparse cloud](assets/camera_poses.png)

**The same reconstruction, zoomed out:**

![sparse cloud wide](assets/tractor.png)

## Analysis: Where Classical SfM Runs Out of Runway

The reconstruction succeeds on the courtyard background, but the **tractor itself reconstructs poorly**. This "Ghost Tractor" failure mode is a case study in the assumptions classical SfM quietly relies on, not a bug in the code.

**1. Specular green paint breaks SIFT's appearance-consistency assumption.**
SIFT, like every descriptor built on gradient histograms, assumes a feature looks roughly the same from viewpoints separated by moderate baselines. That is a *Lambertian* assumption: diffuse surfaces re-radiate light identically in every direction. Specular surfaces don't. Their highlights depend on the viewpoint, so the "same" point on the paint produces different gradient patterns in adjacent cameras. Descriptors that should match don't, Lowe's ratio test discards them, and the tractor body ends up starved of correspondences.

**2. The glass cabin destroys the single-depth assumption per pixel.**
Every triangulation step assumes a matched pixel corresponds to a single 3D surface point. A transparent cabin window is two surfaces at different depths blended into one pixel, plus a refracted view of what's behind. Any feature the matcher accepts there is triangulated to an inconsistent depth and then filtered out as a cheirality or reprojection outlier.

**3. Where matches survive, they're on the matte brick walls and ground.**
Those surfaces satisfy the Lambertian assumption cleanly. The reconstructed cloud is dense over the environment and sparse over the object we actually care about, which is the opposite of what a naive user would expect from "photos of a tractor".

**Takeaway:** classical multi-view geometry is a photometric method disguised as a geometric one. A shiny, partly transparent object needs methods that don't rely on static appearance patches:

- photometric stereo with controlled lighting
- active depth sensors
- learned neural fields (NeRF, Gaussian Splatting) that model view-dependent radiance explicitly

Each is a different tool for a different failure mode.

## Tech Stack

| Purpose | Tools |
|---|---|
| Feature detection and matching | OpenCV (SIFT, BFMatcher) |
| Linear algebra and geometry | NumPy |
| Non-linear optimisation | SciPy (`least_squares` with sparse Jacobian) |
| 3D visualisation | PyVista |
| Baseline | COLMAP |

## License

This project is licensed under the [MIT License](LICENSE). The input photos are not included and remain the property of their respective owners.

---

<div align="center">

Built by **Arjun Singh Khimta** · [GitHub](https://github.com/ArjunKhimta) · [LinkedIn](https://www.linkedin.com/in/arjunsinghkhimta)

</div>
