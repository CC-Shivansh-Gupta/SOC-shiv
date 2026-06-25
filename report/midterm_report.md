# SOC 2025 — 3D Gaussian Splatting: Midterm Submission Report

**Student:** Shivi  
**Mentor:** (TBD)  
**Project:** 3D Gaussian Splatting — Theory to Implementation  
**Report Date:** June 25, 2025  
**Repository:** https://github.com/shivi/soc-gaussian-splatting *(to be pushed)*

---

## 1. Project Overview

This project explores **3D Gaussian Splatting (3DGS)**, a real-time novel-view synthesis technique introduced by Kerbl et al. at SIGGRAPH 2023. Unlike Neural Radiance Fields (NeRFs) which rely on implicit MLP representations queried along camera rays, 3DGS represents a scene as a collection of explicit, learnable 3D Gaussian primitives that can be rendered at ≥ 30 fps at 1080p.

The project spans three pillars:

| Pillar | Focus |
|--------|-------|
| **Foundations** | Rasterization, projective geometry, depth buffering |
| **Core Algorithm** | 3D Gaussian representation, EWA projection, alpha compositing |
| **Implementation** | Python reference implementations + conceptual training loop |

---

## 2. Learning Roadmap & Progress

### Week 1–2: Rasterization Foundations

**Resource:** [Scratchapixel — Rasterization Practical Implementation](https://www.scratchapixel.com/lessons/3d-basic-rendering/rasterization-practical-implementation/overview-rasterization-algorithm.html)

Rasterization is the foundational rendering primitive that Gaussian Splatting builds on. I implemented a full software rasterizer (`rasterization/rasterizer.py`) covering:

- **Perspective projection** via a 4×4 projection matrix (FOV → NDC → screen)
- **Bounding-box culling** per triangle (reject pixels outside the AABB)
- **Barycentric coordinates** for point-in-triangle tests and attribute interpolation
- **Z-buffer / depth buffer** to resolve visibility when triangles overlap
- **Gouraud shading** through perspective-correct barycentric interpolation of vertex colours

The key insight that connects rasterization to Gaussian Splatting: both are **object-centric** rendering methods. The outer loop is over primitives (triangles / splats), not rays. This is why both approaches are GPU-friendly and fast.

**Implemented:** `rasterization/rasterizer.py`, `rasterization/demo.py`  
**Demo:** Renders a coloured cube with correct occlusion using the depth buffer.

---

### Week 3–4: The 3DGS Paper Deep-Dive

**Resource:** [Kerbl et al. 2023 — arXiv 2308.04079](https://arxiv.org/abs/2308.04079)

#### 2.1 Scene Representation

A scene is represented as a set of N 3D Gaussians, each parameterised by:

| Parameter | Symbol | Meaning |
|-----------|--------|---------|
| Position | **μ** ∈ ℝ³ | World-space centre |
| Rotation | **q** ∈ ℝ⁴ | Unit quaternion defining orientation |
| Scale | **s** ∈ ℝ³ | Per-axis half-widths (log-scale during optimisation) |
| Opacity | **α** ∈ (0,1) | Visibility / density |
| Colour | **c** | Spherical harmonic coefficients (degree 0–3) |

The 3D covariance matrix is reconstructed as:

```
Σ = R · S · S^T · R^T
```

where R = `quat_to_rotation(q)` and S = `diag(s)`. This factorisation guarantees Σ is positive semi-definite and keeps quaternions + scales as the learnable parameters (never learning Σ directly avoids non-PSD degeneracies).

#### 2.2 Projecting 3D Gaussians to 2D (EWA Splatting)

Given a camera with extrinsic matrix W (rotation) and focal lengths (f_x, f_y), the local Jacobian of the perspective projection at the Gaussian's mean position is:

```
J = [ f_x/t   0    -f_x·x/t² ]
    [   0    f_y/t  -f_y·y/t² ]
```

where t = -z_cam (positive depth). The 2D covariance on the image plane is:

```
Σ' = J · W · Σ · W^T · J^T
```

This is the **EWA (Elliptical Weighted Average) splatting** formula from Zwicker et al. 2002, adapted for the pinhole camera model. A small isotropic term (0.3 pixels) is added to prevent degenerate 2D Gaussians.

**Implemented:** `gaussian_splatting/projection.py`

#### 2.3 Tile-Based Rasterisation

The paper's renderer divides the screen into 16×16 tiles. For each tile, it builds a sorted list of overlapping Gaussians and composites them front-to-back:

```
C(p) = Σ_i  c_i · α_i · G_i(p) · T_i(p)

T_i(p) = Π_{j < i}  (1 - α_j · G_j(p))
```

where G_i(p) = exp(−½ dx^T Σ'^{−1} dx) is the 2D Gaussian response at pixel p.

I implemented both a simple back-to-front compositor and a tile-based version (`gaussian_splatting/renderer.py`) that mirrors the CUDA kernel structure for learning purposes.

#### 2.4 Adaptive Density Control

The most novel contribution of the paper is the **densification strategy** (§5):

1. **Clone** small Gaussians with large 2D positional gradients (under-reconstructed regions)
2. **Split** large Gaussians with large gradients into two smaller ones (over-reconstructed regions)
3. **Prune** Gaussians with opacity below a threshold (α < 0.005)
4. **Reset opacity** periodically to allow pruning to remove floaters

**Implemented:** `gaussian_splatting/optimization.py` (structure + loss functions)

---

### Week 5–6: Implementation, Visualisation, and Exploration

#### Resources studied:
- [Gaussian Splatting Explained Through Code (Notion)](https://karthik-ragunath-ananda-kumar-blogs.notion.site/Gaussian-Splatting-Explained-Through-Code-34211b898cc48030b2e4d5ee1f956bdf)
- [Awesome 3D Gaussian Splatting (mrnerf.github.io)](https://mrnerf.github.io/awesome-3D-gaussian-splatting/)
- [Marble WorldLabs](https://marble.worldlabs.ai/) — real-world deployment of 3DGS for spatial AI

#### What I implemented:
- Full 3D Gaussian primitive class with covariance computation
- Camera model with intrinsic/extrinsic parameters
- EWA projection of individual Gaussians to 2D
- Alpha compositing renderer (CPU reference)
- Tile-based renderer mirroring the paper's GPU structure
- Densification heuristics (clone / split / prune)
- Loss functions: L1 + D-SSIM

#### Demo results:
Running `python gaussian_splatting/demo.py` renders a sphere of 400 coloured Gaussians from a given viewpoint, demonstrating the full projection + compositing pipeline.

---

## 3. Key Concepts Understood

### 3.1 Why Gaussians and Not Triangles?

| | Triangles (Rasterization) | 3D Gaussians |
|---|---|---|
| Geometry | Hard boundary | Soft, fuzzy boundary |
| Representation | Discrete surface | Continuous volumetric |
| Differentiability | Hard (at edges) | Smooth everywhere |
| Optimisation | Topology fixed | Adaptive (clone/split/prune) |
| Real-time | Yes (GPU rast) | Yes (CUDA tile rast) |

Gaussians are differentiable everywhere, making them ideal for gradient-based optimisation from multi-view images.

### 3.2 The Role of Spherical Harmonics

Each Gaussian stores SH coefficients instead of a fixed RGB colour to model **view-dependent appearance** (specularities, reflections). Degree-0 SH = constant colour; degree-3 SH = 48 coefficients per channel capturing complex view-dependent effects.

### 3.3 Connection to NeRF

Both NeRF and 3DGS solve **novel view synthesis** — rendering a scene from unseen viewpoints given a set of posed training images. The key differences:

- **NeRF**: implicit (MLP), ray marching, slow render, no explicit geometry
- **3DGS**: explicit (Gaussians), rasterization-based, real-time, geometric structure visible

### 3.4 Real-World Applications (from Resources)

From exploring [r/GaussianSplatting](https://www.reddit.com/r/GaussianSplatting) and [Marble WorldLabs](https://marble.worldlabs.ai/):
- **Real estate**: virtual tours with photorealistic quality, better than traditional 360° photos
- **SLAM** (Simultaneous Localisation and Mapping): combining 3DGS with camera tracking for robotics/AR
- **Digital twins**: capturing industrial or cultural heritage sites
- **Film/VFX**: photorealistic background capture

---

## 4. Implementation Structure

```
soc-gaussian-splatting/
├── rasterization/
│   ├── rasterizer.py        # Triangle rasterizer (perspective proj, z-buffer, Gouraud)
│   └── demo.py              # Renders a coloured cube
├── gaussian_splatting/
│   ├── gaussian.py          # 3D Gaussian primitive, GaussianCloud collection
│   ├── projection.py        # EWA projection 3D→2D, Camera model
│   ├── renderer.py          # Alpha compositor + tile-based renderer
│   ├── optimization.py      # Loss functions, densification heuristics, training sketch
│   └── demo.py              # Renders a sphere of 400 Gaussians
├── report/
│   └── midterm_report.md    # This document
└── requirements.txt
```

---

## 5. Running the Demos

```bash
pip install -r requirements.txt

# Triangle rasterization
python rasterization/demo.py

# Gaussian splatting
python gaussian_splatting/demo.py
```

Outputs are saved to `outputs/`.

---

## 6. Remaining Work (Second Half)

| Task | Priority | Notes |
|------|----------|-------|
| PyTorch autograd training loop | High | Replace the numpy sketch with actual backprop |
| SfM initialisation | High | Load COLMAP .ply point clouds as initial Gaussians |
| Spherical harmonics (degree 1–3) | Medium | View-dependent colour |
| Camera pose handling (COLMAP) | Medium | Load poses from transforms.json / images.txt |
| CUDA tile rasterizer | Medium | Port to `diff-gaussian-rasterization` |
| Quantitative evaluation | Medium | PSNR / SSIM on NeRF Synthetic dataset |
| SLAM integration | Low | Study MonoGS / SplaTAM |
| Web viewer | Low | Export to `.splat` format for online viewers |

---

## 7. Resources

| Resource | What I Used It For |
|----------|--------------------|
| [Scratchapixel — Rasterization](https://www.scratchapixel.com/lessons/3d-basic-rendering/rasterization-practical-implementation/overview-rasterization-algorithm.html) | Foundations: projection, depth buffer, barycentric coords |
| [Kerbl et al. 2023 (arXiv 2308.04079)](https://arxiv.org/abs/2308.04079) | Primary reference for 3DGS algorithm |
| [Gaussian Splatting Through Code (Notion)](https://karthik-ragunath-ananda-kumar-blogs.notion.site/Gaussian-Splatting-Explained-Through-Code-34211b898cc48030b2e4d5ee1f956bdf) | Code-level walkthrough of the official implementation |
| [Awesome 3DGS (mrnerf.github.io)](https://mrnerf.github.io/awesome-3D-gaussian-splatting/) | Survey of downstream work: SLAM, large-scale, dynamic scenes |
| [Marble WorldLabs](https://marble.worldlabs.ai/) | Real-world deployment context |
| [r/GaussianSplatting](https://www.reddit.com/r/GaussianSplatting) | Community applications and use-cases |

---

## 8. Reflections

The most surprising thing I learned is how **simple** the core algorithm is once you understand the EWA projection formula. The complexity in the paper's GPU implementation is almost entirely about performance (tile sorting, CUDA warps) rather than algorithmic novelty. The mathematical insight — that a 3D Gaussian remains a Gaussian under perspective projection via the local Jacobian — is elegant and follows directly from linear algebra.

The adaptive density control is the paper's most practically important contribution: without clone/split/prune, gradient-based optimisation of a fixed set of Gaussians would not recover fine scene detail.

The connection to rasterization that the scratchapixel resource clarified: both triangle rasterization and Gaussian splatting loop over primitives (not rays), use depth sorting for visibility, and exploit the GPU's ability to process many primitives in parallel. Gaussian Splatting is, in a sense, a differentiable rasterizer where the primitives are fuzzy and learnable.
