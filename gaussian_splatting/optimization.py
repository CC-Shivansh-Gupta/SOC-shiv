"""
Simplified gradient-based optimisation of Gaussian parameters.

The full training loop from Kerbl et al. 2023 uses PyTorch autograd +
a custom CUDA rasterizer. This module implements the loss functions,
densification heuristics, and the training loop structure in pure NumPy
so the mechanics are visible without CUDA.

Full pipeline (§5 of the paper):
  1. Initialise Gaussians from SfM point cloud
  2. For each training view:
      a. Rasterise → image
      b. Compute L1 + D-SSIM loss vs. ground-truth
      c. Backprop (handled by PyTorch in the real code)
      d. Adam update
      e. Adaptive density control every 100 iterations:
           - Clone Gaussians with large positional gradient (under-reconstruction)
           - Split Gaussians that are too large
           - Prune Gaussians with low opacity
"""

import numpy as np
from dataclasses import dataclass
from .gaussian import Gaussian3D, GaussianCloud


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def l1_loss(rendered: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(rendered - target)))


def ssim_loss(rendered: np.ndarray, target: np.ndarray,
              window_size: int = 11, C1: float = 0.01**2,
              C2: float = 0.03**2) -> float:
    """
    Simplified SSIM between two (H, W, 3) images.
    Uses a uniform window instead of a Gaussian window for simplicity.
    """
    from scipy.ndimage import uniform_filter
    w = window_size

    def _ssim_channel(x, y):
        mu_x = uniform_filter(x, w)
        mu_y = uniform_filter(y, w)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x2 = uniform_filter(x*x, w) - mu_x2
        sigma_y2 = uniform_filter(y*y, w) - mu_y2
        sigma_xy = uniform_filter(x*y, w) - mu_xy
        num = (2*mu_xy + C1) * (2*sigma_xy + C2)
        den = (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
        return np.mean(num / (den + 1e-10))

    ssim_vals = [_ssim_channel(rendered[..., c], target[..., c]) for c in range(3)]
    return float(1.0 - np.mean(ssim_vals))


def combined_loss(rendered: np.ndarray, target: np.ndarray,
                  lambda_dssim: float = 0.2) -> float:
    """L = (1 - λ) * L1 + λ * D-SSIM  (Equation 7 in the paper)."""
    return (1 - lambda_dssim) * l1_loss(rendered, target) + \
           lambda_dssim * ssim_loss(rendered, target)


# ---------------------------------------------------------------------------
# Adaptive density control
# ---------------------------------------------------------------------------

@dataclass
class DensificationStats:
    grad_accum: np.ndarray      # (N,) accumulated positional gradients
    count:      np.ndarray      # (N,) how many views contributed


def clone_gaussians(cloud: GaussianCloud, grad_threshold: float = 0.002,
                    stats: DensificationStats | None = None,
                    rng: np.random.Generator | None = None) -> GaussianCloud:
    """
    Clone small Gaussians that have high positional gradient.
    These correspond to under-reconstructed regions.
    """
    if rng is None:
        rng = np.random.default_rng()

    new_cloud = GaussianCloud()
    for i, g in enumerate(cloud.gaussians):
        new_cloud.add(g)
        # If gradient is high and the Gaussian is small → clone
        if stats is not None:
            avg_grad = stats.grad_accum[i] / max(stats.count[i], 1)
            is_small = np.max(g.scale) < 0.05
            if avg_grad > grad_threshold and is_small:
                # Clone with a small positional jitter
                clone = Gaussian3D(
                    mean=g.mean + rng.normal(0, np.max(g.scale) * 0.5, 3),
                    quaternion=g.quaternion.copy(),
                    scale=g.scale.copy(),
                    opacity=g.opacity,
                    color=g.color.copy(),
                )
                new_cloud.add(clone)
    return new_cloud


def split_gaussians(cloud: GaussianCloud, grad_threshold: float = 0.002,
                    scale_threshold: float = 0.1,
                    stats: DensificationStats | None = None,
                    rng: np.random.Generator | None = None) -> GaussianCloud:
    """
    Split large Gaussians with high gradient into two smaller ones.
    These cover too large a region (over-reconstruction).
    """
    if rng is None:
        rng = np.random.default_rng()

    new_cloud = GaussianCloud()
    for i, g in enumerate(cloud.gaussians):
        should_split = False
        if stats is not None:
            avg_grad = stats.grad_accum[i] / max(stats.count[i], 1)
            is_large = np.max(g.scale) > scale_threshold
            should_split = avg_grad > grad_threshold and is_large

        if should_split:
            # Sample two child positions along the longest axis
            R = np.eye(3)   # simplified: axis-aligned
            axis = np.argmax(g.scale)
            offset = np.zeros(3)
            offset[axis] = g.scale[axis] * 0.5

            for sign in [+1, -1]:
                child = Gaussian3D(
                    mean=g.mean + sign * R @ offset,
                    quaternion=g.quaternion.copy(),
                    scale=g.scale / 1.6,        # φ = 1.6 from the paper
                    opacity=g.opacity,
                    color=g.color.copy(),
                )
                new_cloud.add(child)
        else:
            new_cloud.add(g)

    return new_cloud


def prune_gaussians(cloud: GaussianCloud,
                    opacity_threshold: float = 0.005,
                    max_world_size: float = 5.0) -> GaussianCloud:
    """Remove Gaussians that are transparent or outside the scene."""
    new_cloud = GaussianCloud()
    for g in cloud.gaussians:
        if g.opacity < opacity_threshold:
            continue
        if np.any(np.abs(g.mean) > max_world_size):
            continue
        new_cloud.add(g)
    return new_cloud


# ---------------------------------------------------------------------------
# Training loop (structure only — no autograd)
# ---------------------------------------------------------------------------

def training_loop_sketch(cloud: GaussianCloud, train_views: list,
                         n_iters: int = 30_000,
                         densify_from: int = 500,
                         densify_every: int = 100,
                         densify_until: int = 15_000,
                         opacity_reset_every: int = 3000) -> GaussianCloud:
    """
    Skeleton of the 3DGS training loop (Algorithm 1 in the paper).

    In the real implementation this drives PyTorch autograd + Adam.
    Here we just print what would happen at each step.

    Args:
        cloud:      Initial GaussianCloud (from SfM or random init)
        train_views: List of (image, camera) pairs
        n_iters:    Total number of gradient steps

    Returns:
        Optimised GaussianCloud
    """
    rng = np.random.default_rng(42)
    print(f"Starting training: {len(cloud)} Gaussians, {n_iters} iterations")

    for iteration in range(1, n_iters + 1):
        # Pick a random training view
        view_idx = rng.integers(len(train_views))
        # img, cam = train_views[view_idx]

        # --- forward pass ---
        # rendered = renderer.render(project_cloud(cloud, cam.view_matrix, cam))
        # loss = combined_loss(rendered, img)

        # --- backward pass (autograd in real impl) ---
        # loss.backward()
        # optimiser.step()

        # --- adaptive density control ---
        if (densify_from <= iteration <= densify_until and
                iteration % densify_every == 0):
            cloud = clone_gaussians(cloud, rng=rng)
            cloud = split_gaussians(cloud, rng=rng)
            cloud = prune_gaussians(cloud)
            print(f"  [{iteration:6d}] Densified → {len(cloud)} Gaussians")

        # Periodically reset opacity to let pruning work
        if iteration % opacity_reset_every == 0:
            for g in cloud.gaussians:
                g.opacity = min(g.opacity, 0.01)
            print(f"  [{iteration:6d}] Opacity reset")

        if iteration % 5000 == 0:
            print(f"  [{iteration:6d}] checkpoint")

    print(f"Training complete: {len(cloud)} Gaussians")
    return cloud
