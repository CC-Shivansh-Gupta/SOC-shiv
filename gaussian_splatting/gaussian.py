"""
3D Gaussian primitive.

Each Gaussian is defined by:
  μ  (mean)       — 3D position in world space
  q  (quaternion) — rotation of the Gaussian ellipsoid
  s  (scale)      — per-axis scale (log-scale in optimisation)
  α  (opacity)    — sigmoid-activated scalar in [0, 1]
  c  (color)      — RGB from spherical harmonics (degree-0 = constant colour)

The 3D covariance matrix Σ = R S S^T R^T where
  R = rotation_matrix(q)
  S = diag(s)

Reference: §4 of Kerbl et al. 2023
"""

import numpy as np
from dataclasses import dataclass, field


def quat_to_rotation(q: np.ndarray) -> np.ndarray:
    """
    Convert a unit quaternion [w, x, y, z] to a 3×3 rotation matrix.
    Uses the standard formula from the paper's supplemental.
    """
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),       1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),       2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


@dataclass
class Gaussian3D:
    """A single 3D Gaussian splat."""
    mean: np.ndarray                        # (3,)  world-space centre
    quaternion: np.ndarray                  # (4,)  [w, x, y, z] unit quaternion
    scale: np.ndarray                       # (3,)  per-axis scale (positive)
    opacity: float = 0.8                    # α ∈ (0, 1)
    color: np.ndarray = field(             # RGB ∈ [0, 1]
        default_factory=lambda: np.array([0.5, 0.5, 0.5]))

    def covariance_3d(self) -> np.ndarray:
        """Σ = R S² R^T  (3×3 positive semi-definite matrix)."""
        R = quat_to_rotation(self.quaternion)
        S = np.diag(self.scale)
        return R @ S @ S.T @ R.T

    def __repr__(self):
        return (f"Gaussian3D(pos={self.mean.round(3)}, "
                f"scale={self.scale.round(3)}, α={self.opacity:.2f})")


class GaussianCloud:
    """Collection of 3D Gaussians representing a scene."""

    def __init__(self):
        self.gaussians: list[Gaussian3D] = []

    def add(self, g: Gaussian3D):
        self.gaussians.append(g)

    def __len__(self):
        return len(self.gaussians)

    @classmethod
    def random_scene(cls, n: int = 500, seed: int = 0) -> "GaussianCloud":
        """Create a random cloud for quick testing."""
        rng = np.random.default_rng(seed)
        cloud = cls()
        for _ in range(n):
            q = rng.standard_normal(4)
            q /= np.linalg.norm(q)
            cloud.add(Gaussian3D(
                mean=rng.uniform(-2, 2, 3),
                quaternion=q,
                scale=rng.uniform(0.01, 0.2, 3),
                opacity=float(rng.uniform(0.3, 0.95)),
                color=rng.uniform(0.1, 0.9, 3),
            ))
        return cloud

    @classmethod
    def from_arrays(cls, means: np.ndarray, quats: np.ndarray,
                    scales: np.ndarray, opacities: np.ndarray,
                    colors: np.ndarray) -> "GaussianCloud":
        """Build a cloud from batched numpy arrays (N, *)."""
        cloud = cls()
        for i in range(len(means)):
            cloud.add(Gaussian3D(
                mean=means[i],
                quaternion=quats[i],
                scale=scales[i],
                opacity=float(opacities[i]),
                color=colors[i],
            ))
        return cloud

    def to_arrays(self):
        """Return (means, quats, scales, opacities, colors) as stacked arrays."""
        means     = np.stack([g.mean        for g in self.gaussians])
        quats     = np.stack([g.quaternion  for g in self.gaussians])
        scales    = np.stack([g.scale       for g in self.gaussians])
        opacities = np.array([g.opacity     for g in self.gaussians])
        colors    = np.stack([g.color       for g in self.gaussians])
        return means, quats, scales, opacities, colors
