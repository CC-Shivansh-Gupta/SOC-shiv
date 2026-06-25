"""
Project 3D Gaussians into 2D screen space.

The key insight from Zwicker et al. 2002 (EWA Splatting) and
Kerbl et al. 2023 §4: a 3D Gaussian projects to a 2D Gaussian under
the perspective camera model via the Jacobian of the local affine
approximation.

Given the 3D covariance Σ and Jacobian J of the projective transform:
    Σ' = J W Σ W^T J^T
where W is the viewing transform (rotation only).
The 2D covariance is the upper 2×2 block of Σ'.
"""

import numpy as np
from dataclasses import dataclass
from .gaussian import Gaussian3D, quat_to_rotation


@dataclass
class Camera:
    fx: float           # focal length x (pixels)
    fy: float           # focal length y (pixels)
    cx: float           # principal point x
    cy: float           # principal point y
    width:  int = 800
    height: int = 600
    near: float = 0.1

    @classmethod
    def from_fov(cls, fov_y_deg: float, width: int = 800,
                 height: int = 600) -> "Camera":
        fy = (height / 2) / np.tan(np.radians(fov_y_deg) / 2)
        fx = fy                         # square pixels
        return cls(fx=fx, fy=fy, cx=width/2, cy=height/2,
                   width=width, height=height)


@dataclass
class Projected2DGaussian:
    """A 2D Gaussian on the image plane, ready for rasterization."""
    center: np.ndarray      # (2,) pixel coordinates of the projected mean
    cov2d:  np.ndarray      # (2, 2) 2D covariance in pixel space
    opacity: float
    color:   np.ndarray     # (3,) RGB
    depth:   float          # camera-space depth for sorting


def project_gaussian(g: Gaussian3D, view_mat: np.ndarray,
                     camera: Camera) -> Projected2DGaussian | None:
    """
    Project a single 3D Gaussian to 2D screen space.

    Args:
        g:        3D Gaussian splat
        view_mat: (4, 4) world-to-camera matrix
        camera:   intrinsic parameters

    Returns:
        Projected2DGaussian or None if the Gaussian is behind the camera.
    """
    # --- 1. Transform mean to camera space ---------------------------------
    mean_h = np.append(g.mean, 1.0)
    p_cam  = view_mat @ mean_h       # (4,)
    z      = p_cam[2]                # camera-space depth (negative = in front)

    if z >= -camera.near:            # behind or on the near plane
        return None

    t = -z                           # positive depth value

    # --- 2. Project mean to pixel coords ------------------------------------
    px = camera.fx * p_cam[0] / t + camera.cx
    py = camera.fy * p_cam[1] / t + camera.cy   # y down in image space

    # --- 3. Build the Jacobian of the projective mapping (local affine) ----
    # Partial derivatives of the perspective divide at the current point
    J = np.array([
        [camera.fx / t,           0,   -camera.fx * p_cam[0] / (t*t)],
        [          0,   camera.fy / t,  -camera.fy * p_cam[1] / (t*t)],
    ], dtype=np.float64)

    # Rotation part of view_mat (3×3)
    W = view_mat[:3, :3]

    # --- 4. Project 3D covariance to 2D ------------------------------------
    # Σ_3d in world space
    sigma_3d = g.covariance_3d()

    # Σ_3d in camera space
    sigma_cam = W @ sigma_3d @ W.T   # (3, 3)

    # Σ_2d = J Σ_cam J^T  (2×2)
    sigma_2d = J @ sigma_cam @ J.T   # (2, 2)

    # Add a small isotropic term to avoid singular covariances (§B of paper)
    sigma_2d[0, 0] += 0.3
    sigma_2d[1, 1] += 0.3

    return Projected2DGaussian(
        center=np.array([px, py]),
        cov2d=sigma_2d,
        opacity=g.opacity,
        color=g.color,
        depth=t,
    )


def project_cloud(gaussians, view_mat: np.ndarray,
                  camera: Camera) -> list[Projected2DGaussian]:
    """Project all Gaussians in a cloud, returning depth-sorted list."""
    projected = []
    for g in gaussians.gaussians:
        pg = project_gaussian(g, view_mat, camera)
        if pg is not None:
            projected.append(pg)
    # Sort back-to-front for alpha compositing
    projected.sort(key=lambda p: p.depth, reverse=True)
    return projected


def gaussian_2d_pdf(cov2d: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """
    Evaluate the unnormalised 2D Gaussian response.

    pdf(dx) = exp(-0.5 * dx^T Σ^{-1} dx)

    Args:
        cov2d: (2, 2) covariance matrix
        dx:    (..., 2) offset from centre

    Returns:
        (...,) response values in [0, 1]
    """
    det = cov2d[0,0]*cov2d[1,1] - cov2d[0,1]*cov2d[1,0]
    if abs(det) < 1e-14:
        return np.zeros(dx.shape[:-1])

    inv = np.array([
        [ cov2d[1,1], -cov2d[0,1]],
        [-cov2d[1,0],  cov2d[0,0]],
    ]) / det

    # Mahalanobis distance  dx^T Σ^{-1} dx
    mhd = np.einsum("...i,ij,...j->...", dx, inv, dx)
    return np.exp(-0.5 * mhd)
