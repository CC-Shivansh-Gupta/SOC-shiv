"""
Triangle rasterizer from scratch.

Implements the core rasterization pipeline:
  1. Perspective projection (3D → 2D NDC → screen)
  2. Bounding-box culling per triangle
  3. Barycentric coordinate test for pixel coverage
  4. Z-buffer (depth buffer) for visibility
  5. Gouraud shading via barycentric interpolation

Reference: https://www.scratchapixel.com/lessons/3d-basic-rendering/
           rasterization-practical-implementation/overview-rasterization-algorithm.html
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class Camera:
    fov_y: float = 60.0       # vertical field of view in degrees
    near: float = 0.1
    far: float = 100.0
    width: int = 800
    height: int = 600

    @property
    def aspect(self) -> float:
        return self.width / self.height

    def projection_matrix(self) -> np.ndarray:
        """OpenGL-style perspective projection matrix."""
        f = 1.0 / np.tan(np.radians(self.fov_y) / 2.0)
        n, fa = self.near, self.far
        return np.array([
            [f / self.aspect, 0,               0,                    0],
            [0,               f,               0,                    0],
            [0,               0,  (fa + n)/(n - fa), (2*fa*n)/(n - fa)],
            [0,               0,              -1,                    0],
        ], dtype=np.float64)


def project_vertices(vertices: np.ndarray, view_mat: np.ndarray,
                     proj_mat: np.ndarray, camera: Camera) -> tuple:
    """
    Project 3D world-space vertices to 2D screen-space pixel coordinates.

    Args:
        vertices: (N, 3) array of 3D positions
        view_mat: (4, 4) world-to-camera transform
        proj_mat: (4, 4) perspective projection matrix
        camera:   Camera parameters

    Returns:
        screen_coords: (N, 2) pixel coordinates
        depths:        (N,)   camera-space Z values (for z-buffer)
        valid:         (N,)   bool mask — False for vertices behind the near plane
    """
    N = len(vertices)
    # Homogeneous world coords
    ones = np.ones((N, 1))
    v_h = np.hstack([vertices, ones])           # (N, 4)

    # Camera space
    v_cam = (view_mat @ v_h.T).T                # (N, 4)
    depths = v_cam[:, 2]

    # Clip space
    v_clip = (proj_mat @ v_cam.T).T             # (N, 4)

    # Perspective divide → NDC [-1, 1]
    w = v_clip[:, 3:4]
    valid = (w[:, 0] > 1e-6)
    ndc = v_clip[:, :3] / np.where(w > 1e-6, w, 1e-6)

    # Viewport transform → pixel coords
    px = (ndc[:, 0] + 1.0) * 0.5 * camera.width
    py = (1.0 - (ndc[:, 1] + 1.0) * 0.5) * camera.height

    return np.stack([px, py], axis=1), depths, valid


def edge_function(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> np.ndarray:
    """
    Signed area of the parallelogram formed by vectors (b-a) and (p-a).
    Positive ↔ p is to the left of directed edge a→b (counter-clockwise winding).
    """
    return (p[..., 0] - a[0]) * (b[1] - a[1]) - (p[..., 1] - a[1]) * (b[0] - a[0])


def rasterize_triangle(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray,
                       c0: np.ndarray, c1: np.ndarray, c2: np.ndarray,
                       d0: float, d1: float, d2: float,
                       color_buf: np.ndarray, depth_buf: np.ndarray) -> None:
    """
    Rasterize one triangle into color_buf / depth_buf.

    Args:
        v0/v1/v2: screen-space (x, y) coords of triangle vertices
        c0/c1/c2: per-vertex RGB colors in [0, 1]
        d0/d1/d2: camera-space depths (positive = in front of camera)
        color_buf: (H, W, 3) float image to write into
        depth_buf: (H, W)    depth buffer (initialized to +inf)
    """
    H, W = color_buf.shape[:2]

    # Bounding box (clamped to image)
    x_min = max(0, int(np.floor(min(v0[0], v1[0], v2[0]))))
    x_max = min(W - 1, int(np.ceil(max(v0[0], v1[0], v2[0]))))
    y_min = max(0, int(np.floor(min(v0[1], v1[1], v2[1]))))
    y_max = min(H - 1, int(np.ceil(max(v0[1], v1[1], v2[1]))))

    if x_min > x_max or y_min > y_max:
        return

    area = edge_function(v0, v1, v2)
    if abs(area) < 1e-8:          # degenerate triangle
        return

    # Pixel grid for the bounding box
    xs = np.arange(x_min, x_max + 1) + 0.5
    ys = np.arange(y_min, y_max + 1) + 0.5
    px, py = np.meshgrid(xs, ys)
    pts = np.stack([px, py], axis=-1)  # (bh, bw, 2)

    w0 = edge_function(v1, v2, pts) / area
    w1 = edge_function(v2, v0, pts) / area
    w2 = edge_function(v0, v1, pts) / area

    inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)

    # Perspective-correct depth interpolation
    z_inv = w0 / d0 + w1 / d1 + w2 / d2
    z = np.where(z_inv > 1e-8, 1.0 / z_inv, np.inf)

    # Z-buffer test
    block_depth = depth_buf[y_min:y_max+1, x_min:x_max+1]
    closer = inside & (z < block_depth)

    # Perspective-correct color interpolation
    block_color = color_buf[y_min:y_max+1, x_min:x_max+1]
    for ch in range(3):
        c_interp = (w0 * c0[ch] / d0 + w1 * c1[ch] / d1 + w2 * c2[ch] / d2)
        c_interp = np.where(z_inv > 1e-8, c_interp / z_inv, 0.0)
        block_color[..., ch] = np.where(closer, c_interp, block_color[..., ch])

    depth_buf[y_min:y_max+1, x_min:x_max+1] = np.where(closer, z, block_depth)


class Rasterizer:
    """Software rasterizer for a triangle mesh."""

    def __init__(self, camera: Camera):
        self.camera = camera

    def render(self, vertices: np.ndarray, triangles: np.ndarray,
               vertex_colors: np.ndarray, view_mat: np.ndarray) -> np.ndarray:
        """
        Render a mesh to an RGB image.

        Args:
            vertices:      (V, 3) float, world-space positions
            triangles:     (T, 3) int, indices into vertices
            vertex_colors: (V, 3) float, per-vertex RGB in [0, 1]
            view_mat:      (4, 4) world-to-camera matrix

        Returns:
            image: (H, W, 3) uint8 image
        """
        H, W = self.camera.height, self.camera.width
        color_buf = np.zeros((H, W, 3), dtype=np.float64)
        depth_buf = np.full((H, W), np.inf, dtype=np.float64)

        proj_mat = self.camera.projection_matrix()
        screen, depths, valid = project_vertices(vertices, view_mat, proj_mat, self.camera)

        for tri in triangles:
            i0, i1, i2 = tri
            if not (valid[i0] and valid[i1] and valid[i2]):
                continue
            # Only render front-facing triangles (depths are camera-space Z, negative = in front)
            d0, d1, d2 = -depths[i0], -depths[i1], -depths[i2]
            if d0 <= 0 or d1 <= 0 or d2 <= 0:
                continue

            rasterize_triangle(
                screen[i0], screen[i1], screen[i2],
                vertex_colors[i0], vertex_colors[i1], vertex_colors[i2],
                d0, d1, d2,
                color_buf, depth_buf,
            )

        return (np.clip(color_buf, 0, 1) * 255).astype(np.uint8)
