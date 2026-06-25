"""
Alpha-compositing renderer for projected 2D Gaussians.

Implements the front-to-back (after depth sorting) alpha compositing:
    C = Σ_i  c_i * α_i * T_i
    T_i = Π_{j<i} (1 - α_j * G_j(p))

where G_j(p) is the Gaussian response at pixel p.

This is the CPU reference implementation — the real-time version from
Kerbl et al. 2023 uses a CUDA tile rasterizer.
"""

import numpy as np
from .projection import Projected2DGaussian, gaussian_2d_pdf


class GaussianRenderer:
    def __init__(self, width: int = 800, height: int = 600):
        self.width  = width
        self.height = height

    def render(self, projected: list[Projected2DGaussian],
               background: np.ndarray | None = None) -> np.ndarray:
        """
        Render depth-sorted 2D Gaussians via alpha compositing.

        Args:
            projected:  back-to-front sorted list of Projected2DGaussians
            background: (H, W, 3) background image or None (black)

        Returns:
            image: (H, W, 3) float32 in [0, 1]
        """
        H, W = self.height, self.width
        if background is None:
            color_buf = np.zeros((H, W, 3), dtype=np.float32)
        else:
            color_buf = background.astype(np.float32).copy()

        # Transmittance buffer (how much light still passes through)
        T_buf = np.ones((H, W), dtype=np.float32)

        # Pixel coordinate grids
        ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        coords  = np.stack([xs, ys], axis=-1).astype(np.float32)  # (H, W, 2)

        # Render back-to-front (projected is already back-to-front sorted)
        for pg in projected:
            dx = coords - pg.center.astype(np.float32)   # (H, W, 2)

            # Gaussian response
            G = gaussian_2d_pdf(pg.cov2d, dx).astype(np.float32)  # (H, W)

            # Screen-space alpha  α * G(p)
            alpha = float(pg.opacity) * G                         # (H, W)

            # Skip Gaussians with negligible contribution
            if alpha.max() < 1e-5:
                continue

            # Contribution to colour
            contrib = (alpha * T_buf)[..., None] * pg.color.astype(np.float32)
            color_buf += contrib

            # Update transmittance
            T_buf *= (1.0 - alpha)

            # Early exit if transmittance is essentially zero everywhere
            if T_buf.max() < 1e-4:
                break

        return np.clip(color_buf, 0.0, 1.0)

    def render_tiled(self, projected: list[Projected2DGaussian],
                     tile_size: int = 16) -> np.ndarray:
        """
        Tile-based rendering that mirrors the CUDA kernel structure.

        Divides the image into tiles and only processes Gaussians that
        overlap each tile — important for understanding the paper's
        performance model (§5).
        """
        H, W = self.height, self.width
        color_buf = np.zeros((H, W, 3), dtype=np.float32)
        T_buf     = np.ones((H, W),     dtype=np.float32)

        n_tiles_y = (H + tile_size - 1) // tile_size
        n_tiles_x = (W + tile_size - 1) // tile_size

        for ty in range(n_tiles_y):
            for tx in range(n_tiles_x):
                y0, y1 = ty * tile_size, min((ty+1)*tile_size, H)
                x0, x1 = tx * tile_size, min((tx+1)*tile_size, W)

                # Tile centre for fast culling
                tc_x = (x0 + x1) / 2
                tc_y = (y0 + y1) / 2

                for pg in projected:
                    # Quick bounding-box test: is the Gaussian's 3σ radius
                    # too far from the tile?
                    r = 3.0 * np.sqrt(max(pg.cov2d[0,0], pg.cov2d[1,1]))
                    if (pg.center[0] + r < x0 or pg.center[0] - r > x1 or
                            pg.center[1] + r < y0 or pg.center[1] - r > y1):
                        continue

                    ys, xs = np.meshgrid(np.arange(y0, y1), np.arange(x0, x1),
                                         indexing="ij")
                    coords = np.stack([xs, ys], axis=-1).astype(np.float32)
                    dx = coords - pg.center.astype(np.float32)

                    G = gaussian_2d_pdf(pg.cov2d, dx).astype(np.float32)
                    alpha = float(pg.opacity) * G

                    if alpha.max() < 1e-5:
                        continue

                    T_tile = T_buf[y0:y1, x0:x1]
                    contrib = (alpha * T_tile)[..., None] * pg.color.astype(np.float32)
                    color_buf[y0:y1, x0:x1] += contrib
                    T_buf[y0:y1, x0:x1] *= (1.0 - alpha)

        return np.clip(color_buf, 0.0, 1.0)
