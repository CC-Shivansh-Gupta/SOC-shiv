"""
Gaussian Splatting demo: render a random cloud of 3D Gaussians.

Run:
    python gaussian_splatting/demo.py
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from gaussian_splatting.gaussian import GaussianCloud, Gaussian3D
from gaussian_splatting.projection import Camera, project_cloud
from gaussian_splatting.renderer import GaussianRenderer


def look_at(eye, center, up=np.array([0., 1., 0.])):
    f = center - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.eye(4)
    M[0, :3] = r;  M[0, 3] = -r @ eye
    M[1, :3] = u;  M[1, 3] = -u @ eye
    M[2, :3] = -f; M[2, 3] =  f @ eye
    return M


def make_sphere_cloud(n: int = 300, radius: float = 1.5) -> GaussianCloud:
    """Place Gaussians on the surface of a sphere for a pretty demo."""
    rng = np.random.default_rng(1)
    cloud = GaussianCloud()

    pts = rng.standard_normal((n, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    pts *= radius

    for p in pts:
        # Colour by surface normal direction (HSV-like)
        nrm = p / radius
        color = np.clip((nrm + 1) / 2, 0, 1)

        # Tangential orientation: flatten along the radial direction
        q = np.array([1., 0., 0., 0.])   # identity

        s = rng.uniform(0.03, 0.12, 3)
        s[np.argmax(np.abs(nrm))] *= 0.3  # squash along radial axis

        q_rand = rng.standard_normal(4)
        q_rand /= np.linalg.norm(q_rand)

        cloud.add(Gaussian3D(
            mean=p,
            quaternion=q_rand,
            scale=s,
            opacity=float(rng.uniform(0.5, 0.95)),
            color=color,
        ))
    return cloud


def main():
    W, H = 800, 600
    cam   = Camera.from_fov(fov_y_deg=45, width=W, height=H)
    rend  = GaussianRenderer(width=W, height=H)

    cloud = make_sphere_cloud(n=400)
    print(f"Scene: {len(cloud)} Gaussians")

    eye    = np.array([0., 0., 5.])
    view   = look_at(eye, np.zeros(3))

    projected = project_cloud(cloud, view, cam)
    print(f"Visible Gaussians: {len(projected)}")

    img_f = rend.render(projected)
    img_u8 = (img_f * 255).astype(np.uint8)

    os.makedirs("outputs", exist_ok=True)
    try:
        from PIL import Image
        out = "outputs/gaussian_splat.png"
        Image.fromarray(img_u8).save(out)
        print(f"Saved {out}")
    except ImportError:
        print("Install Pillow to save: pip install Pillow")

    # Also show a matplotlib visualisation of the 2D splat centres
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].imshow(img_u8)
        axes[0].set_title(f"Rendered ({len(projected)} splats visible)")
        axes[0].axis("off")

        # Top-down view of 3D positions
        means, _, _, opacities, colors = cloud.to_arrays()
        axes[1].scatter(means[:, 0], means[:, 2],
                        c=colors, s=8, alpha=opacities)
        axes[1].set_aspect("equal")
        axes[1].set_title("Top-down view (X-Z plane)")
        axes[1].set_xlabel("X"); axes[1].set_ylabel("Z")

        plt.tight_layout()
        plt.savefig("outputs/gaussian_overview.png", dpi=120)
        print("Saved outputs/gaussian_overview.png")
        plt.close()
    except ImportError:
        print("Install matplotlib for the overview plot: pip install matplotlib")


if __name__ == "__main__":
    main()
