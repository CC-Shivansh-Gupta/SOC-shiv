"""
Rasterization demo: render a colored cube.

Run:
    python rasterization/demo.py
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rasterization.rasterizer import Camera, Rasterizer


def look_at(eye: np.ndarray, center: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = center - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.eye(4)
    M[0, :3] = r
    M[1, :3] = u
    M[2, :3] = -f
    M[:3, 3] = [-np.dot(r, eye), -np.dot(u, eye), np.dot(f, eye)]
    return M


def cube_mesh():
    """Unit cube centred at the origin."""
    v = np.array([
        [-1,-1,-1], [ 1,-1,-1], [ 1, 1,-1], [-1, 1,-1],
        [-1,-1, 1], [ 1,-1, 1], [ 1, 1, 1], [-1, 1, 1],
    ], dtype=np.float64)

    # Face colours: R G B C M Y
    face_colors = [
        [1,0,0], [1,0,0],
        [0,1,0], [0,1,0],
        [0,0,1], [0,0,1],
        [0,1,1], [0,1,1],
        [1,0,1], [1,0,1],
        [1,1,0], [1,1,0],
    ]

    tris = [
        [0,1,2],[0,2,3],  # back
        [4,6,5],[4,7,6],  # front
        [0,4,5],[0,5,1],  # bottom
        [2,6,7],[2,7,3],  # top
        [0,3,7],[0,7,4],  # left
        [1,5,6],[1,6,2],  # right
    ]

    # Expand to per-triangle vertices so we can set per-face colour easily
    all_v, all_t, all_c = [], [], []
    for idx, (tri, col) in enumerate(zip(tris, face_colors)):
        base = len(all_v)
        for vi in tri:
            all_v.append(v[vi])
            all_c.append(col)
        all_t.append([base, base+1, base+2])

    return (np.array(all_v, dtype=np.float64),
            np.array(all_t, dtype=np.int32),
            np.array(all_c, dtype=np.float64))


def main():
    cam = Camera(fov_y=45, near=0.1, far=100, width=800, height=600)
    rast = Rasterizer(cam)

    vertices, triangles, colors = cube_mesh()

    eye = np.array([3.0, 2.5, 4.0])
    view = look_at(eye, np.zeros(3), np.array([0, 1, 0]))

    img = rast.render(vertices, triangles, colors, view)

    try:
        from PIL import Image
        out = "outputs/cube_rasterized.png"
        os.makedirs("outputs", exist_ok=True)
        Image.fromarray(img).save(out)
        print(f"Saved {out}")
    except ImportError:
        print("Install Pillow to save the output image: pip install Pillow")

    print(f"Rendered {len(triangles)} triangles — image shape {img.shape}")


if __name__ == "__main__":
    main()
