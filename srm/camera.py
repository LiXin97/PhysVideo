"""Pinhole camera shared by T-sim visibility, Blender rendering and the measurer's sim projection.
Convention: `fov_deg` is the HORIZONTAL field of view (Blender sensor_fit='HORIZONTAL'); no roll; square pixels;
principal point at the image centre; image v axis points down (pixel rows)."""
import math

import numpy as np

from .consts import HEIGHT, WIDTH


def basis(pos, look_at):
    pos, look_at = np.asarray(pos, float), np.asarray(look_at, float)
    fwd = look_at - pos
    fwd /= np.linalg.norm(fwd)
    up_w = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up_w)
    if np.linalg.norm(right) < 1e-9:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return fwd, right, up


def focal_px(fov_deg, width=WIDTH):
    return 0.5 * width / np.tan(np.radians(fov_deg) / 2)


def project(points, cam, width=WIDTH, height=HEIGHT):
    """points (..., 3) world -> (..., 2) pixel (u right, v down) and depth along the optical axis."""
    pos = np.asarray(cam["pos"], float)
    fwd, right, up = basis(pos, cam["look_at"])
    f = focal_px(cam["fov_deg"], width)
    d = np.asarray(points, float) - pos
    z = d @ fwd
    x = d @ right
    y = d @ up
    u = width / 2 + f * x / z
    v = height / 2 - f * y / z
    return np.stack([u, v], -1), z


def sphere_px_diameter(center, radius, cam, width=WIDTH):
    _, z = project(center, cam, width)
    return 2 * radius * focal_px(cam["fov_deg"], width) / z


def frame_side_view(points, fov_deg=40.0, margin=0.15, width=WIDTH, height=HEIGHT, min_dist=2.0, cam_y_sign=-1):
    """Side-on camera on the -y side, optical axis horizontal (+y), framing all `points` (N,3) in the x-z plane
    with `margin` (fraction of the frame) on each side. Returns {"pos", "look_at", "fov_deg"}."""
    p = np.asarray(points, float)
    xmin, xmax = p[:, 0].min(), p[:, 0].max()
    zmin, zmax = p[:, 2].min(), p[:, 2].max()
    cx, cz = (xmin + xmax) / 2, (zmin + zmax) / 2
    f = focal_px(fov_deg, width)
    usable_w, usable_h = width * (1 - 2 * margin), height * (1 - 2 * margin)
    dist = max(min_dist, (xmax - xmin) * f / usable_w, (zmax - zmin) * f / usable_h)
    y0 = float(np.mean(p[:, 1]))
    return {"pos": [float(cx), y0 + cam_y_sign * float(dist), float(cz)], "look_at": [float(cx), y0, float(cz)],
            "fov_deg": float(fov_deg)}


def init_euler(init):
    """object orientation as fixed-axis x->y->z Euler angles in radians (PyBullet getQuaternionFromEuler and Blender
    rotation_mode XYZ use the same convention): SceneSpec v0.2.8 init.orient_deg (degrees) if given, else the legacy
    init.euler (radians), else 0."""
    init = init or {}
    if init.get("orient_deg") is not None:
        return [math.radians(float(a)) for a in init["orient_deg"]]
    return [float(a) for a in init.get("euler", [0, 0, 0])]


def euler_matrix(e):
    """rotation matrix for fixed-axis x->y->z Euler angles (radians): R = Rz @ Ry @ Rx."""
    a, b, c = e
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def box_corners(center, size, euler=(0, 0, 0)):
    """8 world corners of a box {x, y, z} centred at `center`, rotated by `euler` (radians, fixed-axis x->y->z)."""
    h = np.array([size["x"], size["y"], size["z"]], float) / 2
    loc = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)], float) * h
    return loc @ euler_matrix(euler).T + np.asarray(center, float)
