"""m-alt geometry (EXP-024): back-projection inverts camera.project on the role's plane; segments / planes from a
simulated path; world tracks through srm.fits give the simulated quantity back. CPU only (no OWLv2 / SAM)."""
import numpy as np

from srm import fits
from srm.camera import project, sphere_px_diameter
from srm.consts import FPS, HEIGHT, WIDTH
from srm.measure_alt import intersect, plane_of, rays, segments

CAM = {"pos": [0.3, -6.0, 1.2], "look_at": [0.3, 0.0, 1.2], "fov_deg": 40.0}


def test_roundtrip_vertical_plane():
    rng = np.random.default_rng(0)
    X = np.stack([rng.uniform(-1, 1, 50), np.zeros(50), rng.uniform(0.1, 2, 50)], 1)
    px, _ = project(X, CAM)
    p0, n, how = plane_of(np.array([[-1.0, 0.0, 1.0], [1.0, 0.0, 1.5]]), "air", 0.1, CAM)
    assert how == "sim_fit" and abs(abs(n[1]) - 1) < 1e-12
    Y, ang = intersect(np.asarray(CAM["pos"], float), rays(CAM, px, WIDTH, HEIGHT), p0, n)
    assert np.max(np.abs(Y - X)) < 1e-9
    assert np.all(ang > 60)


def test_flat_segment_uses_camera_normal():
    p0, n, how = plane_of(np.array([[0.2, 0.0, 2.0], [0.2, 0.0, 1.0]]), "air", 0.1, CAM)
    assert how == "camera_normal" and abs(n[1] - 1) < 1e-12


def test_segments_ground_and_air():
    T = 81
    t = np.arange(T) / FPS
    z = np.where(t < 2, 1.0 + 0 * t, 0.1)
    vz = np.zeros(T)
    pos = np.stack([t, 0 * t, z], 1)
    segs = segments(pos, np.stack([0 * t, 0 * t, vz], 1), 0.1)
    assert segs == [(0, 31, "air"), (32, 80, "ground")]


def test_projectile_through_fit():
    g, T = 9.81, 81
    t = np.arange(T) / FPS
    x = 0.8 * t - 1.0
    z = np.maximum(0.1 + 4.0 * t - 0.5 * g * t ** 2, 0.1)
    X = np.stack([x, np.zeros(T), z], 1)
    px, _ = project(X, CAM)
    p0, n, _ = plane_of(X[:10], "air", 0.1, CAM)
    Y, _ = intersect(np.asarray(CAM["pos"], float), rays(CAM, px, WIDTH, HEIGHT), p0, n)
    ref = fits.fit("projectile", t, {"ball1": np.stack([x, z], 1)}, diam={"ball1": 0.2})
    got = fits.fit("projectile", t, {"ball1": np.stack([Y[:, 0], Y[:, 2]], 1)}, diam={"ball1": 0.2})
    for k, v in ref["quantities"].items():
        assert abs(got["quantities"][k] - v) <= 1e-9 * max(1.0, abs(v))


def test_size_ratio_is_one_for_exact_point():
    c = np.array([0.5, 0.0, 1.0])
    d = sphere_px_diameter(c, 0.1, CAM)
    assert 30 < d < 40
