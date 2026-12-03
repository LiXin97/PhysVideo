"""m-hb (srm/measure_hb.py) on synthetic trajectories, CPU only. run: python -m pytest tests/test_measure_hb.py -q
Camera model of the synthetic clips: orthographic, S px per metre, 16 fps, image y down."""
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from srm import measure_hb as H  # noqa: E402

FPS, S = 16, 120.0            # px per metre -> a 0.4 m ball is 48 px
D = {"ball1": 0.4, "ball2": 0.4}


def box(cx, cy, d_px=48.0):
    return [cx - d_px / 2, cy - d_px / 2, cx + d_px / 2, cy + d_px / 2]


def collision_clip(v_in=1.5, ratio=0.8, tc=30, T=81, x0=100.0, y=300.0, gap_extra=0.0):
    """ball1 slides right at v_in (m/s), ball2 at rest; contact at frame tc (centres 0.4 m apart), then ball2 leaves at ratio*v_in,
    ball1 stops."""
    t = np.arange(T)
    x1 = np.where(t <= tc, x0 + v_in * S / FPS * t, x0 + v_in * S / FPS * tc)
    xc = x0 + v_in * S / FPS * tc + 0.4 * S + gap_extra * S                 # ball2 rest position
    x2 = np.where(t <= tc, xc, xc + ratio * v_in * S / FPS * (t - tc))
    yy = np.full(T, y)
    return {"ball1": np.stack([x1, yy], 1), "ball2": np.stack([x2, yy], 1)}


def boxes_of(tr):
    return {k: box(*tr[k][0]) for k in tr}


def test_scale_from_box():
    s, r = H.box_scale([10, 10, 58, 60], 0.4)           # 48 x 50 px
    assert abs(r - 24.5) < 1e-9 and abs(s - 0.4 / 49.0) < 1e-12


def test_collision_clean_matches_truth():
    tr = collision_clip(v_in=1.5, ratio=0.8)
    rec = H.collision(tr, boxes_of(tr), D, FPS)
    q = rec["quantities"]
    assert q["approach_speed_mps"]["status"] == "ok" and q["struck_speed_ratio"]["status"] == "ok"
    assert abs(q["approach_speed_mps"]["value"] - 1.5) / 1.5 < 0.01
    assert abs(q["struck_speed_ratio"]["value"] - 0.8) / 0.8 < 0.01
    assert abs(rec["checks"]["t_c"] - 30) <= 1


def test_collision_with_jitter_and_box_error():
    rng = np.random.default_rng(0)
    tr = collision_clip(v_in=1.2, ratio=0.6)
    noisy = {k: v + rng.normal(0, 0.4, v.shape) for k, v in tr.items()}      # 0.4 px centre noise
    bx = {k: box(*tr[k][0], d_px=48 * 1.02) for k in tr}                      # 2 % box error
    q = H.collision(noisy, bx, D, FPS)["quantities"]
    assert abs(q["approach_speed_mps"]["value"] - 1.2) / 1.2 < 0.05
    assert abs(q["struck_speed_ratio"]["value"] - 0.6) / 0.6 < 0.05


def test_collision_no_contact_is_no_event_not_unmeasurable():
    tr = collision_clip(gap_extra=0.5)              # the incoming ball stops 0.5 m short of the second ball
    rec = H.collision(tr, boxes_of(tr), D, FPS)
    assert all(v["status"] == "no_event" for v in rec["quantities"].values())
    assert not H.passes("approach_speed_mps", rec, 1.5)


def test_collision_distance_minimum_at_clip_edge_is_no_event():
    tr = collision_clip(tc=80)                      # the balls only touch in the last frame
    rec = H.collision(tr, boxes_of(tr), D, FPS)
    assert all(v["status"] == "no_event" for v in rec["quantities"].values())


def test_collision_too_few_frames_after():
    tr = collision_clip(tc=75, T=81)                # only frames 77..80 after the contact, t_c+2..t_c+12 has 4 -> still ok
    q = H.collision(tr, boxes_of(tr), D, FPS)["quantities"]
    assert q["approach_speed_mps"]["status"] in ("ok", "no_event")
    tr = collision_clip(tc=78, T=81)                # frames 80 only -> 1 usable frame after
    rec = H.collision(tr, boxes_of(tr), D, FPS)
    assert all(v["status"] in ("unmeasurable", "no_event") for v in rec["quantities"].values())


def test_collision_lost_over_20_percent_of_window():
    tr = collision_clip()
    tr["ball2"][34:38] = np.nan                      # 4 of the 11 post frames (32..42) lost = 36 % > 20 %
    rec = H.collision(tr, boxes_of(collision_clip()), D, FPS)
    assert all(v["status"] == "unmeasurable" for v in rec["quantities"].values())
    tr = collision_clip()
    tr["ball2"][34:36] = np.nan                      # 2 of 11 lost = 18 % <= 20 %: still measured
    q = H.collision(tr, boxes_of(collision_clip()), D, FPS)["quantities"]
    assert q["struck_speed_ratio"]["status"] == "ok" and abs(q["struck_speed_ratio"]["value"] - 0.8) < 0.02


def test_collision_earliest_of_two_minima_within_3_frames():
    tr = collision_clip()
    # a second, slightly deeper dip of the distance 2 frames after the contact: ball2 is pushed back toward ball1 for one frame
    d = tr["ball2"].copy()
    d[32, 0] -= 3.0
    rec = H.collision(tr | {"ball2": d}, boxes_of(tr), D, FPS)
    assert rec["checks"]["t_c"] <= 31                # the earliest local minimum, not the frame-32 dip
    assert rec["quantities"]["approach_speed_mps"]["status"] == "ok"


def projectile_clip(vx=1.0, vz=3.0, g=6.0, T=60, x0=50.0, z0=0.0, y_ground=380.0):
    t = np.arange(T) / FPS
    z = z0 + vz * t - 0.5 * g * t ** 2
    x = x0 + vx * t * S
    y = y_ground - z * S
    return np.stack([x, y], 1), vz, g


def test_projectile_truth():
    vx, vz, g = 1.0, 3.0, 6.0
    xy, _, _ = projectile_clip(vx, vz, g, T=60)
    t_land = 2 * vz / g                              # 1.0 s -> frame 16; clip continues below the launch level
    rec = H.projectile(xy, box(*xy[0]), 0.4, FPS)
    q = rec["quantities"]
    assert q["flight_time_s"]["status"] == "ok"
    assert abs(q["flight_time_s"]["value"] - t_land) / t_land < 0.03
    H_true, R_true = vz ** 2 / (2 * g), vx * t_land
    assert abs(q["peak_height_over_range"]["value"] - H_true / R_true) / (H_true / R_true) < 0.05


def test_projectile_needs_8_frames():
    xy, _, _ = projectile_clip(vz=1.5, g=12.0)       # lands after 0.25 s = 4 frames
    rec = H.projectile(xy, box(*xy[0]), 0.4, FPS)
    assert all(v["status"] == "unmeasurable" for v in rec["quantities"].values())


def test_freefall_g():
    t = np.arange(40) / FPS
    z = 4.0 - 0.5 * 5.1 * t ** 2
    xy = np.stack([np.full(40, 200.0), 400.0 - z * S], 1)
    rec = H.freefall(xy, box(*xy[0]), 0.4, FPS)
    assert abs(rec["quantities"]["g_eff"]["value"] - 5.1) / 5.1 < 0.01
    xy2 = xy.copy()
    xy2[::2] = np.nan                                 # 50 % lost
    assert H.freefall(xy2, box(*xy[0]), 0.4, FPS)["quantities"]["g_eff"]["status"] == "unmeasurable"


def test_passes_uses_task_tolerance():
    tr = collision_clip(v_in=1.5, ratio=0.8)
    rec = H.collision(tr, boxes_of(tr), D, FPS)
    assert H.passes("struck_speed_ratio", rec, 0.8) and H.passes("approach_speed_mps", rec, 1.5)
    assert not H.passes("struck_speed_ratio", rec, 0.5)
