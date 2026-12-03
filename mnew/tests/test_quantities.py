import numpy as np
from mnew import quantities as Q

WL = {"phenomenon": "collision", "objects": [{"id": "ball1", "query": "a", "diameter_m": 0.30}, {"id": "ball2", "query": "b", "diameter_m": 0.20}],
      "render": {"fps": 16, "frames": 81, "resolution": [832, 480]}}


def make(v1_px=8.0, ratio=0.8, tc=30.3, r1=30.0, r2=20.0, n=81, noise=0.0, seed=0, edge_at=None, y0=300.0):
    rng = np.random.default_rng(seed)
    x1_0, x2 = 100.0, 100.0 + v1_px * tc + r1 + r2          # ball2 rests where ball1 touches it at tc
    t = np.arange(n).astype(float)
    x1 = np.where(t <= tc, x1_0 + v1_px * t, x1_0 + v1_px * tc + 0.2 * v1_px * (t - tc))
    v2 = ratio * v1_px * r2 / r2
    x2s = np.where(t <= tc, x2, x2 + v2 * (t - tc))
    y2 = np.full(n, y0)
    if edge_at is not None:
        y2 = np.where(t > edge_at, y0 + 3.0 * (t - edge_at) ** 2, y0)
    mk = lambda x, y, r: [{"t": int(i), "cx": float(x[i] + rng.normal(0, noise)), "cy": float(y[i] + rng.normal(0, noise)), "r": r, "conf": 1.0}
                          for i in range(n)]
    return {"ball1": mk(x1, np.full(n, y0), r1), "ball2": mk(x2s, y2, r2)}


def test_p5_clean():
    tr = make()
    out = Q.measure(tr, "collision", WL, 16)
    q = out["quantities"]
    # m1 = 0.30/60, m2 = 0.20/40 (both 0.005 m/px): ratio 0.8 -> 0.8; approach = 8 px/f * 16 * 0.005 = 0.64 m/s
    assert q["struck_speed_ratio"]["status"] == "ok"
    assert abs(q["struck_speed_ratio"]["value"] - 0.8) < 1e-6
    assert abs(q["approach_speed_mps"]["value"] - 0.64) < 1e-6
    assert abs(out["events"]["contact_frame"] - 30.3) < 0.2


def test_time_scale_self_check():
    tr = make()
    a = Q.measure(tr, "collision", WL, 16)["quantities"]
    b = Q.measure(tr, "collision", WL, 32)["quantities"]
    assert abs(b["approach_speed_mps"]["value"] / a["approach_speed_mps"]["value"] - 2.0) < 1e-9
    assert abs(b["struck_speed_ratio"]["value"] - a["struck_speed_ratio"]["value"]) < 1e-9


def test_c3_stops_at_edge():
    tr = make(edge_at=50)
    wl = {**WL, "phenomenon": "collision_projectile"}
    out = Q.measure(tr, "collision_projectile", wl, 16)
    assert out["quantities"]["struck_speed_ratio"]["status"] == "ok"
    assert abs(out["quantities"]["struck_speed_ratio"]["value"] - 0.8) < 1e-6
    assert out["events"].get("edge_frame") is not None


def test_no_contact_unmeasurable():
    tr = make(tc=500.0)         # contact never happens within the clip
    out = Q.measure(tr, "collision", WL, 16)
    assert all(v["status"] == "unmeasurable" for v in out["quantities"].values())


def test_short_post_window():
    tr = make(tc=76.0)
    out = Q.measure(tr, "collision", WL, 16)
    assert out["quantities"]["struck_speed_ratio"]["status"] == "unmeasurable"
