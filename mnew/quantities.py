"""m-new measured quantities (EXP-074 line 2): contact time, local velocities, per-clip quantities, from tracks only.

measure(tracks, phenomenon, whitelist, fps, params=None) -> {"quantities": {name: {value, status, reason}}, "events": {...},
"diag": {...}, "version": VERSION}
  tracks: {obj_id: [{t, cx, cy, r, conf[, filled]}]} as produced by mnew.tracking.track (pixel convention in defs.py).
  whitelist: mnew.whitelist.extract(...) output. fps is passed in (time-scale self-check = same tracks with 2 x fps).
status: "ok" | "unmeasurable"; reason is "" when ok. No srm import, no task text, no program, no hidden reference.
"""
import numpy as np

from .defs import PARAMS, PRIMARY, VERSION


def _q(value=None, status="ok", reason=""):
    return {"value": None if value is None else float(value), "status": status, "reason": reason}


def _series(track, p):
    rows = [d for d in track if d.get("conf", 1.0) >= p["min_conf"]]
    rows.sort(key=lambda d: d["t"])
    t = np.array([d["t"] for d in rows], float)
    return t, np.array([d["cx"] for d in rows], float), np.array([d["cy"] for d in rows], float), np.array([d["r"] for d in rows], float)


def linfit(t, y):
    """least-squares line y = a + b t -> (b, r2)."""
    A = np.vstack([np.ones_like(t), t]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 if ss_tot < 1e-12 else 1.0 - float((res ** 2).sum()) / ss_tot
    return float(coef[1]), r2


def onset_frame(s2, p):
    """first frame at which the struck ball has left its rest position (centre displaced by max(onset_min_px, onset_r * r) for
    onset_k consecutive frames). Rest position = median of its first rest_n tracked points. -> (t_onset, (x, y) rest) or (None, rest)."""
    t, x, y, r = s2
    n0 = min(p["rest_n"], len(t))
    rest = (float(np.median(x[:n0])), float(np.median(y[:n0])))
    thr = max(p["onset_min_px"], p["onset_r"] * float(np.median(r)))
    away = np.hypot(x - rest[0], y - rest[1]) > thr
    k = p["onset_k"]
    for i in range(n0, len(t) - k + 1):
        if away[i:i + k].all():
            return float(t[i]), rest
    return None, rest


def contact_time(s1, rest2, r1, r2, t_on, p):
    """contact time (fractional frame). The struck ball is at rest until contact, and the gap between sampled frames never reaches
    zero once it speeds away, so the incoming ball's pre-onset line is intersected with the circle of radius r1 + r2 around the
    struck ball's rest centre (earliest crossing). Falls back to t_on - 0.5 when the line misses the circle."""
    t, x, y = s1[0], s1[1], s1[2]
    w = t <= t_on - 1
    if int(w.sum()) < p["min_fit_frames"]:
        return None, None
    ax, bx = linfit_ab(t[w], x[w])
    ay, by = linfit_ab(t[w], y[w])
    # |(ax + bx t - X)^2 + (ay + by t - Y)^2| = R^2 -> quadratic in t
    dx, dy = ax - rest2[0], ay - rest2[1]
    A = bx * bx + by * by
    B = 2 * (dx * bx + dy * by)
    C = dx * dx + dy * dy - (r1 + r2) ** 2
    disc = B * B - 4 * A * C
    if A < 1e-12 or disc < 0:
        return t_on - 0.5, "fallback_line_misses"
    root = (-B - np.sqrt(disc)) / (2 * A)
    return float(root), ""


def linfit_ab(t, y):
    A = np.vstack([np.ones_like(t), t]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(coef[0]), float(coef[1])


def _window(t, lo, hi):
    return (t >= lo) & (t <= hi)


def _roles(whitelist):
    ids = [o["id"] for o in whitelist["objects"]]
    diam = {o["id"]: float(o["diameter_m"]) for o in whitelist["objects"]}
    return ids[0], ids[1], diam


def measure(tracks, phenomenon, whitelist, fps, params=None):
    p = {**PARAMS, **(params or {})}
    names = PRIMARY[phenomenon]
    out = {"quantities": {n: _q(None, "unmeasurable", "") for n in names}, "events": {}, "diag": {}, "version": VERSION}

    def fail(reason):
        out["quantities"] = {n: _q(None, "unmeasurable", reason) for n in names}
        return out

    b1, b2, diam = _roles(whitelist)
    if b1 not in tracks or b2 not in tracks or not tracks[b1] or not tracks[b2]:
        return fail("missing_track")
    s1, s2 = _series(tracks[b1], p), _series(tracks[b2], p)
    if len(s1[0]) < 8 or len(s2[0]) < 8:
        return fail("track_too_short")
    r1, r2 = float(np.median(s1[3])), float(np.median(s2[3]))
    if p.get("shared_scale", False):
        # both balls lie in one plane facing the camera -> one metres-per-pixel, pooled over the two whitelist diameters
        m1 = m2 = (diam[b1] + diam[b2]) / (2 * (r1 + r2))
    else:
        m1, m2 = diam[b1] / (2 * r1), diam[b2] / (2 * r2)      # metres per pixel
    t_on, rest2 = onset_frame(s2, p)
    if t_on is None:
        return fail("no_contact")
    tc, note = contact_time(s1, rest2, r1, r2, t_on, p)
    if tc is None:
        return fail("pre_window_short")
    out["events"].update({"contact_frame": tc, "onset_frame": t_on, "contact_note": note})
    mg = p["contact_margin"]
    # ball1 before contact
    w1 = _window(s1[0], -1e9, tc - mg)
    if int(w1.sum()) < p["min_fit_frames"]:
        return fail("pre_window_short")
    vx1, r2x = linfit(s1[0][w1], s1[1][w1])
    vy1, r2y = linfit(s1[0][w1], s1[2][w1])
    v1 = float(np.hypot(vx1, vy1))
    if v1 <= 1e-6:
        return fail("no_motion_before_contact")
    out["diag"].update({"pre_n": int(w1.sum()), "pre_r2": [r2x, r2y]})
    # ball2 after contact
    hi = 1e9
    border = p["frame_margin_r"] * r2
    wh = whitelist["render"]["resolution"][0]
    w2 = _window(s2[0], tc + mg, hi)
    t2, x2, y2 = s2[0][w2], s2[1][w2], s2[2][w2]
    inside = (x2 > border) & (x2 < wh - border)
    if not inside.all():                                      # stop at first frame where ball2 reaches the image border
        k = int(np.argmin(inside))
        t2, x2, y2 = t2[:k], x2[:k], y2[:k]
    if phenomenon == "collision_projectile":
        # leaves the table edge: centre drops edge_drop_r radii below its rolling line for edge_drop_k consecutive frames
        base = np.median(y2[:min(4, len(y2))]) if len(y2) else 0.0
        te = None
        for k in range(len(y2) - p["edge_drop_k"] + 1):
            seg = y2[k:k + p["edge_drop_k"]]
            if k >= 1 and (seg - base > p["edge_drop_r"] * r2).all():
                te = k
                break
        if te is not None:
            t2, x2, y2 = t2[:max(te - 1, 0)], x2[:max(te - 1, 0)], y2[:max(te - 1, 0)]
            out["events"]["edge_frame"] = float(s2[0][w2][te]) if te < len(s2[0][w2]) else None
    if len(t2) < p["min_fit_frames"]:
        return fail("post_window_short")
    vx2, q2x = linfit(t2, x2)
    vy2, q2y = linfit(t2, y2)
    v2 = abs(vx2) if phenomenon == "collision_projectile" else float(np.hypot(vx2, vy2))
    out["diag"].update({"post_n": int(len(t2)), "post_r2": [q2x, q2y]})
    out["events"]["window_end"] = float(t2[-1])     # last frame the quantities used: the gate looks only up to here (+1)
    if p["min_r2"] > 0 and (min(r2x, r2y, q2x) < p["min_r2"]):
        return fail("poor_fit")
    approach = v1 * fps * m1
    ratio = (v2 * m2) / (v1 * m1)
    out["quantities"] = {"struck_speed_ratio": _q(ratio), "approach_speed_mps": _q(approach)}
    return out
