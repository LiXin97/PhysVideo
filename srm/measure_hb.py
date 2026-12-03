"""m-hb: physical quantities from hand-boxed first-frame tracks (EXP-024f; D-184 add. 11 (a)).

Input is ONLY what the protocol allows: per object a CoTracker3 centre track (pixels, NaN where lost) and the human box drawn on
the object's first fully visible frame. No detector, no mask, no `fits.fit`; the estimators below are fixed here (frozen by a
commit before any 024c clip is measured). Image y points down; the vertical coordinate used for flights is -y.

Scale: metres per pixel of an object = diameter_m / mean(box width, box height).
Radius of an object in pixels = mean(box width, box height) / 2.

collision(tracks, boxes, diam_m, fps, ids=("ball1","ball2")) -> struck_speed_ratio, approach_speed_mps
  * common frames = frames where both centres exist; distance d(t) = |c1 - c2|.
  * t_c = the global minimum of d over the common frames (a minimum at the first or last common frame is not a local minimum ->
    "no_event"); local minima of d inside t_g +- 3 frames: the earliest one is t_c.
  * contact: d(t_c) <= 1.15 * (r1 + r2) (radii from the boxes) else "no_event" (= measured and not passing, NOT unmeasurable).
  * incoming velocity: linear fit (x and y separately, per frame * fps) over the frames of [t_c-12, t_c-2] where the incoming ball
    has a centre; struck velocity: [t_c+2, t_c+12], struck ball. A window is clipped to the clip; it is unusable when it has < 4
    usable frames, or when more than 20 % of its (clipped) frames are lost -> "unmeasurable".
  * approach_speed_mps = |v_in| * m_per_px(in); struck_speed_ratio = |v_struck| * m_per_px(struck) / (|v_in| * m_per_px(in)).
projectile(track, box, diam_m, fps) -> peak_height_over_range, flight_time_s
  * flight window = from the first tracked frame to the last frame (before the first frame that falls below the launch level by
    more than one radius) with y_px <= y_first + r; needs >= 8 usable frames and <= 20 % lost.
  * vertical: quadratic in t fitted to z = -y over the window (z(t) = z0 + vz t - a/2 t^2); horizontal: linear.
  * t_land = later root of z(t) = z(t_first); flight_time = t_land - t_first; H = z_peak - z(t_first) (metres);
    R = |vx| * flight_time (metres); peak_height_over_range = H / R.
freefall(track, box, diam_m, fps) -> g_eff: quadratic fit to z = -y over all usable frames; g_eff = 2 * |a| (m/s^2) where
    a = the quadratic coefficient in metres; needs >= 8 usable frames and <= 20 % lost.

Return value of every function: {"quantities": {name: {"value": float|None, "status": "ok"|"no_event"|"unmeasurable", "reason": str}},
"checks": {...}}. `passes(q, rec, ref)` applies srm.tolerance.within to an "ok" value; "no_event" / "unmeasurable" do not pass.
"""
import math

import numpy as np

REL_TOUCH = 1.15          # contact if min centre distance <= 1.15 * sum of radii
TC_SLACK = 3              # earliest local minimum within +-3 frames of the global minimum
PRE = (12, 2)             # incoming window [t_c-12, t_c-2]
POST = (2, 12)            # struck window [t_c+2, t_c+12]
MIN_FRAMES = 4            # per velocity window
MAX_LOST = 0.20           # share of lost frames allowed in a used window


def box_scale(box, diam_m):
    """(m_per_px, radius_px) from a box [x0, y0, x1, y1]."""
    w, h = abs(box[2] - box[0]), abs(box[3] - box[1])
    d = 0.5 * (w + h)
    if d <= 0 or not diam_m:
        raise ValueError("empty box or no diameter")
    return diam_m / d, d / 2.0


def _q(value=None, status="ok", reason=""):
    return {"value": value, "status": status, "reason": reason}


def _window(xy, lo, hi):
    """frame indices of [lo, hi] clipped to the clip, usable ones (finite centre), lost share of the clipped window."""
    T = len(xy)
    idx = [t for t in range(lo, hi + 1) if 0 <= t < T]
    ok = [t for t in idx if np.all(np.isfinite(xy[t]))]
    lost = 1.0 - len(ok) / len(idx) if idx else 1.0
    return ok, lost


def _velocity(xy, ok, fps):
    """linear fit of x and y against the frame index, px per second."""
    t = np.asarray(ok, float)
    vx = np.polyfit(t, xy[ok, 0], 1)[0] * fps
    vy = np.polyfit(t, xy[ok, 1], 1)[0] * fps
    return np.array([vx, vy])


def _both_unmeasurable(reason, checks=None):
    return {"quantities": {"struck_speed_ratio": _q(None, "unmeasurable", reason),
                           "approach_speed_mps": _q(None, "unmeasurable", reason)}, "checks": checks or {}}


def _both_no_event(reason, checks):
    return {"quantities": {"struck_speed_ratio": _q(None, "no_event", reason),
                           "approach_speed_mps": _q(None, "no_event", reason)}, "checks": checks}


def collision(tracks, boxes, diam_m, fps, ids=("ball1", "ball2")):
    a, b = ids
    xa, xb = np.asarray(tracks[a], float), np.asarray(tracks[b], float)
    sa, ra = box_scale(boxes[a], diam_m[a])
    sb, rb = box_scale(boxes[b], diam_m[b])
    T = min(len(xa), len(xb))
    both = [t for t in range(T) if np.all(np.isfinite(xa[t])) and np.all(np.isfinite(xb[t]))]
    checks = {"m_per_px": [sa, sb], "r_px": [ra, rb], "n_common_frames": len(both)}
    if len(both) < 3:
        return _both_unmeasurable("fewer than 3 frames where both objects have a centre", checks)
    d = np.array([np.hypot(*(xa[t] - xb[t])) for t in both])
    g = int(np.argmin(d))
    if g == 0 or g == len(d) - 1:
        return _both_no_event("no local minimum of the centre distance (minimum at the edge of the common frames)", checks)
    cand = [i for i in range(max(1, g - TC_SLACK), min(len(d) - 1, g + TC_SLACK + 1)) if d[i] <= d[i - 1] and d[i] <= d[i + 1]]
    i_c = min(cand) if cand else g
    t_c = both[i_c]
    checks.update(t_c=t_c, d_min_px=float(d[i_c]), contact_limit_px=REL_TOUCH * (ra + rb))
    if d[i_c] > REL_TOUCH * (ra + rb):
        return _both_no_event(f"min centre distance {d[i_c]:.1f} px > {REL_TOUCH} * (r1 + r2) = {REL_TOUCH * (ra + rb):.1f} px", checks)
    pre, lost_pre = _window(xa, t_c - PRE[0], t_c - PRE[1])
    post, lost_post = _window(xb, t_c + POST[0], t_c + POST[1])
    checks.update(n_pre=len(pre), n_post=len(post), lost_pre=lost_pre, lost_post=lost_post)
    if len(pre) < MIN_FRAMES or len(post) < MIN_FRAMES:
        return _both_unmeasurable(f"usable frames before / after the collision: {len(pre)} / {len(post)} (< {MIN_FRAMES})", checks)
    if lost_pre > MAX_LOST or lost_post > MAX_LOST:
        return _both_unmeasurable(f"tracking lost > {int(MAX_LOST * 100)} % of the window (before {lost_pre:.2f}, after {lost_post:.2f})", checks)
    v_in = np.hypot(*_velocity(xa, pre, fps)) * sa
    v_st = np.hypot(*_velocity(xb, post, fps)) * sb
    if v_in <= 0:
        return _both_unmeasurable("incoming speed is zero", checks)
    return {"quantities": {"approach_speed_mps": _q(float(v_in)), "struck_speed_ratio": _q(float(v_st / v_in))}, "checks": checks}


def _flight_check(track, box, diam_m):
    xy = np.asarray(track, float)
    s, r = box_scale(box, diam_m)
    ok = [t for t in range(len(xy)) if np.all(np.isfinite(xy[t]))]
    return xy, s, r, ok


def projectile(track, box, diam_m, fps):
    names = ("peak_height_over_range", "flight_time_s")
    xy, s, r, ok = _flight_check(track, box, diam_m)
    bad = lambda st, why, ch=None: {"quantities": {n: _q(None, st, why) for n in names}, "checks": ch or {}}
    if not ok:
        return bad("unmeasurable", "no tracked frame")
    t0 = ok[0]
    y0 = xy[t0, 1]
    win = []
    for t in range(t0, len(xy)):
        if np.all(np.isfinite(xy[t])) and xy[t, 1] > y0 + r:        # fell below the launch level by more than one radius
            break
        win.append(t)
    use = [t for t in win if np.all(np.isfinite(xy[t]))]
    lost = 1.0 - len(use) / len(win) if win else 1.0
    checks = {"m_per_px": s, "r_px": r, "t_first": t0, "n_window": len(win), "n_used": len(use), "lost": lost}
    if len(use) < 8:
        return bad("unmeasurable", f"{len(use)} usable frames in the flight window (< 8)", checks)
    if lost > MAX_LOST:
        return bad("unmeasurable", f"tracking lost {lost:.2f} of the flight window (> {MAX_LOST})", checks)
    t = (np.asarray(use, float) - t0) / fps
    z = -xy[use, 1] * s
    c2, c1, c0 = np.polyfit(t, z, 2)                           # z = c0 + c1 t + c2 t^2
    if c2 >= 0:
        return bad("unmeasurable", "vertical fit has no downward curvature", checks)
    vx = np.polyfit(t, xy[use, 0] * s, 1)[0]
    # z(t) - z(0) = c1 t + c2 t^2 = 0  ->  t = 0 and t = -c1/c2
    t_land = -c1 / c2
    if t_land <= 0:
        return bad("unmeasurable", "the fitted parabola does not come back to the launch level", checks)
    z_peak = c0 - c1 * c1 / (4 * c2)
    H, R = z_peak - c0, abs(vx) * t_land
    checks.update(g_fit=-2 * c2, t_land=float(t_land))
    if R <= 0:
        return bad("unmeasurable", "no horizontal travel", checks)
    return {"quantities": {"peak_height_over_range": _q(float(H / R)), "flight_time_s": _q(float(t_land))}, "checks": checks}


def freefall(track, box, diam_m, fps):
    xy, s, r, ok = _flight_check(track, box, diam_m)
    bad = lambda why, ch=None: {"quantities": {"g_eff": _q(None, "unmeasurable", why)}, "checks": ch or {}}
    if not ok:
        return bad("no tracked frame")
    win = list(range(ok[0], ok[-1] + 1))
    lost = 1.0 - len(ok) / len(win)
    checks = {"m_per_px": s, "r_px": r, "n_window": len(win), "n_used": len(ok), "lost": lost}
    if len(ok) < 8:
        return bad(f"{len(ok)} usable frames (< 8)", checks)
    if lost > MAX_LOST:
        return bad(f"tracking lost {lost:.2f} of the window (> {MAX_LOST})", checks)
    t = (np.asarray(ok, float) - ok[0]) / fps
    z = -xy[ok, 1] * s
    c2 = np.polyfit(t, z, 2)[0]
    return {"quantities": {"g_eff": _q(float(2 * abs(c2)))}, "checks": checks}


def passes(q, rec, ref):
    """pass / fail of one quantity record against the hidden reference (srm.tolerance); only an "ok" value can pass."""
    from . import tolerance
    r = rec["quantities"][q]
    return r["status"] == "ok" and r["value"] is not None and tolerance.within(q, r["value"], ref)
