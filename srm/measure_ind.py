"""m-ind: independent measurer for EXP-006 a / EXP-006b (D-052, D-056). Re-judges delivered clips with a ruler the
agents never saw. Shares with m0.1.4 only what is part of the task definition (EXP-006 §a): object detection
(GroundingDINO, same model, same query = noun of the task object, same thresholds, via measure.Measurer.detect) and the
pixel-to-metre conversion from the task's given ball diameter. Everything the agents' stopping rule depended on is
replaced:

TRACKING (replaces SAM2.1 masks): CoTracker3 (scaled_offline) point tracking.
  - Candidates: up to n_cand detections per noun in the first frame (0..11) that shows enough of them (as m0.1.4).
  - Points: a grid_n x grid_n grid inside the inscribed circle of each box, radius grid_r_frac * min(w, h) / 2, queried
    at the detection frame, tracked forward and backward.
  - Object centre per frame: per-axis median of the visible points (visibility > 0.5); NaN when fewer than
    vis_min_frac of the points are visible, or the centre is within one radius of the image border.
  - Object choice: moving candidates first, then score; motion = max displacement of the centre from its detection
    frame position >= max(3 px, 0.5 x box diameter) (same rule as m0.1.4, on point tracks instead of mask centroids).
  - Role assignment (two balls, same noun): the ball that moves first in frames 0..11 is the incoming one (as m0.1.4).
RULER: ball diameter in px = median over every ruler_step-th frame of the GroundingDINO box size (mean of width and
  height, box matched to the tracked centre, boxes touching the border dropped) times ruler_gain, minus ruler_off_px.
  Set on the tuning set (m012 G1 300 + C1 40): regressing the ball size implied by the references on the box size
  (P1 g, P5 approach speed; 180 balls) gives gain 0.997, offset 1.52 px, median box excess 1.69 px -> gain 1.0,
  offset 1.7 px (DINO boxes are ~1.7 px loose). scale = mean over balls of diameter_m / diameter_px.
  v1.2 (EXP-047b, D-216 add. 1): per-phenomenon offset key ruler_off_px_<phenomenon> (absent = ruler_off_px, so every v1.1 phenomenon is
  bit-identical); collision_projectile (C3) 0.2 px = median box excess of the 20 v1.1 validation C3 balls (0.16 px, mean 0.22) -- C3 boxes are
  tight, the 1.7 px P1-P5 offset made the ball 1.5 px too small (scale +4.4 %, approach speed +5 %, 7 of 20 clips failed at 5 %).
  v1.3 (EXP-047b, D-216 add. 4): cfg key coll_post_window_c3 -> for collision_projectile the struck-ball speed is the linear fit over the quantity's own
  definition window (fits.fit_collision: frames [kc + 2, kc + 14), kc = first frame the struck ball is > 0.15 d from rest) instead of the hinge-line slope, which
  overestimated the speed ratio 6.6-16.7 % in 8 of 9 failed v1.2 validation clips (rolling / decelerating struck balls). collision (P5) and all other
  phenomena are unchanged (key absent = v1.1 behaviour).
CAMERA: CoTracker3 grid on the background (outside all candidate boxes, dilated by one box size); per-frame median
  displacement vector; camera moving if the median over the fit window of its norm > camera_px (2 px/frame as m0.1.4).
  (m0.1.4 uses row/column intensity profiles.)
COVERAGE: valid centres over the estimator's window >= 0.8 (as m0.1.4).

ESTIMATORS (each primary quantity; m0.1.4 in brackets; time unit s, v axis up):
  freefall g_eff: fall window = highest point -> first prominent minimum (landing), minus land_excl frames before
    landing; second differences of v with step s = ff_step frames, a_k = (v[k+s] - 2 v[k] + v[k-s]) / (s dt)^2;
    g = -(trimmed mean, ff_trim each side) x scale. [one quadratic fit of the window]
  projectile flight_time_s: launch = first valid frame (t0, level v0); landing time = linear interpolation of the
    first downward crossing of v0 after the apex. peak_height_over_range: apex = 3-point parabolic interpolation at
    the highest sample (exact for a sampled parabola); range = |u(t_land) - u(t0)| with u linearly interpolated.
    [quadratic v(t) + linear u(t) fit, roots at launch height]
  bounce / projectile_bounce bounce_height_ratio, rebound_interval_s: gravity in px from robust second differences
    over all flight frames (>= bnc_excl frames from every contact); each contact time and contact level from the
    intersection of two g-constrained ballistic extrapolations, one from the last two samples before the contact and
    one from the first two after (difference of two curves of equal curvature is linear -> one root); apex heights by
    3-point parabolic interpolation (release: the highest sample if the vertex would lie before the clip, as m0.1.4's
    definition); h_i = apex_i - contact level; ratio = (h1/h0 + h2/h1) / 2 (the task's definition); interval =
    t_c2 - t_c1. [three quadratic segment fits, segment intersections]
  pendulum period_s: midline = mean of u over whole half-periods (iterated twice), zero crossings by linear
    interpolation, half period = least-squares slope of crossing time vs crossing index; period = 2 x slope.
    [damped cosine curve_fit]
  collision / collision_projectile struck_speed_ratio, approach_speed_mps: whole-trajectory piecewise-linear fits with
    automatically found breakpoints. Struck ball: hinge (at rest, then linear), breakpoint searched on a 0.02-frame
    grid, post segment grown while each new sample is within coll_tol_px of the line. Incoming ball: continuous
    two-slope hinge over frame 0 .. end of the struck ball's post segment, breakpoint searched the same way; approach
    = |pre slope| x scale, ratio = struck slope / pre slope. [12-frame linear windows before / after the first
    frame the struck ball has moved > 0.15 diameters]
  v1.1 (EXP-006b fix round, D-058; v1 failed validation 0.893, C3 0.775 / P3 0.80): incoming ball = continuous hinge
    with a QUADRATIC approach segment (decelerating approach allowed, C3 rolls on a table); approach velocity = mean
    velocity of that segment over the quantity's definition window, the 12 frames ending 3 frames before the first frame
    the struck ball is > 0.15 diameters from rest (window centre = that frame - 8.5). The window is part of the
    quantity's definition, not of the estimator: the hidden reference approach_speed_mps is computed by
    fits.fit_collision (W=12, excl=2) on the simulated states (sim.simulate -> fits.fit), so both measurers share it
    (paper: shared items = detection, diameter ruler, approach-speed time window). Bounce contacts: when neither side's
    solution lies inside its sample interval, the solution nearest to its interval within half a frame is taken
    (bnc_meet_tol 0.5); contact prominence 3 % of the vertical range (prom_frac 0.03). Set on the tuning set only.
  pendulum_collision (C2) and event chains are not supported (not in the EXP-006 clip set): unmeasurable.
STATUS: ok / unmeasurable (estimator failed, camera moving, coverage < 0.8, object not found). No R² floors (m0.1.4's
  floors are tied to its fits); each estimator has its own sanity checks listed in the code.
FRAME RATE (EXP-009, D-093/D-094): fps= / --fps / an item's or record's "fps" (default consts.FPS = 16, every output
  byte unchanged). Time = frames / fps (dt = 1 / fps). Every frame window and difference step above (ff_step, land_excl,
  bnc_excl, bnc_g_step, coll_min_post, coll_search, ruler_step, the 8 rest frames, the 12 detection / role frames, the
  2-frame release tolerance, the projectile's 1-frame difference step) is a 16 fps frame count converted to the same
  time span with fits.nfr(); the approach-speed definition window is derived from fits.fit_collision's converted W and
  excl, exactly as fits defines it; camera_px (px / frame at 16 fps) becomes camera_px * 16 / fps. Sample-count
  floors (< 6, < 15, < 8, len(a) < 4 ...) and sub-frame tolerances (bnc_meet_tol, the 0.02-frame grid) are not
  converted. Records of a non-default rate carry "fps".

usage (node, cwd = package copy, SRM_COMMIT set):
  python -m srm.measure_ind --cfg srm/m-ind-v1.json --items items.jsonl --out out.jsonl [--shard i/n]
      items.jsonl rows: {"video_id", "path", "task"} (task = visible task json path), as measure.py
      out rows: m0.1.4's schema (quantities -> value / status / reason, checks, tracks_px, ruler) + "raw" (centre
      tracks, ruler boxes) so that `refit` can recompute the estimators offline.
  python -m srm.measure_ind refit --cfg CFG --inp out.jsonl --out refit.jsonl     (CPU, estimators only)
"""
import argparse
import json
import os
import time

import numpy as np

from .consts import FPS, PRIMARY
from .fits import nfr

IND_VERSION = "m-ind-dev"
CFG = {
    "grid_n": 7, "grid_r_frac": 0.55, "vis_min_frac": 0.3,
    "ruler_step": 4, "ruler_gain": 1.0, "ruler_off_px": 0.0,
    "camera_px": 2.0, "coverage": 0.8,
    "ff_step": 2, "ff_trim": 0.2, "land_excl": 1,
    "bnc_excl": 2, "bnc_g_step": 2,
    "coll_tol_px": 1.5, "coll_min_post": 5, "coll_search": 8,
    "prom_frac": 0.05,
}
SUPPORTED = ("freefall", "projectile", "bounce", "projectile_bounce", "pendulum", "collision", "collision_projectile")
ROLES = {"freefall": ["ball1"], "projectile": ["ball1"], "bounce": ["ball1"], "projectile_bounce": ["ball1"],
         "pendulum": ["bob"], "collision": ["ball1", "ball2"], "collision_projectile": ["ball1", "ball2"]}
DT = 1.0 / FPS


def load_cfg(path):
    global IND_VERSION
    c = json.load(open(path))
    IND_VERSION = c.pop("version", IND_VERSION)
    CFG.update(c)
    return CFG


def _bad(reason):
    return {"quantities": {}, "status": "unmeasurable", "reason": reason, "window": None, "secondary": {}}


def _ok(q, window, **sec):
    return {"quantities": q, "status": "ok", "reason": "", "window": [int(window[0]), int(window[1])], "secondary": sec}


# ============================================================================================ estimators (CPU)
def _prom_minima(v, prom):
    """frames of local minima of v (valid samples only) with a rise >= prom to the highest sample on each side up to
    the neighbouring minimum candidate."""
    idx = np.where(np.isfinite(v))[0]
    vv = v[idx]
    cand = [j for j in range(1, len(idx) - 1) if vv[j] < vv[j - 1] and vv[j] <= vv[j + 1]]
    out = []
    for c, j in enumerate(cand):
        lo = cand[c - 1] if c else 0
        hi = cand[c + 1] if c + 1 < len(cand) else len(idx) - 1
        if vv[lo:j + 1].max() - vv[j] >= prom and vv[j:hi + 1].max() - vv[j] >= prom:
            out.append(int(idx[j]))
    return out


def _peak3(v, k):
    """vertex (t_frames, value) of the parabola through samples k-1, k, k+1 (falls back to the sample)."""
    if k <= 0 or k >= len(v) - 1 or not np.isfinite(v[k - 1:k + 2]).all():
        return float(k), float(v[k])
    a, b, c = v[k - 1], v[k], v[k + 1]
    den = a - 2 * b + c
    if den >= 0:
        return float(k), float(b)
    off = 0.5 * (a - c) / den
    return k + off, float(b - 0.25 * (a - c) * off)


def _second_diff(v, frames, s, dt=DT):
    a = []
    fs = set(frames)
    for k in frames:
        if k - s in fs and k + s in fs:
            a.append((v[k + s] - 2 * v[k] + v[k - s]) / (s * dt) ** 2)
    return np.asarray(a)


def _trim_mean(a, frac):
    a = np.sort(a)
    n = int(np.floor(frac * len(a)))
    return float(np.mean(a[n:len(a) - n])) if len(a) - 2 * n > 0 else float("nan")


def _dt(fps):
    return DT if fps == FPS else 1.0 / fps


def est_freefall(tr, scale, diam, c, fps=FPS):
    v = tr["ball1"][:, 1]
    if np.isfinite(v).sum() < 6:
        return _bad("object lost")
    rng = np.nanmax(v) - np.nanmin(v)
    if rng <= 0:
        return _bad("no vertical motion")
    mins = _prom_minima(v, c["prom_frac"] * rng)
    idx = np.where(np.isfinite(v))[0]
    kl = mins[0] if mins else int(idx[np.argmin(v[idx])])
    before = idx[idx <= kl]
    ka = int(before[np.argmax(v[before])])
    win = [k for k in idx if ka <= k <= kl - nfr(int(c["land_excl"]), fps)]
    a = _second_diff(v, win, nfr(int(c["ff_step"]), fps), _dt(fps))
    if len(a) < 4:
        return _bad("too few frames in the fall")
    g = -_trim_mean(a, c["ff_trim"]) * scale
    if not g > 0:
        return _bad("no downward acceleration")
    return _ok({"g_eff": g}, (win[0], win[-1]), n_acc=len(a), acc_spread=float(np.std(a) * scale))


def _cross_down(v, k0, level):
    for k in range(k0, len(v) - 1):
        if np.isfinite(v[k]) and np.isfinite(v[k + 1]) and v[k] > level >= v[k + 1]:
            return k + (v[k] - level) / (v[k] - v[k + 1])
    return None


def est_projectile(tr, scale, diam, c, fps=FPS):
    u, v = tr["ball1"][:, 0], tr["ball1"][:, 1]
    idx = np.where(np.isfinite(u) & np.isfinite(v))[0]
    if len(idx) < 6:
        return _bad("object lost")
    i0 = int(idx[0])
    v0 = float(v[i0])
    ka = int(idx[np.argmax(v[idx])])
    if v[ka] - v0 <= 0:
        return _bad("no rise after launch")
    # landing: first sample pair (k, k+1) after the apex with v[k+1] <= v0 + 2 % of the rise; exact ballistic solve of
    # v = v0 from sample k with gravity from second differences over the flight (apex frames included)
    rise = v[ka] - v0
    k = next((j for j in range(ka, len(v) - 1) if np.isfinite(v[j]) and np.isfinite(v[j + 1])
              and v[j + 1] <= v0 + 0.02 * rise), None)
    if k is None:
        return _bad("no return to launch height")
    fl = [j for j in idx if i0 <= j <= k]
    dt = _dt(fps)
    a = _second_diff(v, fl, nfr(1, fps), dt)
    if len(a) < 3:
        return _bad("too few in-flight frames")
    gf = -_trim_mean(a, c["ff_trim"]) * dt * dt
    if not gf > 0:
        return _bad("trajectory not parabolic")
    if k - 1 < i0 or not np.isfinite(v[k - 1]):
        return _bad("too few in-flight frames")
    w = (v[k] - v[k - 1]) - 0.5 * gf       # velocity at k from the in-flight secant (k-1, k); k+1 may be after touchdown
    disc = w * w + 2 * gf * (v[k] - v0)
    if disc < 0:
        return _bad("no return to launch height")
    kx = k + (w + np.sqrt(disc)) / gf                      # v[k] + w s - gf/2 s^2 = v0, later root
    if not (np.isfinite(u[k]) and np.isfinite(u[k - 1])):
        return _bad("object lost at landing")
    u_land = u[k] + (kx - k) * (u[k] - u[k - 1])          # horizontal motion is uniform in flight
    _, va = _peak3(v, ka)
    H, R = va - v0, abs(u_land - u[i0])
    if R <= 0:
        return _bad("no horizontal motion")
    return _ok({"peak_height_over_range": float(H / R), "flight_time_s": float((kx - i0) * dt)}, (i0, k + 1),
               range_m=float(R * scale), peak_m=float(H * scale))


def _ballistic_meet(v, kb, ka, g, dt=DT):
    """contact between the descending samples (kb-1, kb) and the ascending samples (ka, ka+1): intersection of the two
    curves y(t) = y_k + w_k (t - t_k) - g/2 (t - t_k)^2 with w from the sample pair (in frames, px)."""
    gf = g * dt * dt                                # px / frame^2
    wb = (v[kb] - v[kb - 1]) - 0.5 * gf             # velocity at kb (frames), from the secant at kb - 1/2
    wa = (v[ka + 1] - v[ka]) + 0.5 * gf             # velocity at ka, from the secant at ka + 1/2
    # yb(t) - ya(t) is linear in t (equal curvature)
    # yb(t) = v[kb] + wb (t-kb) - gf/2 (t-kb)^2 ; ya(t) = v[ka] + wa (t-ka) - gf/2 (t-ka)^2
    A = wb - wa + gf * (kb - ka)
    B = v[kb] - v[ka] - wb * kb + wa * ka - 0.5 * gf * (kb * kb - ka * ka)
    if abs(A) < 1e-9:
        return None
    tc = -B / A
    if not (kb - 0.5 <= tc <= ka + 0.5):
        return None
    yc = v[kb] + wb * (tc - kb) - 0.5 * gf * (tc - kb) ** 2
    return float(tc), float(yc)


def est_bounce(tr, scale, diam, c, fps=FPS):
    v = tr["ball1"][:, 1]
    idx = np.where(np.isfinite(v))[0]
    if len(idx) < 15:
        return _bad("object lost")
    rng = np.nanmax(v) - np.nanmin(v)
    if rng <= 0:
        return _bad("no vertical motion")
    mins = _prom_minima(v, c["prom_frac"] * rng)
    if len(mins) < 2:
        return _bad("fewer than 2 ground contacts detected")
    m1, m2 = mins[0], mins[1]
    pre = idx[idx < m1]
    if not len(pre):
        return _bad("no release before first contact")
    k0 = int(pre[np.argmax(v[pre])])
    later = [int(idx[j]) for j in range(1, len(idx) - 1)
             if idx[j] > m2 and v[idx[j]] < v[idx[j - 1]] and v[idx[j]] <= v[idx[j + 1]]]
    m3 = later[0] if later else int(idx[-1]) + 1
    # gravity (px/s^2): second differences over the three flight arcs (release .. third contact), >= bnc_excl frames
    # (plus the difference step) away from each contact
    a = []
    dt = _dt(fps)
    for ex_, s in ((nfr(int(c["bnc_excl"]), fps), nfr(int(c["bnc_g_step"]), fps)),
                   (nfr(1, fps), nfr(1, fps))):                           # short arcs: closest admissible frames
        far = [k for k in idx if k0 <= k < m3 and all(abs(k - m) > ex_ + s - 1 for m in (m1, m2, m3))]
        a = _second_diff(v, far, s, dt)
        if len(a) >= 4:
            break
    if len(a) < 4:
        return _bad("too few flight frames for gravity")
    g = -_trim_mean(a, c["ff_trim"])
    if not g > 0:
        return _bad("no downward acceleration")
    meets = []
    for m in mins[:2]:
        # the contact lies between the minimum sample and one of its neighbours: solve both, keep the solution that
        # falls inside its own sample interval (the lower contact level if both do)
        sols = []
        for kb, ka in ((m - 1, m), (m, m + 1)):
            if kb - 1 < 0 or ka + 1 >= len(v) or not np.isfinite(v[[kb - 1, kb, ka, ka + 1]]).all():
                continue
            r = _ballistic_meet(v, kb, ka, g, dt)
            tol = c.get("bnc_meet_tol", 0.1)
            if r is not None and kb - tol <= r[0] <= ka + tol:
                sols.append((max(0.0, kb - r[0], r[0] - ka), r))
        if not sols:
            return _bad("contact time not resolved")
        inside = [x for x in sols if x[0] == 0.0]
        meets.append(min(inside, key=lambda x: x[1][1])[1] if inside else min(sols, key=lambda x: x[0])[1])
    (t1, z1), (t2, z2) = meets
    zc = 0.5 * (z1 + z2)
    t0, h0v = _peak3(v, k0)
    if t0 < k0 - nfr(2, fps):
        h0v = float(v[k0])
    seg1 = idx[(idx > m1) & (idx < m2)]
    seg2 = idx[(idx > m2) & (idx < m3)]
    if len(seg1) < 3 or len(seg2) < 3:
        return _bad("rebound segment too short")
    k1 = int(seg1[np.argmax(v[seg1])])
    k2 = int(seg2[np.argmax(v[seg2])])
    if k2 >= seg2[-1]:
        return _bad("second rebound apex not observed")
    _, h1v = _peak3(v, k1)
    _, h2v = _peak3(v, k2)
    h0, h1, h2 = h0v - zc, h1v - zc, h2v - zc
    if min(h0, h1, h2) <= 0:
        return _bad("non-positive rebound height")
    return _ok({"bounce_height_ratio": float(0.5 * (h1 / h0 + h2 / h1)), "rebound_interval_s": float((t2 - t1) * dt)},
               (k0, int(seg2[-1])), g_px=float(g), g_eff=float(g * scale), contacts_frames=[t1, t2])


def _pend_arc(tr, diam, p05):
    """m-ind-v1.1p (D-208 add. 3 A, same change as m0.1.5p, own copy of the arithmetic): where the whole-period estimator answers "fewer than 1.5 periods", a visible arc of 0.5-1.5 periods
    gives the period from theta(t) = a cos(w t) + b sin(w t) on the circle-fit angle of the bob path (pivot, radius from a Kasa circle fit); guards as in fits._pend_p05_fit. None = not applicable."""
    u, v = tr["bob"][:, 0], tr["bob"][:, 1]
    ok = np.isfinite(u) & np.isfinite(v)
    if ok.sum() < p05.get("min_pts", 12):
        return None
    ii = np.where(ok)[0]; t = (ii - ii[0]).astype(float); uu, vv = u[ii], v[ii]
    dpx = float((diam or {}).get("bob") or 0.0)
    if dpx and (uu.max() - uu.min()) / 2 < p05["min_amp_diam"] * dpx:
        return None
    A = np.c_[2 * uu, 2 * vv, np.ones(len(uu))]
    cx, cy, cc = np.linalg.lstsq(A, uu ** 2 + vv ** 2, rcond=None)[0]
    R = float(np.sqrt(max(cc + cx ** 2 + cy ** 2, 0.0)))
    if not np.isfinite(R) or (dpx and R < p05["min_radius_diam"] * dpx) or not (np.all(vv < cy) or np.all(vv > cy)):
        return None
    th = np.arctan2(uu - cx, np.abs(cy - vv))
    D = float(t[-1])
    Ts = np.linspace(D / p05["max_periods"], D / p05["min_periods"], int(p05.get("grid", 400)))
    res = []
    for T in Ts:
        M = np.c_[np.cos(2 * np.pi / T * t), np.sin(2 * np.pi / T * t)]
        c = np.linalg.lstsq(M, th, rcond=None)[0]
        res.append(float(np.sum((M @ c - th) ** 2)))
    res = np.asarray(res); k = int(np.argmin(res))
    if k == 0 or k == len(Ts) - 1:
        return None
    near = Ts[res <= res[k] * (1.0 + p05["ambig"])]
    if (near.max() - near.min()) > p05["max_ambig_frac"] * Ts[k]:
        return None
    lo, hi = Ts[k - 1], Ts[k + 1]
    for _ in range(40):         # golden-section refinement of the best period
        a1, a2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        r1 = float(np.sum((np.c_[np.cos(2 * np.pi / a1 * t), np.sin(2 * np.pi / a1 * t)] @ np.linalg.lstsq(np.c_[np.cos(2 * np.pi / a1 * t), np.sin(2 * np.pi / a1 * t)], th, rcond=None)[0] - th) ** 2))
        r2 = float(np.sum((np.c_[np.cos(2 * np.pi / a2 * t), np.sin(2 * np.pi / a2 * t)] @ np.linalg.lstsq(np.c_[np.cos(2 * np.pi / a2 * t), np.sin(2 * np.pi / a2 * t)], th, rcond=None)[0] - th) ** 2))
        lo, hi = (lo, a2) if r1 < r2 else (a1, hi)
    T = 0.5 * (lo + hi)
    return float(T), (int(ii[0]), int(ii[-1])), float(D / T)


def est_pendulum(tr, scale, diam, c, fps=FPS):
    u = tr["bob"][:, 0]
    idx = np.where(np.isfinite(u))[0]
    if len(idx) < 15:
        return _bad("object lost")
    x = np.interp(np.arange(idx[0], idx[-1] + 1), idx, u[idx])     # gaps bridged linearly (coverage checked later)
    base = int(idx[0])
    mid = float(np.mean(x))
    zc = []
    for _ in range(3):        # midline: mean over the span between the first and last crossing (refined twice)
        y = x - mid
        zc = [k + y[k] / (y[k] - y[k + 1]) for k in range(len(y) - 1) if y[k] * y[k + 1] < 0]
        if len(zc) < 3:
            p05 = CFG.get("pend_p05")
            if p05:
                r = _pend_arc(tr, diam, p05)
                if r is not None:
                    return _ok({"period_s": r[0] * _dt(fps)}, r[1], n_periods=r[2], p05=True)
            return _bad("fewer than 1.5 periods observed")
        a, b = int(np.ceil(zc[0])), int(np.floor(zc[-1]))
        mid = float(np.mean(x[a:b + 1]))
    # same-direction crossings are one period apart whatever the midline offset: least-squares slope of crossing time
    # vs index for the even and the odd crossings, averaged with weights (number of intervals)
    zc = np.asarray(zc)
    sl, wt = [], []
    for sub in (zc[0::2], zc[1::2]):
        if len(sub) >= 2:
            sl.append(float(np.polyfit(np.arange(len(sub)), sub, 1)[0]))
            wt.append(len(sub) - 1)
    per_f = float(np.average(sl, weights=wt))
    if per_f <= 0:
        return _bad("crossings not ordered")
    half = per_f / 2
    period = per_f * _dt(fps)
    return _ok({"period_s": period}, (base, base + len(x) - 1), n_crossings=len(zc),
               n_periods=float((zc[-1] - zc[0]) / (2 * half)))


def _hinge_rest(t, y, tc):
    """y = r for t < tc, r + s (t - tc) after; least squares in (r, s) for fixed tc."""
    X = np.c_[np.ones_like(t), np.maximum(0.0, t - tc)]
    p, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    return p, float(np.sum((X @ p - y) ** 2))


def _hinge2q(t, y, tc):
    """continuous: y = a + s1 (t - tc) + q (t - tc)^2 before tc (decelerating approach allowed), a + s2 (t - tc) after."""
    d = t - tc
    X = np.c_[np.ones_like(t), np.minimum(0.0, d), np.where(d < 0, d * d, 0.0), np.maximum(0.0, d)]
    p, *_ = np.linalg.lstsq(X, y, rcond=None)
    return p, float(np.sum((X @ p - y) ** 2))


def _hinge2(t, y, tc):
    """continuous two-slope line: y = a + s1 (t - tc) for t < tc, a + s2 (t - tc) after."""
    X = np.c_[np.ones_like(t), np.minimum(0.0, t - tc), np.maximum(0.0, t - tc)]
    p, *_ = np.linalg.lstsq(X, y, rcond=None)
    return p, float(np.sum((X @ p - y) ** 2))


def est_collision(tr, scale, diam, c, fps=FPS, post_win=False):
    u1, u2 = tr["ball1"][:, 0], tr["ball2"][:, 0]
    k2 = np.where(np.isfinite(u2))[0]
    k1 = np.where(np.isfinite(u1))[0]
    if len(k2) < 10 or len(k1) < 10:
        return _bad("object lost")
    d2 = (diam or {}).get("ball2")
    if not d2:
        return _bad("struck-ball size unknown")
    rest = float(np.median(u2[k2[:nfr(8, fps)]]))
    moved = [k for k in k2 if abs(u2[k] - rest) > 0.5 * d2]
    if not moved:
        return _bad("no collision detected")
    # struck ball: hinge on [first valid, end], end grown sample by sample while the new sample fits the line
    kend = int(moved[0]) + nfr(int(c["coll_min_post"]), fps)
    search = c["coll_search"] if fps == FPS else nfr(int(c["coll_search"]), fps)
    if kend > k2[-1]:
        return _bad("too few frames after collision")

    km = int(moved[0])

    def fit_struck(kmax):
        f = k2[k2 <= kmax].astype(float)
        best = None
        for tc in np.arange(max(f[0] + 1, km - search), km, 0.02):   # breakpoint before the 0.5-d move
            p, sse = _hinge_rest(f, u2[k2[k2 <= kmax]], tc)
            if best is None or sse < best[2]:
                best = (tc, p, sse)
        return best
    best = fit_struck(kend)
    while best is not None and kend + 1 <= k2[-1] and np.isfinite(u2[kend + 1]):
        tc, p, _ = best
        pred = p[0] + p[1] * max(0.0, kend + 1 - tc)
        if abs(u2[kend + 1] - pred) > c["coll_tol_px"]:
            break
        kend += 1
        best = fit_struck(kend)
    if best is None:
        return _bad("struck-ball breakpoint not found")
    tc2, p2, _ = best
    s2 = p2[1] * fps
    if post_win:      # v1.3 (C3 only): struck-ball speed = linear fit over the quantity's own definition window (fits.fit_collision: frames
        #                   [kc + excl, kc + excl + W), kc = first frame the struck ball is > 0.15 d from rest), as the approach speed already is
        kc3 = next((k for k in k2 if abs(u2[k] - rest) > 0.15 * d2), None)
        if kc3 is None:
            return _bad("no collision detected")
        W3, ex3 = nfr(12, fps), nfr(2, fps)
        pk = np.array([k for k in range(kc3 + ex3, kc3 + ex3 + W3) if k <= k2[-1] and np.isfinite(u2[k])])
        if len(pk) < 4:
            return _bad("too few frames after collision")
        s2 = float(np.polyfit(pk.astype(float), u2[pk], 1)[0]) * fps
    f1 = k1[k1 <= kend]
    if len(f1) < 8:
        return _bad("incoming ball lost")
    if best is None:
        return _bad("struck-ball breakpoint not found")
    b1 = None
    tc2 = best[0]
    quad = c.get("coll_pre", "line") == "quad_window"
    hf = _hinge2q if quad else _hinge2
    for tc in np.arange(max(f1[0] + 2, tc2 - search), min(f1[-1] - 1, tc2 + search), 0.02):
        p, sse = hf(f1.astype(float), u1[f1], tc)
        if b1 is None or sse < b1[2]:
            b1 = (tc, p, sse)
    if b1 is None:
        return _bad("incoming-ball breakpoint not found")
    tc1, p1, _ = b1
    if quad:
        # v1.1: approach speed = mean velocity of the quadratic approach segment over the quantity's definition window
        # (the 12 frames ending 3 frames before the first frame the struck ball is > 0.15 diameters from rest, PLAN
        # §2.2 / fits.fit_collision); centre of the window = that frame - 8.5
        kc = next((k for k in k2 if abs(u2[k] - rest) > 0.15 * d2), None)
        if kc is None:
            return _bad("no collision detected")
        if fps == FPS:
            tw = min(kc - 8.5, tc1)
        else:     # fits.fit_collision's window at this rate: frames [kc - excl - W, kc - excl - 1], centre below
            W_, ex_ = nfr(12, fps), nfr(2, fps)
            tw = min(kc - ex_ - (W_ + 1) / 2, tc1)
        s1 = (p1[1] + 2 * p1[2] * (tw - tc1)) * fps
        p1 = np.array([p1[0], p1[1] + 2 * p1[2] * (tw - tc1), p1[3]])
    else:
        s1 = p1[1] * fps
    if abs(s1) <= 0:
        return _bad("incoming ball not moving")
    return _ok({"struck_speed_ratio": float(s2 / s1), "approach_speed_mps": float(abs(s1) * scale)},
               (int(min(f1[0], k2[0])), kend), contact_struck_frames=float(tc2), contact_incoming_frames=float(tc1),
               incoming_after_ratio=float(p1[2] / p1[1]) if p1[1] else None)


EST = {"freefall": est_freefall, "projectile": est_projectile, "bounce": est_bounce,
       "projectile_bounce": est_bounce, "pendulum": est_pendulum, "collision": est_collision,
       "collision_projectile": lambda tr, scale, diam, c, fps=FPS: est_collision(tr, scale, diam, c, fps, post_win=bool(c.get("coll_post_window_c3")))}


def cam_limit(c, fps=FPS):
    """camera threshold in px per frame at this rate (camera_px is px / frame at 16 fps)."""
    return c["camera_px"] if fps == FPS else c["camera_px"] * FPS / fps


def judge(phen, tracks, scale, diam_px, camera_px, cfg=None, fps=FPS):
    """estimator + checks -> (quantities dict in m0.1.4's schema, extra)."""
    c = cfg or CFG
    if phen not in EST:
        res = _bad("phenomenon not supported by m-ind")
    elif fps == FPS:
        res = EST[phen](tracks, scale, diam_px, c)
    else:
        res = EST[phen](tracks, scale, diam_px, c, fps=fps)
    reason = res["reason"]
    win = res.get("window")
    cov = None
    if res["status"] == "ok":
        cov = float(np.mean([np.isfinite(tracks[r][win[0]:win[1] + 1, 0]).mean() for r in tracks]))
        if camera_px is not None and camera_px == camera_px and camera_px > cam_limit(c, fps):
            reason = f"camera moving ({camera_px:.1f} px/frame)"
        elif cov < c["coverage"]:
            reason = f"object lost in {100 * (1 - cov):.0f}% of the window"
    st = "unmeasurable" if reason else "ok"
    q = {k: {"value": res["quantities"].get(k), "status": st if res["quantities"].get(k) is not None else "unmeasurable",
             "reason": reason} for k in PRIMARY[phen]}
    return q, {"window": win, "coverage": cov, "secondary": res.get("secondary", {}), "reason": reason}


# ============================================================================================ tracking (GPU)
class IndMeasurer:
    def __init__(self, device="cuda", dino=None, cotracker=None):
        import torch
        from transformers import AutoProcessor, GroundingDinoForObjectDetection
        from cotracker.predictor import CoTrackerPredictor
        from . import measure as M
        self.M = M
        dino = dino or f"{M.MODELS}/grounding-dino-base"
        cotracker = cotracker or f"{M.MODELS}/cotracker3/scaled_offline.pth"
        self.torch, self.device = torch, device
        self.dproc = AutoProcessor.from_pretrained(dino)
        self.dino = GroundingDinoForObjectDetection.from_pretrained(dino).to(device).eval()
        self.cot = CoTrackerPredictor(checkpoint=cotracker, offline=True, window_len=60).to(device).eval()

    def detect(self, frame, noun, k):
        return self.M.Measurer.detect(self, frame, noun, k)          # shared detection (same code, same THRESH)

    def _track(self, frames, queries):
        torch = self.torch
        q = torch.tensor(queries, dtype=torch.float32, device=self.device)[None]
        vid = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].float().to(self.device)
        with torch.no_grad():
            tr, vi = self.cot(vid, queries=q, backward_tracking=True)
        return tr[0].cpu().numpy(), vi[0].cpu().numpy() > 0.5

    def measure_raw(self, frames, task, fps=FPS):
        """-> raw dict (centre tracks px [u, v_up], ruler boxes, camera) or {"error": ...}. Frame windows (12 detection
        frames, ruler_step, 12 / 4 role-assignment frames) are 16 fps counts converted with nfr()."""
        T, H, W = frames.shape[:3]
        objs = task["objects"]
        nouns = [self.M.noun_of(o["query"]) for o in objs]
        k = len(objs)
        same = len(set(nouns)) == 1
        nc = max(int(self.M.THRESH["n_cand"]), k)
        groups, fi = None, None
        for f in range(min(T, nfr(12, fps))):
            if same:
                det = self.detect(frames[f], nouns[0], nc)
                if len(det) >= k:
                    groups, fi = [det], f
                    break
            else:
                det = [self.detect(frames[f], nn, int(self.M.THRESH["n_cand"])) for nn in nouns]
                if all(len(d) >= 1 for d in det):
                    groups, fi = det, f
                    break
        if groups is None:
            return {"error": f"found fewer than {k} of {sorted(set(nouns))} in the first frames"}
        flat = [(g, b, sc) for g, d in enumerate(groups) for b, sc in d]
        n = int(CFG["grid_n"])
        g1 = np.linspace(-1, 1, n)
        gx, gy = np.meshgrid(g1, g1)
        inside = gx ** 2 + gy ** 2 <= 1.0
        queries, owner = [], []
        for j, (_, b, _) in enumerate(flat):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            r = CFG["grid_r_frac"] * min(b[2] - b[0], b[3] - b[1]) / 2
            for x, y in zip(gx[inside], gy[inside]):
                queries.append([float(fi), cx + r * x, cy + r * y])
                owner.append(j)
        # background grid outside every candidate box (dilated by one box size) for the camera check
        ys, xs = np.mgrid[16:H - 16:32, 16:W - 16:32]
        bgq = []
        for x, y in zip(xs.ravel(), ys.ravel()):
            if all(not (b[0] - (b[2] - b[0]) <= x <= b[2] + (b[2] - b[0]) and b[1] - (b[3] - b[1]) <= y <= b[3] + (b[3] - b[1]))
                   for _, b, _ in flat):
                bgq.append([float(fi), float(x), float(y)])
        tr, vi = self._track(frames, queries + bgq)
        owner = np.asarray(owner)
        nobj = len(queries)
        cents, info = [], []
        for j, (g, b, sc) in enumerate(flat):
            sel = np.where(owner == j)[0]
            c = np.full((T, 2), np.nan)
            dia = float(np.mean([b[2] - b[0], b[3] - b[1]]))
            for t in range(T):
                ok = sel[vi[t, sel]]
                if len(ok) >= CFG["vis_min_frac"] * len(sel):
                    x, y = np.median(tr[t, ok, 0]), np.median(tr[t, ok, 1])
                    if dia / 2 <= x <= W - dia / 2 and dia / 2 <= y <= H - dia / 2:
                        c[t] = (x, y)
            okc = np.isfinite(c[:, 0])
            mot = float(np.nanmax(np.hypot(c[okc, 0] - c[fi, 0], c[okc, 1] - c[fi, 1]))) if okc.any() and okc[fi] else 0.0
            cents.append(c)
            info.append({"group": g, "box": [round(float(x), 1) for x in b], "score": round(sc, 3), "diam_px": dia,
                         "motion_px": round(mot, 1), "moving": mot >= max(3.0, self.M.THRESH["static_frac"] * dia)})

        def iou(i, j):
            return self.M._iou(flat[i][1], flat[j][1])

        def pick(cand, nn, taken):
            cand = [i for i in cand if i not in taken]
            cand = sorted(cand, key=lambda i: (not info[i]["moving"], -info[i]["score"]))
            out = []
            for i in cand:
                if len(out) == nn:
                    break
                dio = self.M.THRESH.get("distinct_iou")
                if dio is None or all(iou(i, j) <= dio for j in list(taken) + out):
                    out.append(i)
            return out
        if same:
            chosen = pick(list(range(len(flat))), k, set())
        else:
            chosen = []
            for g in range(k):
                chosen += pick([j for j in range(len(flat)) if flat[j][0] == g], 1, set(chosen))
        if len(chosen) < k:
            return {"error": "no separate object left for a role", "candidates": info}
        uv = [np.c_[cents[i][:, 0], -cents[i][:, 1]] for i in chosen]
        if k == 2 and same:
            n12, n4 = nfr(12, fps), nfr(4, fps)
            mv = [np.nanmax(np.abs(u[:n12, 0] - np.nanmedian(u[:n4, 0]))) if np.isfinite(u[:n12, 0]).sum() >= n4 else 0
                  for u in uv]
            order = [int(np.argmax(mv)), 1 - int(np.argmax(mv))]
        else:
            order = list(range(k))
        uv = [uv[i] for i in order]
        chosen = [chosen[i] for i in order]
        # ruler boxes: every ruler_step-th frame, the detection box containing the tracked centre (nearest centre)
        boxes = [[] for _ in range(k)]
        for t in range(0, T, nfr(int(CFG["ruler_step"]), fps)):
            dets = []
            for nn in sorted(set(nouns)):
                dets += [(nn, d[0]) for d in self.detect(frames[t], nn, max(k, 2))]
            for oi in range(k):
                c = uv[oi][t]
                if not np.isfinite(c).all():
                    continue
                x, y = c[0], -c[1]
                best = None
                for nn, b in dets:
                    if nn != nouns[oi] or not (b[0] <= x <= b[2] and b[1] <= y <= b[3]):
                        continue
                    dd = np.hypot((b[0] + b[2]) / 2 - x, (b[1] + b[3]) / 2 - y)
                    if best is None or dd < best[0]:
                        best = (dd, b)
                if best is None:
                    continue
                b = best[1]
                if b[0] <= 2 or b[1] <= 2 or b[2] >= W - 3 or b[3] >= H - 3:
                    continue
                boxes[oi].append([t, float(b[2] - b[0]), float(b[3] - b[1])])
        # camera: background points
        bg = slice(nobj, None)
        btr, bvi = tr[:, bg], vi[:, bg]
        cam = []
        for t in range(T - 1):
            ok = bvi[t] & bvi[t + 1]
            if ok.sum() >= 5:
                d = btr[t + 1, ok] - btr[t, ok]
                cam.append([float(np.median(d[:, 0])), float(np.median(d[:, 1]))])
            else:
                cam.append([float("nan"), float("nan")])
        return {"frame": fi, "candidates": info, "chosen": chosen, "tracks": [np.round(u, 3).tolist() for u in uv],
                "ruler_boxes": boxes, "camera_dxdy": cam, "n_points_per_object": int(inside.sum()),
                "n_bg_points": len(bgq)}


def from_raw(raw, task, cfg=None, fps=FPS):
    """raw (measure_raw output) + visible task -> m0.1.4-schema record (quantities, checks)."""
    c = cfg or CFG
    if fps == FPS:
        fps = FPS
    phen = task["phenomenon"]
    out = {"measure_version": IND_VERSION, "phenomenon": phen, "quantities": {}, "checks": {}}
    if fps != FPS:
        out["fps"] = fps
    if phen not in SUPPORTED:
        raw = {"error": "phenomenon not supported by m-ind"}
    if "error" in raw:
        out["quantities"] = {q: {"value": None, "status": "unmeasurable", "reason": raw["error"]} for q in PRIMARY[phen]}
        return out
    roles = ROLES[phen]
    tracks = {r: np.asarray(raw["tracks"][i], float) for i, r in enumerate(roles)}
    diam_m = {o["id"]: o.get("diameter_m") for o in task["objects"]}
    dpx, scales = {}, []
    for i, r in enumerate(roles):
        bx = raw["ruler_boxes"][i]
        if len(bx) >= 3:
            dpx[r] = float(np.median([(w + h) / 2 for _, w, h in bx])) * c["ruler_gain"] - c.get("ruler_off_px_" + phen, c["ruler_off_px"])
            if diam_m.get(r) and dpx[r] > 0:
                scales.append(diam_m[r] / dpx[r])
    if not scales:
        out["quantities"] = {q: {"value": None, "status": "unmeasurable", "reason": "ruler: ball box not found"}
                             for q in PRIMARY[phen]}
        return out
    scale = float(np.mean(scales))
    cam = np.asarray(raw["camera_dxdy"], float)
    q, ex = judge(phen, tracks, scale, dpx, None, c, fps)
    camv = float("nan")
    if ex["window"] is not None:
        a, b = ex["window"]
        seg = cam[max(0, a):max(a + 1, min(len(cam), b))]
        nrm = np.hypot(seg[:, 0], seg[:, 1])
        nrm = nrm[np.isfinite(nrm)]
        camv = float(np.median(nrm)) if len(nrm) else float("nan")
        if camv == camv and camv > cam_limit(c, fps) and not ex["reason"]:
            reason = f"camera moving ({camv:.1f} px/frame)"
            q = {k: {"value": v["value"], "status": "unmeasurable", "reason": reason} for k, v in q.items()}
    out["quantities"] = q
    out["checks"] = {"scale_m_per_px": scale, "diam_px": dpx, "camera_px": camv, "window": ex["window"],
                     "coverage": ex["coverage"]}
    out["secondary"] = ex["secondary"]
    return out


# ============================================================================================ CLI
def _visible(path):
    t = json.load(open(path))
    return {"task_id": t["task_id"], "phenomenon": t["phenomenon"], "objects": t["objects"]}


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "refit":
        ap = argparse.ArgumentParser()
        ap.add_argument("--cfg", required=True)
        ap.add_argument("--inp", required=True)
        ap.add_argument("--out", required=True)
        ap.add_argument("--fps", type=float, default=None, help="for records without their own 'fps' (default 16)")
        a = ap.parse_args(argv[1:])
        load_cfg(a.cfg)
        with open(a.out + ".tmp", "w") as fo:
            for line in open(a.inp):
                r = json.loads(line)
                rec = from_raw(r["raw"], r["task"], fps=r.get("fps") or a.fps or FPS)
                rec.update(video_id=r["video_id"], task=r["task"])
                fo.write(json.dumps(rec) + "\n")
        os.replace(a.out + ".tmp", a.out)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--fps", type=float, default=None, help="for items without their own 'fps' (default 16)")
    a = ap.parse_args(argv)
    load_cfg(a.cfg)
    from . import measure as M
    M.load_cfg(os.path.join(os.path.dirname(__file__), "m0.1.4.json"))     # detection thresholds shared with m0.1.4
    i, n = map(int, a.shard.split("/"))
    items = [json.loads(x) for x in open(a.items) if x.strip()][i::n]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(x)["video_id"] for x in open(a.out) if x.strip()}
    im = IndMeasurer()
    with open(a.out, "a") as fo:
        for it in items:
            if it["video_id"] in done:
                continue
            t0 = time.time()
            task = _visible(it["task"])
            fps = it.get("fps") or a.fps or FPS
            if fps == FPS:
                fps = FPS
            try:
                frames = M.read_video(it["path"])
                raw = im.measure_raw(frames, task) if fps == FPS else im.measure_raw(frames, task, fps=fps)
            except Exception as e:      # noqa: BLE001 -- one bad clip must not stop the shard; recorded as unmeasurable
                raw = {"error": f"exception: {type(e).__name__}: {str(e)[:200]}"}
            rec = from_raw(raw, task, fps=fps)
            rec.update(video_id=it["video_id"], task=task, raw=raw, wall_s=round(time.time() - t0, 1),
                       commit=os.environ.get("SRM_COMMIT"))
            fo.write(json.dumps(rec) + "\n")
            fo.flush()


if __name__ == "__main__":
    main()
