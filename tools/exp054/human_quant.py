"""EXP-054 third ruler: physical quantities from HUMAN-clicked points only (spec exp/queue/EXP-054.md section 6).

Independent implementation of what srm/fits.py computes for tracker output: the QUANTITY and EVENT-WINDOW
DEFINITIONS are transcribed from fits.py (line numbers in each docstring) and the code is written separately. It does
not import srm.fits / measure / measure_ind / measure_alt, nor tools/annot_e/human_fit.py (which imports fits).
Only the constant tables of srm.consts (FPS, PRIMARY) are imported; srm/__init__.py is empty so that
import does not pull fits (checked by the assertion below and by human_quant_validate.py's `python -I` self-test).

Inputs, per clip: tracks[object_id] = (T, 2) float array [u_px, v_px], v UP-positive (v = -y_px), NaN on frames without a
click (the human protocol clicks every 2nd frame, so about half the rows are NaN); fps (16) and T (81); diam_px[object_id] =
the object's pixel diameter (median of the clicked diameters, `ruler_px`); diameter_m[object_id] = the task's known
diameter. Scale = mean over the phenomenon's objects of diameter_m / diam_px (as the annotation protocol: human_fit.py L87).
Every function returns None + a reason when the clicks do not support the quantity; nothing raises on short data.
Quantity names, units and tolerances: srm.consts (PRIMARY / UNITS / TOLERANCE).

Where the numerics differ on purpose from fits.py: (1) a non-concave fitted arc (freefall) is "unmeasurable" here, fits.py
returns the (negative) g; (2) the damped-cosine fit of the pendulum is a variable-projection grid search (linear least
squares for amplitude/phase/offset at each (lambda, omega)) instead of scipy curve_fit; (4) contact minima use topographic
prominence and the 3rd bounce contact must follow the post-c2 apex (2026-10-26, needed for dense clicks around a contact, where
fits.py's neighbour-candidate rule rejects noise twins; identical on clean tracks, stride-2 numbers moved by <= 0.01); (3) the PEND_P05 arc-fit branch of
fits.py is not reproduced (a measurer option, off by default). Everything else (polynomial degrees, windows, thresholds)
is the same definition, so on noise-free clicks the two agree to rounding.
"""
import math
import os
import sys

import numpy as np

PV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if f"{PV}" not in sys.path:
    sys.path.insert(0, f"{PV}")
from srm.consts import FPS, PRIMARY  # noqa: E402  (constant tables only)

assert not any(m in sys.modules for m in ("srm.fits", "srm.measure", "srm.measure_ind", "srm.measure_alt"))

MIN_PTS = 5          # fits.py L22: fit-stability floor, in clicked points (not a time span)
MOVED_FRAC = 0.15    # fits.py L342: "visibly moved" = more than 0.15 x the struck ball's diameter from rest
RULER_Q = ("g_eff", "approach_speed_mps")   # quantities that use the ruler (tools/annot_e/human_fit.py L34 grouping)
ROLES = {"freefall": ("ball1",), "projectile": ("ball1",), "bounce": ("ball1",), "pendulum": ("bob",),
         "collision": ("ball1", "ball2"), "pendulum_collision": ("ball1", "ball2")}
ALIAS = {"projectile_bounce": "bounce", "collision_projectile": "collision"}   # fits.py L500-503 (C3: basic collision fit)


class _Fail(Exception):
    """a quantity cannot be produced from the clicks; str(e) is the reason."""


def _nfr(n, fps):
    """n frames at the 16 fps reference rate -> same time span in frames at `fps` (fits.py L25-30), at least 1."""
    return n if fps == FPS else max(1, int(math.floor(n * fps / FPS + 0.5)))


def ruler_px(diams):
    """pixel diameter of a ball = median of the clicked diameters (>0); None if there is none (annotation task E 'Ruler')."""
    d = [float(x) for x in (diams or []) if x is not None and np.isfinite(x) and x > 0]
    return float(np.median(d)) if d else None


def _quad(t, y):
    """least-squares parabola, coefficients (a, b, c) of a t^2 + b t + c."""
    return np.polyfit(t, y, 2)


def _line(t, y):
    return np.polyfit(t, y, 1)


def _prominent_minima(v, idx, prom):
    """clicked frames that are strict local minima of v (v[j] < previous, <= next) with topographic prominence >= prom: the
    smaller of the two highest points met walking left / right until a LOWER click (or the end) is reached, minus v[j].
    fits.py L136-147 takes the maxima up to the NEIGHBOURING candidate minima instead; the two agree when candidates are
    separated (stride-2 clicks) but fits.py rejects both of a pair of noise twins at a contact when every frame near the contact
    is clicked (the higher twin and the lower one see each other as the neighbour), so the walk-to-a-lower-point form is used."""
    vv = v[idx]
    out = []
    for j in range(1, len(idx) - 1):
        if not (vv[j] < vv[j - 1] and vv[j] <= vv[j + 1]):
            continue
        l = j
        while l > 0 and vv[l - 1] >= vv[j]:
            l -= 1
        r = j
        while r < len(idx) - 1 and vv[r + 1] >= vv[j]:
            r += 1
        if vv[l:j + 1].max() - vv[j] >= prom and vv[j:r + 1].max() - vv[j] >= prom:
            out.append(int(idx[j]))
    return out


# --------------------------------------------------------------------------------------------------------- freefall
def freefall(t, v, scale):
    """g_eff (m/s^2). Definition = fits.py fit_freefall L67-90: landing = first prominent (>= 5 % of the vertical range on both
    sides) local minimum of v, else the first click within 2 % of the range above the lowest click; release = the highest click
    up to the landing; g = -2 a x scale of the least-squares parabola over the clicks [release, landing) (landing excluded).
    Differs: a parabola that is not concave (a >= 0) is unmeasurable here. Returns (value, secondary)."""
    idx = np.flatnonzero(np.isfinite(v))
    if len(idx) < MIN_PTS:
        raise _Fail("object lost: fewer than 5 clicked centres")
    lo, hi = v[idx].min(), v[idx].max()
    if hi - lo <= 0:
        raise _Fail("no vertical motion")
    mins = _prominent_minima(v, idx, 0.05 * (hi - lo))
    land = mins[0] if mins else int(idx[v[idx] <= lo + 0.02 * (hi - lo)][0])
    upto = idx[idx <= land]
    rel = int(upto[np.argmax(v[upto])])
    win = idx[(idx >= rel) & (idx < land)]
    if len(win) < MIN_PTS:
        raise _Fail("too few clicks before landing")
    a = _quad(t[win], v[win])[0]
    if a >= 0:
        raise _Fail("fall is not a concave arc")
    return {"g_eff": float(-2 * a * scale)}, {"window_frames": [int(win[0]), int(win[-1])]}


# ------------------------------------------------------------------------------------------------------- projectile
def projectile(t, u, v, scale):
    """peak_height_over_range, flight_time_s (primary); g_eff, range_m, peak_m, v0_mps (secondary). Definition = fits.py
    fit_projectile L93-133: launch = first click; apex = highest click; landing = first click after the apex that is at or
    below launch height + 2 % of the rise; window = clicks [launch, landing). Parabola for v(t), straight line for u(t),
    both least squares; launch height = the fitted v at the launch click; flight time = distance between the two roots of the
    v parabola at that height (= 2 |t_vertex - t_launch|); H = vertex height - launch height; R = |du/dt| x flight time;
    peak_height_over_range = H / R (pixel units, ruler-free). Differs: nothing in the definitions (v0_mps is new)."""
    idx = np.flatnonzero(np.isfinite(u) & np.isfinite(v))
    if len(idx) < MIN_PTS:
        raise _Fail("object lost: fewer than 5 clicked centres")
    k0 = int(idx[0])
    ka = int(idx[np.argmax(v[idx])])
    rise = v[ka] - v[k0]
    if rise <= 0:
        raise _Fail("no rise after launch")
    after = idx[(idx > ka) & (v[idx] <= v[k0] + 0.02 * rise)]
    if len(after) == 0:
        raise _Fail("no landing observed")
    win = idx[(idx >= k0) & (idx < after[0])]
    if len(win) < MIN_PTS:
        raise _Fail("too few in-flight clicks")
    a, b, _ = _quad(t[win], v[win])
    su, _ = _line(t[win], u[win])
    if a >= 0:
        raise _Fail("trajectory not parabolic")
    tv = -b / (2 * a)
    t_f = 2 * abs(tv - t[k0])
    h = -a * (tv - t[k0]) ** 2                 # vertex height above the launch height
    rng_px = abs(su) * t_f
    if rng_px <= 0 or t_f <= 0:
        raise _Fail("no horizontal motion")
    vy0 = 2 * a * t[k0] + b
    sec = {"g_eff": float(-2 * a * scale), "range_m": float(rng_px * scale), "peak_m": float(h * scale),
           "v0_mps": float(math.hypot(su, vy0) * scale), "window_frames": [int(win[0]), int(win[-1])]}
    return {"peak_height_over_range": float(h / rng_px), "flight_time_s": float(t_f)}, sec


# ----------------------------------------------------------------------------------------------------------- bounce
def _meet(ca, cb, near):
    """time of the intersection of two parabolas closest to `near`, and the height there; None if they do not meet."""
    d = np.asarray(ca) - np.asarray(cb)
    if abs(d[0]) > 1e-12:
        r = np.roots(d)
        r = r[np.abs(r.imag) < 1e-9].real
    elif d[1] != 0:
        r = np.array([-d[2] / d[1]])
    else:
        r = np.array([])
    if len(r) == 0:
        return None
    tc = float(r[np.argmin(np.abs(r - near))])
    return tc, float(np.polyval(ca, tc))


def bounce(t, v):
    """bounce_height_ratio, rebound_interval_s. Definition = fits.py fit_bounce L150-211: needs >= 15 clicks; contacts c1, c2 =
    the first two prominent (>= 5 % of the range) local minima; c3 = the next strict local minimum of ANY prominence after c2
    that follows the highest click after c2 (fits.py: simply the next one; the apex condition only skips noise twins of c2 and
    gives the same c3 on a clean track; else past the last click); release = highest click before c1. Three parabolas (least squares) over the clicks strictly
    inside [release, c1), (c1, c2), (c2, c3), each >= 4 clicks and concave. Contact height zc = mean of the heights of the
    two neighbouring-parabola intersections; apex heights h0 (first parabola's vertex if it lies no more than 2 frames before
    the release click, else its value at the release click), h1, h2 (vertices of parabolas 2, 3; apex 3 must not lie more than
    1 frame beyond its last click) are measured above zc, all > 0. ratio = (h1/h0 + h2/h1) / 2; interval = distance between the
    two roots of parabola 2 at height zc. Differs: nothing in the definitions."""
    idx = np.flatnonzero(np.isfinite(v))
    if len(idx) < 3 * MIN_PTS:
        raise _Fail("object lost: fewer than 15 clicked centres")
    rng = v[idx].max() - v[idx].min()
    if rng <= 0:
        raise _Fail("no vertical motion")
    mins = _prominent_minima(v, idx, 0.05 * rng)
    if len(mins) < 2:
        raise _Fail("fewer than 2 ground contacts detected")
    c1, c2 = mins[0], mins[1]
    vv = v[idx]
    after2 = np.flatnonzero(idx > c2)
    apex2 = int(after2[np.argmax(vv[after2])]) if len(after2) else len(idx)      # highest click after the 2nd contact
    later = [int(idx[j]) for j in range(max(apex2, 1), len(idx) - 1) if vv[j] < vv[j - 1] and vv[j] <= vv[j + 1]]
    c3 = later[0] if later else int(idx[-1]) + 1
    before = idx[idx < c1]
    rel = int(before[np.argmax(v[before])]) if len(before) else int(idx[0])
    segs = [idx[(idx >= rel) & (idx < c1)], idx[(idx > c1) & (idx < c2)], idx[(idx > c2) & (idx < c3)]]
    if min(len(s) for s in segs) < 4:
        raise _Fail("rebound segment too short to fit")
    cs = [_quad(t[s], v[s]) for s in segs]
    if any(c[0] >= 0 for c in cs):
        raise _Fail("segment not parabolic")
    m1, m2 = _meet(cs[0], cs[1], t[c1]), _meet(cs[1], cs[2], t[c2])
    if m1 is None or m2 is None:
        raise _Fail("contact time not resolved")
    zc = 0.5 * (m1[1] + m2[1])
    vertex = [(-c[1] / (2 * c[0])) for c in cs]
    top = [float(np.polyval(c, tv)) for c, tv in zip(cs, vertex)]
    h0_top = top[0] if vertex[0] >= t[rel] - 2.0 / FPS else float(np.polyval(cs[0], t[rel]))
    if vertex[2] > t[segs[2][-1]] + 1.0 / FPS:
        raise _Fail("second rebound apex not observed")
    h0, h1, h2 = h0_top - zc, top[1] - zc, top[2] - zc
    if min(h0, h1, h2) <= 0:
        raise _Fail("non-positive rebound height")
    disc = cs[1][1] ** 2 - 4 * cs[1][0] * (cs[1][2] - zc)
    if disc < 0:
        raise _Fail("rebound does not return to contact height")
    dt1 = math.sqrt(disc) / abs(cs[1][0])        # root distance of a t^2 + b t + (c - zc)
    sec = {"e1": float(math.sqrt(h1 / h0)), "e2": float(math.sqrt(h2 / h1)),
           "contacts_s": [m1[0], m2[0]], "window_frames": [int(segs[0][0]), int(segs[2][-1])]}
    return {"bounce_height_ratio": float(0.5 * (h1 / h0 + h2 / h1)), "rebound_interval_s": float(dt1)}, sec


# --------------------------------------------------------------------------------------------------------- pendulum
def _damped_cos_grid(tau, x, lams, ws):
    """SSE of x ~ c + exp(-lam tau) (a cos w tau + b sin w tau) minimised over (a, b, c) for every (lam, w): shape (nl, nw)."""
    e = np.exp(-np.asarray(lams)[:, None, None] * tau)               # (nl, 1, n)
    ph = np.asarray(ws)[None, :, None] * tau                         # (1, nw, n)
    m = np.stack([e * np.cos(ph), e * np.sin(ph), np.ones((len(lams), len(ws), len(tau)))], axis=-1)
    g = np.einsum("lwni,lwnj->lwij", m, m) + 1e-12 * np.eye(3)
    b = np.einsum("lwni,n->lwi", m, x)
    sol = np.linalg.solve(g, b[..., None])[..., 0]
    return float(x @ x) - np.einsum("lwi,lwi->lw", b, sol)


def pendulum(t, u):
    """period_s. Definition = fits.py fit_pendulum L275-324: horizontal centre u(t) over the clicked frames (>= 15 clicks); a
    first period guess from the zero crossings of u - mean (needs >= 3 crossings; T0 = 2 x mean crossing spacing); then
    u ~ c + A exp(-lam t) cos(w t + phi); period = 2 pi / |w| of the damped fit (not the undamped frequency); unmeasurable if
    the clicked span is < 1.5 periods. Differs: least squares by variable projection on a (lam, w) grid refined twice, and the
    PEND_P05 arc fit is not reproduced. Returns also n_periods."""
    idx = np.flatnonzero(np.isfinite(u))
    if len(idx) < 3 * MIN_PTS:
        raise _Fail("object lost: fewer than 15 clicked centres")
    tt, x = t[idx], u[idx]
    x0 = x - x.mean()
    zc = [tt[i] - x0[i] * (tt[i + 1] - tt[i]) / (x0[i + 1] - x0[i]) for i in range(len(x0) - 1) if x0[i] * x0[i + 1] < 0]
    if len(zc) < 3:
        raise _Fail("fewer than 1.5 periods observed")
    w0 = 2 * math.pi / (2 * float(np.mean(np.diff(zc))))
    tau = tt - tt[0]
    lams = np.array([-0.2, -0.1, 0.0, 0.1, 0.25, 0.5, 1.0])
    ws = w0 * np.linspace(0.6, 1.5, 361)
    sse = _damped_cos_grid(tau, x, lams, ws)
    il, iw = np.unravel_index(np.argmin(sse), sse.shape)
    for _ in range(2):                                              # zoom on the best cell, twice
        dl = (lams[min(il + 1, len(lams) - 1)] - lams[max(il - 1, 0)]) / 2 or 0.05
        dw = (ws[min(iw + 1, len(ws) - 1)] - ws[max(iw - 1, 0)]) / 2
        lams = lams[il] + dl * np.linspace(-1, 1, 11)
        ws = ws[iw] + dw * np.linspace(-1, 1, 41)
        sse = _damped_cos_grid(tau, x, lams, ws)
        il, iw = np.unravel_index(np.argmin(sse), sse.shape)
    period = 2 * math.pi / abs(float(ws[iw]))
    n_per = float((tt[-1] - tt[0]) / period)
    if n_per < 1.5:
        raise _Fail("fewer than 1.5 periods observed")
    return {"period_s": float(period)}, {"n_periods": n_per, "damping_per_s": float(lams[il])}


# -------------------------------------------------------------------------------------------------------- collision
def collision(t, u1, u2, d2_px, scale, fps=FPS, W=12, excl=2, pre="linear", W_pre=None, kc=None, rest=None, min_pre=MIN_PTS, min_post=MIN_PTS, kc_range=None):
    """struck_speed_ratio (ruler-free), approach_speed_mps. Definition = fits.py fit_collision L327-372.
    Default (pre="linear", W_pre=None, kc=None, rest=None, min_pre=min_post=5): rest = median of u2 over the first 8 clicked frames of the struck
    ball; kc = first clicked frame where |u2 - rest| > 0.15 x d2 (struck ball's pixel diameter); pre window = the W=12 frames ending excl=2
    frames before kc, post window = the W frames starting excl frames after kc (counts in frames at 16 fps, converted for other rates); >= 5
    clicks in each. Straight lines (least squares) u1(t) over pre and u2(t) over post; ratio = slope2 / slope1; approach speed = |slope1| x
    scale. Only u of the windows around kc is used, so a track that continues into a later ballistic arc (C3 collision_projectile) does not
    enter: the arc is outside both windows or only bends v, not u. Differs: nothing.
    pre="quad", W_pre=6 (pendulum_collision, fits.py FITS["pendulum_collision"] = fit_collision(pre="quad", W_pre=6)): the pre window is the
    W_pre frames ending excl before kc (kc - excl - W_pre .. kc - excl - 1); the incoming ball is fitted with a parabola over it and its speed
    is the parabola's derivative at the contact time tc = (rest - intercept2) / slope2 (the time the straight post-contact line of the struck
    ball crosses its rest position; kc time if slope2 = 0), i.e. the bob's speed at the bottom of the swing, not the mean over the window.
    kc / rest / min_pre / min_post (sparse human protocol, EXP-094; not in fits.py): kc = the annotator's contact frame (skips the
    displacement rule), rest = the struck ball's clicked rest position (skips the first-8 median), minimum clicks per window (3 parabola
    points / 3 line points). kc_range = (lo, hi): with rest given and kc not given, kc is detected as in fits.py (first clicked frame where
    |u2 - rest| > 0.15 x d2) from the clicked struck-ball frames only, and a kc outside [lo, hi] is unreadable. With rest or kc given the
    'object lost' rule (>= 10 clicks) is not applied; the windows' counts decide."""
    W, excl, n_rest = _nfr(W, fps), _nfr(excl, fps), _nfr(8, fps)
    Wp = W if W_pre is None else _nfr(W_pre, fps)
    ok2 = np.flatnonzero(np.isfinite(u2))
    if kc is None:
        if rest is None and (len(ok2) < 2 * MIN_PTS or np.isfinite(u1).sum() < 2 * MIN_PTS):
            raise _Fail("object lost: fewer than 10 clicked centres")
        if not d2_px or d2_px <= 0:
            raise _Fail("struck-ball size unknown")
    rest_v = float(np.median(u2[ok2[:n_rest]])) if (rest is None and len(ok2)) else (None if rest is None else float(rest))
    if kc is None:
        moved = ok2[np.abs(u2[ok2] - rest_v) > MOVED_FRAC * d2_px]
        if len(moved) == 0:
            raise _Fail("no collision detected")
        kc = int(moved[0])
        if kc_range is not None and not (kc_range[0] <= kc <= kc_range[1]):
            raise _Fail(f"struck ball first displaced at frame {kc}, outside the clicked range {list(kc_range)}")
    else:
        kc = int(kc)
        if rest_v is None or not np.isfinite(rest_v):
            raise _Fail("struck-ball rest position not clicked")
    n = len(t)
    pre_k = [k for k in range(kc - excl - Wp, kc - excl) if 0 <= k < n and np.isfinite(u1[k])]
    post = [k for k in range(kc + excl, kc + excl + W) if k < n and np.isfinite(u2[k])]
    if len(pre_k) < min_pre or len(post) < min_post:
        raise _Fail("too few clicks before/after collision")
    s2, i2 = _line(t[post], u2[post])
    if pre == "quad":
        a2, b2, _ = _quad(t[pre_k], u1[pre_k])
        tc_ = (rest_v - i2) / s2 if s2 != 0 else t[kc]
        s1 = 2 * a2 * tc_ + b2
    else:
        s1, _ = _line(t[pre_k], u1[pre_k])
    if s1 == 0:
        raise _Fail("incoming ball not moving")
    sec = {"collision_t_s": float((rest_v - i2) / s2) if s2 != 0 else float("nan"), "kc": kc,
           "window_frames": [pre_k[0], post[-1]]}
    return {"struck_speed_ratio": float(s2 / s1), "approach_speed_mps": float(abs(s1) * scale)}, sec


# ------------------------------------------------------------------------------------------------------- dispatcher
def _as_fps(frames_fps):
    if isinstance(frames_fps, (tuple, list)):
        return int(frames_fps[0]), float(frames_fps[1])
    return None, float(frames_fps)


def quantities(phenomenon, tracks, frames_fps, diam_px, diameter_m, contact_frame=None, rest_u=None, min_pts=None, kc_range=None):
    """All primary quantities of one clip from human clicks.
    phenomenon: freefall | projectile | bounce | pendulum | collision | projectile_bounce (as bounce) | collision_projectile
    (collision part only, basic fit); other composites / event chains are not defined for the human ruler.
    tracks: {object_id: (T, 2) [u_px, v_px], v up-positive, NaN = no click}; frames_fps: (T, fps) or just fps;
    diam_px: {object_id: px} (a list of clicked diameters is reduced with `ruler_px`); diameter_m: {object_id: m} or one float.
    Returns {"quantities": {name: float|None}, "q_status": {name: 'ok' | 'human_unmeasurable: <reason>'}, "secondary": {...},
    "scale_m_per_px": float|None, "diam_px": {...}}; the keys are consts.PRIMARY[phenomenon]. A missing or non-positive
    ruler for any of the phenomenon's objects makes every quantity unmeasurable (annotation protocol, human_fit.py L82-86).
    pendulum_collision (roles ball1 = incoming bob, ball2 = struck ball; PRIMARY struck_speed_ratio, approach_speed_mps): `collision` with
    pre="quad", W_pre=6. Optional contact_frame / rest_u / min_pts=(min_pre, min_post) / kc_range=(lo, hi) are the sparse-click protocol of EXP-094 (see
    `collision`); without them the definition is fits.py's on dense tracks."""
    base = ALIAS.get(phenomenon, phenomenon)
    names = PRIMARY.get(phenomenon, [])
    out = {"quantities": {n: None for n in names}, "q_status": {}, "secondary": {}, "scale_m_per_px": None, "diam_px": {}}

    def fail(why):
        out["q_status"] = {n: f"human_unmeasurable: {why}" for n in names}
        return out

    if base not in ROLES:
        return fail(f"no human readout defined for phenomenon {phenomenon!r}")
    _, fps = _as_fps(frames_fps)
    roles = ROLES[base]
    try:
        trk = {}
        for r in roles:
            a = np.asarray(tracks[r], float)
            if a.ndim != 2 or a.shape[1] != 2:
                return fail(f"track of {r} is not (T, 2)")
            trk[r] = a
    except (KeyError, TypeError, ValueError):
        return fail(f"missing track for one of {list(roles)}")
    dpx = {r: (ruler_px(diam_px.get(r)) if isinstance(diam_px.get(r), (list, tuple, np.ndarray)) else diam_px.get(r))
           for r in roles} if isinstance(diam_px, dict) else {}
    dm = diameter_m if isinstance(diameter_m, dict) else {r: diameter_m for r in roles}
    bad = [r for r in roles if not (dpx.get(r) and dpx[r] > 0 and dm.get(r) and dm[r] > 0)]
    if bad:
        return fail(f"missing or non-positive ruler for {bad}")
    out["diam_px"] = {r: float(dpx[r]) for r in roles}
    scale = float(np.mean([dm[r] / dpx[r] for r in roles]))
    out["scale_m_per_px"] = scale
    n = min(len(a) for a in trk.values())
    t = np.arange(n) / fps
    trk = {r: a[:n] for r, a in trk.items()}
    try:
        if base == "freefall":
            q, sec = freefall(t, trk["ball1"][:, 1], scale)
        elif base == "projectile":
            q, sec = projectile(t, trk["ball1"][:, 0], trk["ball1"][:, 1], scale)
        elif base == "bounce":
            q, sec = bounce(t, trk["ball1"][:, 1])
        elif base == "pendulum":
            q, sec = pendulum(t, trk["bob"][:, 0])
        elif base == "pendulum_collision":
            mp = {} if min_pts is None else {"min_pre": int(min_pts[0]), "min_post": int(min_pts[1])}
            q, sec = collision(t, trk["ball1"][:, 0], trk["ball2"][:, 0], dpx["ball2"], scale, fps=fps, pre="quad", W_pre=6,
                               kc=contact_frame, rest=rest_u, kc_range=kc_range, **mp)
        else:
            q, sec = collision(t, trk["ball1"][:, 0], trk["ball2"][:, 0], dpx["ball2"], scale, fps=fps)
    except _Fail as e:
        return fail(str(e))
    except Exception as e:                       # never raise on odd data; the validator counts these and expects 0
        return fail(f"internal {type(e).__name__}: {e}")
    out["secondary"] = sec
    for k in names:
        v = q.get(k)
        ok = v is not None and np.isfinite(v)
        out["quantities"][k] = float(v) if ok else None
        out["q_status"][k] = "ok" if ok else f"human_unmeasurable: {k} not produced"
    return out
