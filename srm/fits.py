"""Per-phenomenon fits (PLAN §3.4). One implementation shared by T-sim (on simulated states) and T-measure
(on tracked centroids), so "sim value" and "measured value" use the same definition (PLAN §1.2).

Input convention: t (n,) seconds; tracks {role: (n, 2) array [u, v]} with u = horizontal image axis, v = vertical
(up positive), NaN where the object is not observed; `scale` = metres per unit of u/v (1.0 for sim in metres,
ruler-derived m/px for measurement); `diam` {role: diameter in the same units as u/v}.
Every fit returns {"quantities": {name: value}, "secondary": {...}, "r2": float, "status": "ok"|"unmeasurable",
"reason": str, "events": [...]}. Time quantities use roots of the fitted curves (sub-frame).

Frame rate (EXP-009, D-093/D-094): `t` carries the time axis (k / fps). Every window or offset written below in FRAMES
is defined at the 16 fps reference rate (consts.FPS) and converted with nfr() to the same time span at `fps`, so the
quantity definitions (e.g. fit_collision's 12-frame windows that the hidden references use) stay the same in seconds.
fps == consts.FPS (the default) leaves every count and every expression exactly as before. Point-count minimums
(MIN_PTS, "< 4 samples" etc.) are fit-stability floors, not time spans, and are not converted.
"""
import math

import numpy as np

from .consts import FPS

MIN_PTS = 5


def nfr(n, fps=FPS):
    """n frames at the 16 fps reference rate -> the same time span in frames at `fps`, rounded half up (Python's
    round() is half-to-even), at least 1 for n >= 1. Identity (the same int object) at fps == FPS."""
    if fps == FPS or n == 0:
        return n
    return max(1, int(math.floor(n * fps / FPS + 0.5)))


def _fit(t, y, deg):
    c = np.polyfit(t, y, deg)
    res = y - np.polyval(c, t)
    ss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(res ** 2)) / ss if ss > 0 else 1.0
    return c, r2


def _bad(reason, **kw):
    out = {"quantities": {}, "secondary": {}, "r2": 0.0, "status": "unmeasurable", "reason": reason, "events": []}
    out.update(kw)
    return out


def _valid(a):
    return ~np.isnan(a)


def _vertex(c):
    a, b, cc = c
    tv = -b / (2 * a)
    return tv, float(np.polyval(c, tv))


def _roots_at(c, level):
    a, b, cc = c
    disc = b * b - 4 * a * (cc - level)
    if disc < 0:
        return None
    s = np.sqrt(disc)
    r = sorted([(-b - s) / (2 * a), (-b + s) / (2 * a)])
    return r


def fit_freefall(t, tracks, scale=1.0, diam=None, role="ball1", fps=FPS):
    uv = tracks[role]
    v = uv[:, 1]
    ok = _valid(v)
    if ok.sum() < MIN_PTS:
        return _bad("object lost")
    vmin, vmax = np.nanmin(v), np.nanmax(v)
    if vmax - vmin <= 0:
        return _bad("no vertical motion")
    tol = 0.02 * (vmax - vmin)
    idx = np.where(ok)[0]
    mins = _local_minima(v, idx, 0.05 * (vmax - vmin))
    kl = mins[0] if mins else next(k for k in idx if v[k] <= vmin + tol)   # landing = first contact minimum
    i_rel = idx[idx <= kl][np.argmax(v[idx[idx <= kl]])]      # release = highest point before landing
    sel = [k for k in idx if i_rel <= k < kl]
    if len(sel) < MIN_PTS:
        return _bad("too few frames before landing")
    c, r2 = _fit(np.asarray(t)[sel], v[sel], 2)
    g = -2 * c[0] * scale
    roots = _roots_at(c, vmin)
    t_land = roots[1] if roots else float("nan")
    return {"quantities": {"g_eff": float(g)}, "secondary": {"landing_time_s": float(t_land)}, "r2": r2,
            "status": "ok", "reason": "", "events": [{"type": "landing", "t": float(t_land)}],
            "window": [int(sel[0]), int(sel[-1])]}


def fit_projectile(t, tracks, scale=1.0, diam=None, role="ball1", fps=FPS):
    t = np.asarray(t)
    uv = tracks[role]
    u, v = uv[:, 0], uv[:, 1]
    ok = _valid(u) & _valid(v)
    idx = np.where(ok)[0]
    if len(idx) < MIN_PTS:
        return _bad("object lost")
    i0 = idx[0]
    v0 = v[i0]
    ka = idx[np.argmax(v[idx])]
    rise = v[ka] - v0
    if rise <= 0:
        return _bad("no rise after launch")
    after = [k for k in idx if k > ka and v[k] <= v0 + 0.02 * rise]
    if not after:
        return _bad("no landing observed")
    kl = after[0]
    sel = [k for k in idx if i0 <= k < kl]
    if len(sel) < MIN_PTS:
        return _bad("too few in-flight frames")
    cv, r2v = _fit(t[sel], v[sel], 2)
    cu, r2u = _fit(t[sel], u[sel], 1)
    if cv[0] >= 0:
        return _bad("trajectory not parabolic")
    v_launch = float(np.polyval(cv, t[i0]))
    roots = _roots_at(cv, v_launch)
    if roots is None:
        return _bad("no return to launch height")
    ta, tb = roots
    T_f = tb - ta
    tv, vv = _vertex(cv)
    H = vv - v_launch
    R = abs(cu[0]) * T_f
    if R <= 0:
        return _bad("no horizontal motion")
    return {"quantities": {"peak_height_over_range": float(H / R), "flight_time_s": float(T_f)},
            "secondary": {"g_eff": float(-2 * cv[0] * scale), "range_m": float(R * scale), "peak_m": float(H * scale)},
            "r2": float(min(r2v, r2u if np.isfinite(r2u) else 1.0)), "status": "ok", "reason": "",
            "events": [{"type": "launch", "t": float(ta)}, {"type": "landing", "t": float(tb)}],
            "window": [int(sel[0]), int(sel[-1])]}


def _local_minima(v, idx, prom):
    """strict local minima of v over valid frames whose rise on BOTH sides (to the neighbouring maxima) is >= prom.
    Robust to tracking jitter; the first sample near a contact can sit well above floor level at high speed."""
    vv = v[idx]
    cand = [j for j in range(1, len(idx) - 1) if vv[j] < vv[j - 1] and vv[j] <= vv[j + 1]]
    out = []
    for c, j in enumerate(cand):
        lo = cand[c - 1] if c > 0 else 0
        hi = cand[c + 1] if c + 1 < len(cand) else len(idx) - 1
        if vv[lo:j + 1].max() - vv[j] >= prom and vv[j:hi + 1].max() - vv[j] >= prom:
            out.append(idx[j])
    return out


def fit_bounce(t, tracks, scale=1.0, diam=None, role="ball1", fps=FPS):
    t = np.asarray(t)
    v = tracks[role][:, 1]
    ok = _valid(v)
    idx = np.where(ok)[0]
    if len(idx) < 3 * MIN_PTS:
        return _bad("object lost")
    rng = np.nanmax(v) - np.nanmin(v)
    if rng <= 0:
        return _bad("no vertical motion")
    mins = _local_minima(v, idx, 0.05 * rng)
    if len(mins) < 2:
        return _bad("fewer than 2 ground contacts detected")
    c1, c2 = mins[0], mins[1]
    # segment 2 ends at the next strict local minimum (third contact), prominent or not
    later = [idx[j] for j in range(1, len(idx) - 1) if idx[j] > c2 and v[idx[j]] < v[idx[j - 1]] and v[idx[j]] <= v[idx[j + 1]]]
    c3 = later[0] if later else idx[-1] + 1
    i_rel = idx[idx < c1][np.argmax(v[idx[idx < c1]])] if np.any(idx < c1) else idx[0]
    segs = [[k for k in idx if i_rel <= k < c1], [k for k in idx if c1 < k < c2], [k for k in idx if c2 < k < c3]]
    if min(len(s) for s in segs) < 4:
        return _bad("rebound segment too short to fit")
    fits = [_fit(t[s], v[s], 2) for s in segs]
    cs = [f[0] for f in fits]
    r2 = min(f[1] for f in fits)
    if any(c[0] >= 0 for c in cs):
        return _bad("segment not parabolic")

    def meet(ca, cb, near):
        d = ca - cb
        rr = np.roots(d) if abs(d[0]) > 1e-12 else np.array([-d[2] / d[1]])
        rr = rr[np.isreal(rr)].real
        if len(rr) == 0:
            return None
        tc = rr[np.argmin(abs(rr - near))]
        return float(tc), float(np.polyval(ca, tc))

    m1, m2 = meet(cs[0], cs[1], t[c1]), meet(cs[1], cs[2], t[c2])
    if m1 is None or m2 is None:
        return _bad("contact time not resolved")
    zc = 0.5 * (m1[1] + m2[1])
    tv0, vv0 = _vertex(cs[0])
    # 2 and 1 frames at the 16 fps reference rate, kept in seconds at any fps (time-equivalent, like nfr)
    v_rel = vv0 if tv0 >= t[i_rel] - 2.0 / FPS else float(np.polyval(cs[0], t[i_rel]))
    tv1, vv1 = _vertex(cs[1])
    tv2, vv2 = _vertex(cs[2])
    seg2_end = t[segs[2][-1]]
    if tv2 > seg2_end + 1.0 / FPS:
        return _bad("second rebound apex not observed")
    h0, h1, h2 = v_rel - zc, vv1 - zc, vv2 - zc
    if min(h0, h1, h2) <= 0:
        return _bad("non-positive rebound height")
    r = 0.5 * (h1 / h0 + h2 / h1)
    roots = _roots_at(cs[1], zc)
    if roots is None:
        return _bad("rebound does not return to contact height")
    dt1 = roots[1] - roots[0]
    return {"quantities": {"bounce_height_ratio": float(r), "rebound_interval_s": float(dt1)},
            "secondary": {"e1": float(np.sqrt(h1 / h0)), "e2": float(np.sqrt(h2 / h1)),
                          "g_eff": float(-2 * np.mean([c[0] for c in cs]) * scale), "h0_m": float(h0 * scale)},
            "r2": float(r2), "status": "ok", "reason": "",
            "events": [{"type": "contact", "t": m1[0]}, {"type": "contact", "t": m2[0]}],
            "window": [int(segs[0][0]), int(segs[2][-1])]}


PEND_P05 = None     # m0.1.5p (D-208 add. 3 A): dict from the cfg thresh "pend_p05"; None = m0.1.4 behaviour (set by measure.load_cfg)


def _pend_p05_fit(tt, u, v, ok, diam, p05):
    """m0.1.5p, only reached where m0.1.4 would answer "fewer than 1.5 periods observed": clips whose visible arc is 0.5-1.5 periods.
    Pivot and radius from a Kasa circle fit of the bob path (u, v), angle theta_i = atan2(u_i - cx, |cy - v_i|) from the downward vertical, then
    theta(t) = a cos(w t) + b sin(w t) (= theta0 cos(w t + phi)) with w on a grid of periods T in [D / max_periods, D / min_periods] (D = visible duration), the best grid point refined by least squares.
    Guards (any failure keeps the m0.1.4 answer): visible >= min_periods; amplitude of u >= min_amp_diam bob diameters; circle fit radius >= min_radius_diam diameters;
    the periods whose residual is within `ambig` of the best one span at most `max_ambig_frac` of the period (identifiability)."""
    fin = np.isfinite(u) & np.isfinite(v)
    tt, u, v, ok = tt[fin], u[fin], v[fin], np.ones(int(fin.sum()), bool)
    if len(tt) < 2:
        return None
    D = float(tt[-1] - tt[0])
    dpx = float(np.max(list(diam.values()))) if isinstance(diam, dict) and diam else (float(diam) if diam else None)
    if D <= 0 or len(tt) < p05.get("min_pts", 12):
        return None
    amp = float((np.nanmax(u[ok]) - np.nanmin(u[ok])) / 2)
    if dpx and amp < p05["min_amp_diam"] * dpx:
        return None
    A = np.c_[2 * u[ok], 2 * v[ok], np.ones(ok.sum())]
    bb = u[ok] ** 2 + v[ok] ** 2
    cx, cy, cc = np.linalg.lstsq(A, bb, rcond=None)[0]
    R = float(np.sqrt(max(cc + cx ** 2 + cy ** 2, 0.0)))
    if not np.isfinite(R) or (dpx and R < p05["min_radius_diam"] * dpx) or not (np.all(v[ok] < cy) or np.all(v[ok] > cy)):
        return None       # the bob stays on one side of the pivot (below it, whichever way v points)
    th = np.arctan2(u[ok] - cx, np.abs(cy - v[ok]))
    t = tt - tt[0]
    Ts = np.linspace(D / p05["max_periods"], D / p05["min_periods"], int(p05.get("grid", 400)))
    res = np.empty(len(Ts)); sol = []
    for i, T in enumerate(Ts):
        w = 2 * np.pi / T
        M = np.c_[np.cos(w * t), np.sin(w * t)]
        c, r, *_ = np.linalg.lstsq(M, th, rcond=None)
        res[i] = float(np.sum((M @ c - th) ** 2)); sol.append(c)
    k = int(np.argmin(res))
    if k == 0 or k == len(Ts) - 1:      # minimum on the edge of the allowed range: not identified
        return None
    near = Ts[res <= res[k] * (1.0 + p05["ambig"])]
    if (near.max() - near.min()) > p05["max_ambig_frac"] * Ts[k]:
        return None
    from scipy.optimize import minimize_scalar
    f = lambda T: float(np.sum((np.c_[np.cos(2 * np.pi / T * t), np.sin(2 * np.pi / T * t)] @ np.linalg.lstsq(np.c_[np.cos(2 * np.pi / T * t), np.sin(2 * np.pi / T * t)], th, rcond=None)[0] - th) ** 2))  # noqa: E731
    best = minimize_scalar(f, bounds=(Ts[k - 1], Ts[k + 1]), method="bounded")
    T = float(best.x); ssres = float(best.fun); sst = float(np.sum((th - th.mean()) ** 2))
    r2 = 1.0 - ssres / sst if sst > 0 else 0.0
    return {"period": T, "r2": r2, "n_periods": D / T, "radius_px": R, "theta0_rad": float(np.hypot(*np.linalg.lstsq(np.c_[np.cos(2 * np.pi / T * t), np.sin(2 * np.pi / T * t)], th, rcond=None)[0])),
            "period_range_s": [float(near.min()), float(near.max())]}


def _pend_bad_or_p05(reason, tt, u, v, ok, diam, idx):
    """m0.1.4 answer _bad(reason) unless the m0.1.5p switch is on and the arc-based fit applies (then the same result structure with secondary.p05 = True)."""
    if PEND_P05:
        r = _pend_p05_fit(tt, u, v, ok, diam, PEND_P05)
        if r is not None:
            return {"quantities": {"period_s": r["period"]}, "secondary": {"n_periods": r["n_periods"], "p05": True, "p05_radius_px": r["radius_px"], "p05_theta0_rad": r["theta0_rad"],
                                                                         "p05_period_range_s": r["period_range_s"]},
                    "r2": r["r2"], "status": "ok", "reason": "", "events": [], "window": [int(idx[0]), int(idx[-1])]}
    return _bad(reason)


def fit_pendulum(t, tracks, scale=1.0, diam=None, role="bob", fps=FPS):
    from scipy.optimize import curve_fit
    t = np.asarray(t)
    uv = tracks[role]
    u, v = uv[:, 0], uv[:, 1]
    ok = _valid(u)
    idx = np.where(ok)[0]
    if len(idx) < 3 * MIN_PTS:
        return _bad("object lost")
    tt, x = t[idx], u[idx]
    x0 = x - x.mean()
    # initial frequency from zero crossings
    sgn = np.sign(x0)
    zc = [tt[i] - x0[i] * (tt[i + 1] - tt[i]) / (x0[i + 1] - x0[i]) for i in range(len(x0) - 1) if sgn[i] * sgn[i + 1] < 0]
    if len(zc) < 3:
        return _pend_bad_or_p05("fewer than 1.5 periods observed", tt, u[idx], v[idx], np.ones(len(idx), bool), diam, idx)
    T0 = 2 * np.mean(np.diff(zc))

    def f(tq, A, lam, w, ph, c):
        return A * np.exp(-lam * tq) * np.cos(w * tq + ph) + c
    A0 = (x.max() - x.min()) / 2
    try:
        p, _ = curve_fit(f, tt, x, p0=[A0, 0.0, 2 * np.pi / T0, 0.0, x.mean()], maxfev=20000)
        # phase-free restart in case the first guess locked to a wrong phase
        best = p
        for ph in (np.pi / 2, np.pi, -np.pi / 2):
            try:
                q, _ = curve_fit(f, tt, x, p0=[A0, 0.0, 2 * np.pi / T0, ph, x.mean()], maxfev=20000)
                if np.sum((f(tt, *q) - x) ** 2) < np.sum((f(tt, *best) - x) ** 2):
                    best = q
            except RuntimeError:
                pass
        p = best
    except RuntimeError:
        return _bad("sinusoid fit failed")
    res = x - f(tt, *p)
    r2 = 1 - np.sum(res ** 2) / np.sum(x0 ** 2)
    period = 2 * np.pi / abs(p[2])
    n_periods = (tt[-1] - tt[0]) / period
    if n_periods < 1.5:
        return _pend_bad_or_p05("fewer than 1.5 periods observed", tt, u[idx], v[idx], np.ones(len(idx), bool), diam, idx)
    sec = {"n_periods": float(n_periods), "damping_per_s": float(p[1])}
    okv = ok & _valid(v)
    if okv.sum() >= MIN_PTS:   # Kasa circle fit -> pendulum length (secondary; ill-conditioned for small arcs)
        A = np.c_[2 * u[okv], 2 * v[okv], np.ones(okv.sum())]
        bb = u[okv] ** 2 + v[okv] ** 2
        cx, cy, cc = np.linalg.lstsq(A, bb, rcond=None)[0]
        sec["length_m"] = float(np.sqrt(cc + cx ** 2 + cy ** 2) * scale)
    return {"quantities": {"period_s": float(period)}, "secondary": sec, "r2": float(r2), "status": "ok",
            "reason": "", "events": [], "window": [int(idx[0]), int(idx[-1])]}


def fit_collision(t, tracks, scale=1.0, diam=None, roles=("ball1", "ball2"), W=12, excl=2, pre="linear", W_pre=None,
                  fps=FPS):
    """W, excl, W_pre and the 8 rest frames are frames at 16 fps (converted with nfr)."""
    t = np.asarray(t)
    W, excl, W_pre = nfr(W, fps), nfr(excl, fps), (None if W_pre is None else nfr(W_pre, fps))
    a, b = roles
    u1, u2 = tracks[a][:, 0], tracks[b][:, 0]
    ok2 = np.where(_valid(u2))[0]
    if len(ok2) < 2 * MIN_PTS or _valid(u1).sum() < 2 * MIN_PTS:
        return _bad("object lost")
    d2 = (diam or {}).get(b)
    if d2 is None:
        return _bad("struck-ball size unknown")
    n_rest = nfr(8, fps)
    rest = np.median(u2[ok2[:n_rest]])
    moved = [k for k in ok2 if abs(u2[k] - rest) > 0.15 * d2]
    if not moved:
        return _bad("no collision detected")
    kc = moved[0]                       # first frame with the struck ball visibly displaced
    mode, Wp = pre, (W_pre or W)
    pre = [k for k in range(kc - 1 - excl - Wp + 1, kc - excl) if k >= 0 and _valid(u1[k])]
    post = [k for k in range(kc + excl, kc + excl + W) if k < len(t) and _valid(u2[k])]
    if len(pre) < MIN_PTS or len(post) < MIN_PTS:
        return _bad("too few frames before/after collision")
    c2, r2 = _fit(t[post], u2[post], 1)
    if mode == "quad":       # incoming speed at the collision time (pendulum bob at its lowest point)
        cq, r1 = _fit(t[pre], u1[pre], 2)
        rest_ = np.median(u2[ok2[:n_rest]])
        tc_ = (rest_ - c2[1]) / c2[0] if c2[0] != 0 else t[kc]
        c1 = np.array([2 * cq[0] * tc_ + cq[1], 0.0])
    else:
        c1, r1 = _fit(t[pre], u1[pre], 1)
    post1 = [k for k in range(kc + excl, kc + excl + W) if k < len(t) and _valid(u1[k])]
    sec = {}
    if len(post1) >= MIN_PTS:
        c1p, _ = _fit(t[post1], u1[post1], 1)
        sec["incoming_ratio_after"] = float(c1p[0] / c1[0]) if c1[0] != 0 else float("nan")
    if abs(c1[0]) <= 0:
        return _bad("incoming ball not moving")
    tc = (rest - c2[1]) / c2[0] if c2[0] != 0 else float("nan")
    sec["collision_t_s"] = float(tc)
    # straight-line motion has ~0 variance in residual-free sim; guard R^2 against tiny spans
    r2 = min(r1, r2)
    return {"quantities": {"struck_speed_ratio": float(c2[0] / c1[0]), "approach_speed_mps": float(abs(c1[0]) * scale)},
            "secondary": sec, "r2": float(r2), "status": "ok", "reason": "",
            "events": [{"type": "contact", "t": float(tc)}], "window": [int(pre[0]), int(post[-1])]}


# ------------------------------------------------------------------------------------------- event chains (v0.2.8)
def _rest_and_start(u, ok, thr, n0=8, persist=1):
    """rest position = median of the first n0 valid samples; start = first valid frame displaced by > thr that stays
    displaced over the next persist - 1 valid frames too (persist = 1: the first displaced frame)."""
    rest = float(np.median(u[ok[:n0]]))
    far = np.abs(u[ok] - rest) > thr
    moved = [ok[i] for i in range(len(ok) - persist + 1) if far[i:i + persist].all()]
    return rest, (moved[0] if moved else None)


def _premotion(u, ok, k, rest, n=8):
    """median |displacement from rest| over the n valid frames before frame k (D-040 per-pair rest check)."""
    pre = [j for j in ok if k - n <= j < k]
    return float(np.median(np.abs(u[pre] - rest))) if pre else float("nan")


RAMP_BOX_THR_FRAC = 0.03      # E1: the box has started once it is > 3 % of the ball diameter from rest
CHAIN_THR_FRAC = 0.15         # E2: a struck ball has started once it is > 15 % of its diameter from rest
# m0.2 (EXP-005 tuning pool): a start must hold for 2 consecutive valid frames. A one-frame mask flicker of the box
# (0.81 px vs a 0.77 px threshold at frame 1, E1-chaintrain-0011) was taken as the hit. On simulated states (no noise,
# monotone motion after the hit) the start frame is the same as with 1 (checked on chain-v1 train + dev references).
CHAIN_START_PERSIST = 2
# m0.2 (D-124 (2)): E1 'box still moving' if the box moves > 8 % of the ball diameter over the last n_stop frames (was the
# 3 % start threshold). On the tuning pool the largest measured creep of a stopped box was 0.065 x diameter (the ball rolls
# back and partly hides the box); simulated boxes creep <= 3.6 mm. Cost: less sensitive to a box still sliding slowly.
RAMP_BOX_STOP_FRAC = 0.08


def fit_ramp_box(t, tracks, scale=1.0, diam=None, roles=("ball1", "box1"), W=10, excl=2, thr_frac=RAMP_BOX_THR_FRAC,
                 n_stop=8, fps=FPS, stop_frac=RAMP_BOX_STOP_FRAC):
    """E1 ramp -> roll -> box (EXP-005). The box rests until the ball hits it, then slides and stops by friction.
    t_hit = sub-frame time (from t = 0) at which the box leaves its rest position: root of a quadratic fitted to the
    box's first W moving frames. d_box = (rest position after stopping, median of the last n_stop frames) - (rest
    position before). Unmeasurable if the box still moves (> stop_frac x ball diameter) over the last n_stop frames. Secondary: v1 (ball speed just
    before the hit, linear fit), vbox_over_v1."""
    t = np.asarray(t)
    W, excl, n_stop, n8, w_pre = nfr(W, fps), nfr(excl, fps), nfr(n_stop, fps), nfr(8, fps), nfr(6, fps)
    a, b = roles
    ub, ua = tracks[b][:, 0], tracks[a][:, 0]
    okb = np.where(_valid(ub))[0]
    if len(okb) < 2 * MIN_PTS:
        return _bad("object lost")
    db = (diam or {}).get(a)
    if not db:
        return _bad("ball size unknown")
    thr = thr_frac * db
    rest, kc = _rest_and_start(ub, okb, thr, n0=n8, persist=CHAIN_START_PERSIST)
    if kc is None:
        return _bad("no collision detected")
    tail = okb[-n_stop:]
    if len(tail) < n_stop // 2 or abs(ub[tail[-1]] - ub[tail[0]]) > stop_frac * db:
        return _bad("box still moving")
    stop = float(np.median(ub[tail]))
    mov = [k for k in okb if kc <= k < kc + W and abs(ub[k] - stop) > thr]
    if len(mov) < 3:
        return _bad("too few moving frames of the box")
    # include the last rest frame so the quadratic is anchored at the start of the motion
    c, r2 = _fit(t[mov], ub[mov], 2 if len(mov) >= 4 else 1)
    if len(c) == 3:
        rts = _roots_at(c, rest)
        if rts is None:
            return _bad("box motion fit has no start time")
        tc = min(rts, key=lambda x: abs(x - t[kc]))
        v0 = float(2 * c[0] * tc + c[1])
    else:
        tc = (rest - c[1]) / c[0] if c[0] != 0 else float("nan")
        v0 = float(c[0])
    sec = {"box_rest_before": rest, "box_rest_after": stop, "box_premotion": _premotion(ub, okb, kc, rest, n=n8)}
    oka = np.where(_valid(ua))[0]
    pre = [k for k in oka if kc - 1 - excl - w_pre < k < kc - excl]
    if len(pre) >= 3:
        c1, _ = _fit(t[pre], ua[pre], 1)
        sec["v1_mps"] = float(abs(c1[0]) * scale)
        sec["vbox_over_v1"] = float(v0 / c1[0]) if c1[0] != 0 else float("nan")
    return {"quantities": {"t_hit_s": float(tc), "d_box_m": float(abs(stop - rest) * scale)},
            "secondary": sec, "r2": float(r2), "status": "ok", "reason": "",
            "events": [{"type": "contact", "pair": [a, b], "t": float(tc)}], "window": [0, int(t.shape[0] - 1)]}


def fit_ball_chain(t, tracks, scale=1.0, diam=None, roles=("ball1", "ball2", "ball3"), W=10, excl=2,
                   thr_frac=CHAIN_THR_FRAC, fps=FPS):
    """E2 three-ball chain (EXP-005): ball1 hits resting ball2, which then hits resting ball3. Each contact is detected
    per pair (the struck ball leaves its rest position by > thr_frac x its diameter); sub-frame contact times from the
    struck ball's post-contact linear fit (as fit_collision). v3_over_v1 = ball3's speed after the 2nd contact / ball1's
    speed before the 1st; dt12 = t_c2 - t_c1. Secondary: v1, v2_over_v1, the struck balls' pre-contact motion."""
    t = np.asarray(t)
    W, excl, n8 = nfr(W, fps), nfr(excl, fps), nfr(8, fps)
    r1, r2_, r3 = roles
    u1, u2, u3 = (tracks[r][:, 0] for r in roles)
    ok1, ok2, ok3 = (np.where(_valid(u))[0] for u in (u1, u2, u3))
    if min(len(ok1), len(ok2), len(ok3)) < 2 * MIN_PTS:
        return _bad("object lost")
    d2, d3 = (diam or {}).get(r2_), (diam or {}).get(r3)
    if not d2 or not d3:
        return _bad("struck-ball size unknown")
    rest2, k1 = _rest_and_start(u2, ok2, thr_frac * d2, n0=n8, persist=CHAIN_START_PERSIST)
    rest3, k2 = _rest_and_start(u3, ok3, thr_frac * d3, n0=n8, persist=CHAIN_START_PERSIST)
    if k1 is None or k2 is None:
        return _bad("contact missing")
    if k2 <= k1:
        return _bad("contacts out of order")
    pre1 = [k for k in ok1 if k1 - 1 - excl - W < k < k1 - excl]
    mid2 = [k for k in ok2 if k1 + excl <= k < min(k1 + excl + W, k2 - excl)]
    post3 = [k for k in ok3 if k2 + excl <= k < k2 + excl + W]
    if len(pre1) < MIN_PTS or len(mid2) < MIN_PTS or len(post3) < MIN_PTS:
        return _bad("too few frames around a contact")
    c1, q1 = _fit(t[pre1], u1[pre1], 1)
    c2, q2 = _fit(t[mid2], u2[mid2], 1)
    c3, q3 = _fit(t[post3], u3[post3], 1)
    if c1[0] == 0 or c2[0] == 0 or c3[0] == 0:
        return _bad("a ball is not moving")
    tc1 = (rest2 - c2[1]) / c2[0]
    tc2 = (rest3 - c3[1]) / c3[0]
    sec = {"v1_mps": float(abs(c1[0]) * scale), "v2_over_v1": float(c2[0] / c1[0]), "t_c1_s": float(tc1),
           "t_c2_s": float(tc2), "ball2_premotion": _premotion(u2, ok2, k1, rest2, n=n8),
           "ball3_premotion": _premotion(u3, ok3, k2, rest3, n=n8)}
    return {"quantities": {"v3_over_v1": float(c3[0] / c1[0]), "dt12_s": float(tc2 - tc1)},
            "secondary": sec, "r2": float(min(q1, q2, q3)), "status": "ok", "reason": "",
            "events": [{"type": "contact", "pair": [r1, r2_], "t": float(tc1)},
                       {"type": "contact", "pair": [r2_, r3], "t": float(tc2)}],
            "window": [int(pre1[0]), int(post3[-1])]}


FITS = {"freefall": fit_freefall, "projectile": fit_projectile, "bounce": fit_bounce,
        "pendulum": fit_pendulum, "collision": fit_collision,
        "projectile_bounce": fit_bounce,
        "pendulum_collision": lambda t, tr, scale=1.0, diam=None, fps=FPS: fit_collision(t, tr, scale, diam, pre="quad",
                                                                                         W_pre=6, fps=fps),
        "collision_projectile": fit_collision,
        "ramp_box": fit_ramp_box, "ball_chain": fit_ball_chain}


def fit(phenomenon, t, tracks, scale=1.0, diam=None, fps=FPS):
    """t must be the clip's time axis k / fps; fps converts the frame-count windows (default: 16 fps, unchanged)."""
    if fps == FPS:
        return FITS[phenomenon](t, tracks, scale=scale, diam=diam)
    return FITS[phenomenon](t, tracks, scale=scale, diam=diam, fps=fps)
