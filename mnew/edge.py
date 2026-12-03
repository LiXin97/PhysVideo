"""Sub-pixel circle localisation from radial edge profiles (EXP-074 m-new detection step).

A ball is a disc in a static side view. Given an approximate centre and radius, cast N rays, locate the silhouette edge
on each ray as the strongest sub-pixel gradient peak in a radius window, then fit a circle to the edge points with
iteratively re-weighted least squares (Tukey weights on the geometric residual). No learned model.

Coordinates: pixel-index coordinates (pixel (i, j) centre at (i, j)). Callers add 0.5 for the continuous convention.
"""
import cv2
import numpy as np

N_RAYS = 64
OUTER_FRAC = 0.5
POL_LO, POL_HI = 0.95, 1.08
_THETA = np.linspace(0.0, 2.0 * np.pi, N_RAYS, endpoint=False).astype(np.float32)
_COS, _SIN = np.cos(_THETA), np.sin(_THETA)


def smooth(gray, sigma=1.0):
    return cv2.GaussianBlur(gray, (0, 0), sigma)


def _profiles(gs, cx, cy, radii):
    xs = (cx + radii[None, :] * _COS[:, None]).astype(np.float32)
    ys = (cy + radii[None, :] * _SIN[:, None]).astype(np.float32)
    return cv2.remap(gs, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), xs, ys


def ray_edges(gs, cx, cy, r0, lo=0.7, hi=1.35, step=0.25, min_contrast=2.0, outer=1.0):
    """Strongest gradient peak per ray inside [lo*r0, hi*r0]. -> dict(px, py, rad, mag, ok[N_RAYS], sign)"""
    radii = np.arange(max(2.0, lo * r0), hi * r0 + step, step, dtype=np.float32)
    if len(radii) < 5:
        radii = np.arange(1.0, 6.0, step, dtype=np.float32)
    P, xs, ys = _profiles(gs, cx, cy, radii)
    inside = (xs >= 1) & (xs <= gs.shape[1] - 2) & (ys >= 1) & (ys <= gs.shape[0] - 2)
    D = np.gradient(P, step, axis=1)
    A = np.abs(D)
    A[~inside] = 0.0
    k0 = np.argmax(A, axis=1)
    rows = np.arange(N_RAYS)
    peak = A[rows, k0]
    # outermost significant local maximum (>= OUTER_FRAC of the ray's strongest): the silhouette, not an inner shading / rim edge
    loc = np.zeros_like(A, bool)
    loc[:, 1:-1] = (A[:, 1:-1] >= A[:, :-2]) & (A[:, 1:-1] > A[:, 2:])
    sig = loc & (A >= outer * peak[:, None])
    k = np.where(sig.any(axis=1), len(radii) - 1 - np.argmax(sig[:, ::-1], axis=1), k0)
    kk = np.clip(k, 1, len(radii) - 2)
    a0, a1, a2 = A[rows, kk - 1], A[rows, kk], A[rows, kk + 1]
    den = a0 - 2.0 * a1 + a2
    off = np.where(np.abs(den) > 1e-6, 0.5 * (a0 - a2) / np.where(np.abs(den) > 1e-6, den, 1.0), 0.0)
    off = np.clip(off, -1.0, 1.0)
    rad = radii[kk] + off * step
    mag = a1
    ok = inside[rows, kk] & (mag >= min_contrast) & (k > 0) & (k < len(radii) - 1)
    sign = np.sign(D[rows, kk])
    return dict(px=cx + rad * _COS, py=cy + rad * _SIN, rad=rad, mag=mag, ok=ok, sign=sign)


def fit_circle(px, py, w=None):
    """Algebraic (Kasa) weighted circle fit -> cx, cy, r."""
    if w is None:
        w = np.ones_like(px)
    W = w / (w.sum() + 1e-12)
    mx, my = (W * px).sum(), (W * py).sum()
    u, v = px - mx, py - my
    Suu, Svv, Suv = (W * u * u).sum(), (W * v * v).sum(), (W * u * v).sum()
    Suuu, Svvv = (W * u ** 3).sum(), (W * v ** 3).sum()
    Suvv, Svuu = (W * u * v * v).sum(), (W * v * u * u).sum()
    A = np.array([[Suu, Suv], [Suv, Svv]])
    b = 0.5 * np.array([Suuu + Suvv, Svvv + Svuu])
    try:
        uc, vc = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    r = np.sqrt(max(uc * uc + vc * vc + Suu + Svv, 0.0))
    return mx + uc, my + vc, r


def refine(gs, cx, cy, r0, lo=0.7, hi=1.35, iters=4, fixed_r=None, exclude=None):
    """Robust circle refinement around (cx, cy, r0).

    exclude: optional list of (ex, ey, er): edge points inside any of these discs are dropped (a touching neighbour).
    -> dict(cx, cy, r, support, coverage, contrast, n) or None. support = fraction of rays whose edge is a residual
    inlier (|res| < 0.12 r0 + 0.5 px); coverage = fraction of 8 angular sectors holding >=1 inlier.
    """
    if not (np.isfinite(cx) and np.isfinite(cy) and 2.0 <= r0 <= 150.0 and 0 <= cx < gs.shape[1] and 0 <= cy < gs.shape[0]):
        return None
    cur = (float(cx), float(cy), float(r0))
    best = None
    for _ in range(iters):
        e = ray_edges(gs, cur[0], cur[1], cur[2], lo=lo, hi=hi)
        ok = e["ok"].copy()
        if exclude:
            for ex, ey, er in exclude:
                ok &= np.hypot(e["px"] - ex, e["py"] - ey) > 0.92 * er
        if ok.sum() < 8:
            return best
        if not (0 <= cur[0] < gs.shape[1] and 0 <= cur[1] < gs.shape[0] and 2.0 <= cur[2] <= 150.0):
            return best
        px, py = e["px"][ok], e["py"][ok]
        w = np.ones(ok.sum())
        c = None
        for _ in range(4):
            if fixed_r is None:
                c = fit_circle(px, py, w)
            else:
                # centre only, radius pinned: shift the Kasa centre so the mean distance matches fixed_r
                c = fit_circle(px, py, w)
                if c is not None:
                    c = (c[0], c[1], fixed_r)
            if c is None:
                return best
            res = np.hypot(px - c[0], py - c[1]) - c[2]
            s = 1.4826 * np.median(np.abs(res - np.median(res))) + 0.25
            u = np.clip(res / (4.685 * s), -1, 1)
            w = (1 - u * u) ** 2
            if w.sum() < 6:
                break
        res = np.hypot(e["px"] - c[0], e["py"] - c[1]) - c[2]
        tol = 0.12 * r0 + 0.5
        inl = ok & (np.abs(res) < tol)
        ang = np.floor(((np.arctan2(e["py"] - c[1], e["px"] - c[0]) + 2 * np.pi) % (2 * np.pi)) / (np.pi / 4)).astype(int) % 8
        cover = len(set(ang[inl].tolist())) / 8.0
        best = dict(cx=c[0], cy=c[1], r=c[2], support=float(inl.sum()) / N_RAYS, coverage=cover,
                    contrast=float(np.median(e["mag"][inl])) if inl.any() else 0.0, n=int(inl.sum()))
        step = np.hypot(c[0] - cur[0], c[1] - cur[1]) + abs(c[2] - cur[2])
        cur = (c[0], c[1], c[2])
        if step < 0.05:
            break
    if best is not None and fixed_r is None and best["support"] >= 0.5:
        best = _polish(gs, best, exclude) or best
    return best


def _polish(gs, b, exclude):
    """Silhouette pass: around the strongest-edge circle, take on every ray the OUTERMOST significant edge peak within
    [POL_LO, POL_HI] x r (a weak true silhouette outside a stronger inner shading / rim edge), then refit robustly."""
    r = b["r"]
    e = ray_edges(gs, b["cx"], b["cy"], r, lo=POL_LO, hi=POL_HI, outer=OUTER_FRAC)
    ok = e["ok"].copy()
    if exclude:
        for ex, ey, er in exclude:
            ok &= np.hypot(e["px"] - ex, e["py"] - ey) > 0.92 * er
    if ok.sum() < 12:
        return None
    px, py = e["px"][ok], e["py"][ok]
    w = np.ones(ok.sum())
    c = None
    for _ in range(4):
        c = fit_circle(px, py, w)
        if c is None:
            return None
        res = np.hypot(px - c[0], py - c[1]) - c[2]
        s = 1.4826 * np.median(np.abs(res - np.median(res))) + 0.25
        u = np.clip(res / (4.685 * s), -1, 1)
        w = (1 - u * u) ** 2
    if abs(c[2] - r) > 0.12 * r or np.hypot(c[0] - b["cx"], c[1] - b["cy"]) > 0.25 * r:
        return None
    out = dict(b)
    out.update(cx=c[0], cy=c[1], r=c[2])
    return out


def refine_center(gs, cx, cy, r_ref, exclude=None, iters=3):
    """Centre-only fit with the radius pinned to the ball's clip-level radius (a rigid ball does not change size). Per ray the
    outermost significant edge peak within [0.9, 1.1] r_ref; Gauss-Newton with Tukey weights on the radial residual.
    -> dict(cx, cy, support, n) or None."""
    c = np.array([float(cx), float(cy)])
    best = None
    for _ in range(iters):
        e = ray_edges(gs, c[0], c[1], r_ref, lo=0.9, hi=1.1, outer=OUTER_FRAC)
        ok = e["ok"].copy()
        if exclude:
            for ex, ey, er in exclude:
                ok &= np.hypot(e["px"] - ex, e["py"] - ey) > 0.92 * er
        if ok.sum() < 10:
            return best
        P = np.stack([e["px"][ok], e["py"][ok]], 1)
        w = np.ones(len(P))
        for _ in range(4):
            d = P - c
            dist = np.hypot(d[:, 0], d[:, 1]) + 1e-9
            res = dist - r_ref
            s_ = 1.4826 * np.median(np.abs(res - np.median(res))) + 0.25
            u = np.clip(res / (4.685 * s_), -1, 1)
            w = (1 - u * u) ** 2
            if w.sum() < 6:
                return best
            J = -(d / dist[:, None])                    # d res / d c
            A = (J * w[:, None]).T @ J + 1e-6 * np.eye(2)
            c = c - np.linalg.solve(A, (J * w[:, None]).T @ res)
        res = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) - r_ref
        inl = np.abs(res) < 0.12 * r_ref + 0.5
        best = dict(cx=float(c[0]), cy=float(c[1]), support=float(inl.sum()) / N_RAYS, n=int(inl.sum()))
    return best


def radial_peak_radius(gs, cx, cy, r0, lo=0.85, hi=1.2, step=0.1):
    """Silhouette radius as the peak of the ANGLE-AVERAGED signed radial derivative around a given centre (integro-differential
    operator). Rays where ball and background have similar tone contribute little by themselves, but the average over the whole
    circle is a single coherent peak at the 50 % point of the edge. -> radius (px) or None."""
    radii = np.arange(lo * r0, hi * r0 + step, step, dtype=np.float32)
    if len(radii) < 9 or not (0 <= cx < gs.shape[1] and 0 <= cy < gs.shape[0]):
        return None
    P, xs, ys = _profiles(gs, cx, cy, radii)
    ok = (xs >= 1) & (xs <= gs.shape[1] - 2) & (ys >= 1) & (ys <= gs.shape[0] - 2)
    if ok.mean() < 0.7:
        return None
    D = np.gradient(P, step, axis=1)
    D[~ok] = 0.0
    k0 = int(np.argmin(np.abs(radii - r0)))
    sg = np.sign(D[:, max(0, k0 - 4):k0 + 5].sum() + 1e-9)       # polarity of the edge at the current radius
    E = np.maximum(sg * D, 0.0).mean(axis=0)
    E = np.convolve(E, np.ones(5) / 5.0, mode="same")
    k = int(np.argmax(E[2:-2])) + 2
    a0, a1, a2 = E[k - 1], E[k], E[k + 1]
    den = a0 - 2 * a1 + a2
    off = 0.5 * (a0 - a2) / den if abs(den) > 1e-9 else 0.0
    return float(radii[k] + np.clip(off, -1, 1) * step)


def _ring_energy(gs, cx, cy, r0, lo, hi, step=0.1, sg=None):
    radii = np.arange(lo * r0, hi * r0 + step, step, dtype=np.float32)
    P, xs, ys = _profiles(gs, cx, cy, radii)
    ok = (xs >= 1) & (xs <= gs.shape[1] - 2) & (ys >= 1) & (ys <= gs.shape[0] - 2)
    if ok.mean() < 0.7:
        return None
    D = np.gradient(P, step, axis=1)
    D[~ok] = 0.0
    if sg is None:
        k0 = int(np.argmin(np.abs(radii - r0)))
        sg = np.sign(D[:, max(0, k0 - 4):k0 + 5].sum() + 1e-9)
    E = np.maximum(sg * D, 0.0).mean(axis=0)
    E = np.convolve(E, np.ones(5) / 5.0, mode="same")
    return radii, E, sg


def daugman_refine(gs, cx, cy, r0, lo=0.9, hi=1.1, reach=2.0):
    """Joint centre + radius by the integro-differential operator: the centre within `reach` px whose angle-averaged signed radial
    derivative has the sharpest peak; the radius is that peak (sub-pixel). An off-centre circle smears the average and reads
    small, so the centre has to be searched together with the radius. -> dict(cx, cy, r, peak) or None."""
    best = None
    c = np.array([float(cx), float(cy)])
    st = 0.5
    sg = None
    def score(x, y):
        nonlocal sg
        e = _ring_energy(gs, x, y, r0, lo, hi, sg=sg)
        if e is None:
            return None
        radii, E, sg = e
        k = int(np.argmax(E[2:-2])) + 2
        a0, a1, a2 = E[k - 1], E[k], E[k + 1]
        den = a0 - 2 * a1 + a2
        off = 0.5 * (a0 - a2) / den if abs(den) > 1e-9 else 0.0
        return float(E[k]), float(radii[k] + np.clip(off, -1, 1) * 0.1)
    cur = score(*c)
    if cur is None:
        return None
    for _ in range(10):
        moved = False
        for dx, dy in ((st, 0), (-st, 0), (0, st), (0, -st), (st, st), (-st, -st), (st, -st), (-st, st)):
            n = c + (dx, dy)
            if np.hypot(*(n - (cx, cy))) > reach:
                continue
            sc = score(*n)
            if sc is not None and sc[0] > cur[0] * 1.0005:
                c, cur, moved = n, sc, True
        if not moved:
            if st <= 0.125:
                break
            st /= 2
    return dict(cx=float(c[0]), cy=float(c[1]), r=cur[1], peak=cur[0])
