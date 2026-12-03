"""EXP-096b (m-o3-v2): ball-centre refinement of the tracked trajectory. Input only the video frames, the tracked centre per frame and the ruler diameter in px
(no program, no simulation, no hidden reference). Per frame: iterated annulus gradient-vote circle centre (edge pixels in an annulus of half-width ann*r around the current
centre vote at distance ~r along their gradient; sub-pixel peak of the smoothed accumulator inside +-shift*r), then the correction (refined - tracked) is blended per axis:
centre = tracked + (wx, wy) * correction (wy < 1: the vote's y is unstable on mirror / glass balls -- see exp/results/EXP-096b/FREEZE.md)."""
import cv2
import numpy as np

P0 = dict(blur=1.2, top=0.4, rad_lo=0.92, rad_hi=1.08, n_rad=5, sig=1.5, shift=0.3, res=0.5, roi=1.8, ann=0.12, n_it=3, wx=1.0, wy=0.3)


def refine_point(gray, c, r, P):
    """gray (H, W) float32; c = (x, y) image px (y down); r radius px -> refined (x, y) or None."""
    H, W = gray.shape
    R = int(np.ceil(P["roi"] * r)); res = P["res"]
    cx, cy = float(c[0]), float(c[1])
    if cx < 2 or cy < 2 or cx > W - 3 or cy > H - 3:
        return None
    x0, y0 = int(round(cx)) - R, int(round(cy)) - R
    g = cv2.GaussianBlur(gray, (0, 0), P["blur"])
    sx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); sy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    GX = np.zeros((2 * R + 1, 2 * R + 1), np.float32); GY = np.zeros_like(GX)          # outside the image: zero gradient, no votes
    ya, yb, xa, xb = max(y0, 1), min(y0 + 2 * R + 1, H - 1), max(x0, 1), min(x0 + 2 * R + 1, W - 1)
    GX[ya - y0:yb - y0, xa - x0:xb - x0] = sx[ya:yb, xa:xb]; GY[ya - y0:yb - y0, xa - x0:xb - x0] = sy[ya:yb, xa:xb]
    MAG = np.hypot(GX, GY); YY, XX = np.mgrid[0:2 * R + 1, 0:2 * R + 1]
    N = int(np.ceil((2 * R + 1) / res))
    for _ in range(int(P["n_it"])):
        d = np.hypot(XX + x0 - cx, YY + y0 - cy); ann = np.abs(d - r) <= P["ann"] * r
        if ann.sum() < 20 or (MAG[ann] > 0).sum() < 20:
            return None
        thr = np.quantile(MAG[ann], 1 - P["top"]); sel = ann & (MAG >= max(thr, 1e-6))
        ys, xs = np.nonzero(sel); m = MAG[sel]; ux = GX[sel] / m; uy = GY[sel] / m
        acc = np.zeros((N, N), np.float32)
        for rr in np.linspace(P["rad_lo"] * r, P["rad_hi"] * r, int(P["n_rad"])):
            for sgn in (1, -1):
                ix = np.round((xs + sgn * rr * ux) / res).astype(int); iy = np.round((ys + sgn * rr * uy) / res).astype(int)
                ok = (ix >= 0) & (ix < N) & (iy >= 0) & (iy < N); np.add.at(acc, (iy[ok], ix[ok]), m[ok])
        acc = cv2.GaussianBlur(acc, (0, 0), P["sig"] / res)
        yy, xx = np.mgrid[0:N, 0:N]; lim = P["shift"] * r / res
        mask = np.hypot(xx - (cx - x0) / res, yy - (cy - y0) / res) <= lim
        a = np.where(mask, acc, -1); k = int(np.argmax(a)); py, px = divmod(k, N)
        if a[py, px] <= 0:
            return None
        dx = dy = 0.0
        if 0 < px < N - 1:
            dd = acc[py, px - 1] - 2 * acc[py, px] + acc[py, px + 1]; dx = 0.0 if dd == 0 else 0.5 * (acc[py, px - 1] - acc[py, px + 1]) / dd
        if 0 < py < N - 1:
            dd = acc[py - 1, px] - 2 * acc[py, px] + acc[py + 1, px]; dy = 0.0 if dd == 0 else 0.5 * (acc[py - 1, px] - acc[py + 1, px]) / dd
        cx, cy = x0 + (px + dx) * res, y0 + (py + dy) * res
    return cx, cy


def refine_track(frames, uv_up, diam_px, P=None):
    """frames (T, H, W, 3) RGB uint8; uv_up (T, 2) = [u, v up-positive] with NaN where there is no point (the tracker's convention); diam_px ruler diameter.
    -> refined track in the same convention (frames without a valid vote keep the tracked point)."""
    P = dict(P0, **(P or {}))
    a = np.asarray(uv_up, float).reshape(-1, 2).copy(); a[:, 1] = -a[:, 1]          # image y down
    out = a.copy(); r = diam_px / 2.0
    for t in range(min(len(a), len(frames))):
        if not np.isfinite(a[t]).all():
            continue
        f = frames[t].astype(np.float32); gray = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
        q = refine_point(gray, a[t], r, P)
        if q is not None:
            out[t, 0] = a[t, 0] + P["wx"] * (q[0] - a[t, 0]); out[t, 1] = a[t, 1] + P["wy"] * (q[1] - a[t, 1])
    out[:, 1] = -out[:, 1]
    return out
