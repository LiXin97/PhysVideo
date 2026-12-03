"""Per-frame ball candidates (EXP-074 m-new detection): circle Hough proposals + motion-blob proposals, each refined
with the radial-edge circle fit in edge.py and scored by edge support. Classical vision only."""
import cv2
import numpy as np

from . import edge


def hough_proposals(gray8, rmin, rmax, max_n=40):
    g = cv2.GaussianBlur(gray8, (0, 0), 1.2)
    out = []
    for method, p1, p2 in ((cv2.HOUGH_GRADIENT_ALT, 120, 0.85), (cv2.HOUGH_GRADIENT_ALT, 60, 0.8)):
        c = cv2.HoughCircles(g, method, dp=1.5, minDist=max(4, rmin), param1=p1, param2=p2,
                             minRadius=int(rmin), maxRadius=int(rmax))
        if c is not None:
            out += [(float(x), float(y), float(r)) for x, y, r in c[0][:max_n]]
    return out


def motion_proposals(g_prev, g_cur, g_next, rmin, rmax, thr=12.0):
    """Blob centres of |I_t - I_{t-1}| and |I_t - I_{t+1}| intersections -> (cx, cy, r) with r from blob area."""
    ds = []
    for o in (g_prev, g_next):
        if o is not None:
            ds.append(np.abs(g_cur - o))
    if not ds:
        return []
    m = (np.minimum.reduce(ds) if len(ds) > 1 else ds[0]) > thr
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        r = np.sqrt(a / np.pi)
        if rmin * 0.6 <= r <= rmax * 1.2:
            out.append((float(cen[i][0]), float(cen[i][1]), float(max(r, rmin))))
    return out


def dedupe(cands, min_sep=0.6):
    """Keep the best-supported candidate among near-identical circles."""
    cands = sorted(cands, key=lambda c: -c["score"])
    keep = []
    for c in cands:
        if all(np.hypot(c["cx"] - k["cx"], c["cy"] - k["cy"]) > min_sep * min(c["r"], k["r"]) or
               abs(c["r"] - k["r"]) > 0.35 * min(c["r"], k["r"]) for k in keep):
            keep.append(c)
    return keep


def frame_candidates(gs, props, r_lo, r_hi, min_support=0.45, min_cover=0.5):
    """Refine each proposal; keep circles whose edge support passes. score = support * coverage."""
    res = []
    for (x, y, r) in props:
        f = edge.refine(gs, x, y, r)
        if f is None or not (r_lo <= f["r"] <= r_hi):
            continue
        if f["support"] < min_support or f["coverage"] < min_cover:
            continue
        f["score"] = f["support"] * f["coverage"]
        res.append(f)
    return dedupe(res)


def background(grays, step=2):
    """Per-pixel temporal median over the clip (static camera). Balls cover any pixel for well under half of the frames, so the
    median is the scene without them; a ball at rest for <50 % of the clip is still foreground early on."""
    return np.median(np.stack(grays[::step]), axis=0).astype(np.float32)


def fg_proposals(g, bg, rmin, rmax, thr=7.0):
    """Blobs of |I - median| (holes filled, so a transparent ball is a disc) -> (cx, cy, r from area), compact blobs only."""
    m = (np.abs(g - bg) > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < np.pi * (0.6 * rmin) ** 2:
            continue
        x, y, w, h = cv2.boundingRect(c)
        r = np.sqrt(a / np.pi)
        if r > 1.3 * rmax or max(w, h) > 2.6 * min(w, h) + 6:
            continue
        mu = cv2.moments(c)
        if mu["m00"] <= 0:
            continue
        out.append((mu["m10"] / mu["m00"], mu["m01"] / mu["m00"], float(np.clip(r, rmin, rmax))))
    return out


def make_template(g, cand, scale=1.0):
    """Circular-masked patch around a confirmed ball, resized by `scale` (other ball = diameter ratio from the whitelist)."""
    x, y, r = cand["cx"], cand["cy"], cand["r"]
    h = int(round(1.3 * r))
    x0, y0 = int(round(x)) - h, int(round(y)) - h
    H, W = g.shape
    if x0 < 0 or y0 < 0 or x0 + 2 * h + 1 > W or y0 + 2 * h + 1 > H:
        return None
    patch = g[y0:y0 + 2 * h + 1, x0:x0 + 2 * h + 1].astype(np.float32)
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    mask = (np.hypot(xx, yy) <= 1.15 * r).astype(np.float32)
    if abs(scale - 1.0) > 0.02:
        n = max(7, int(round((2 * h + 1) * scale)) | 1)
        patch = cv2.resize(patch, (n, n), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (n, n), interpolation=cv2.INTER_NEAREST)
    return patch, mask, r * scale


def template_proposals(g, tpl, k=3, max_sqdiff=0.12):
    """Masked normalised squared-difference matching of a ball template -> up to k (cx, cy, r) proposals."""
    patch, mask, r = tpl
    if patch.shape[0] >= g.shape[0] or patch.shape[1] >= g.shape[1]:
        return []
    res = cv2.matchTemplate(g.astype(np.float32), patch, cv2.TM_SQDIFF_NORMED, mask=mask)
    res = np.nan_to_num(res, nan=1.0, posinf=1.0)
    out = []
    h, w = patch.shape
    for _ in range(k):
        mn, _, loc, _ = cv2.minMaxLoc(res)
        if mn > max_sqdiff:
            break
        out.append((loc[0] + (w - 1) / 2.0, loc[1] + (h - 1) / 2.0, float(r)))
        x0, y0 = max(0, loc[0] - w // 2), max(0, loc[1] - h // 2)
        res[y0:loc[1] + h // 2 + 1, x0:loc[0] + w // 2 + 1] = 1.0
    return out
