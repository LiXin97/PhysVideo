"""Contact-geometry scale for m-new (EXP-074b). Uses tracks and the whitelist diameters only.
At contact the two centres are r1 + r2 apart, so the incoming ball's extrapolated centre sits (d1 + d2) * s from the struck ball's
rest centre (s = px per metre). The contact time is the moment the struck ball's post-impact line passes back through its rest
point; the incoming ball's pre-impact line is evaluated there. One scale per clip, independent of the per-ball edge radius (which
reads low on dark balls)."""
import numpy as np

KS_POST = (3, 4, 5)   # struck-ball frames after onset used for its post-impact line (one estimate each)
MAX_SPREAD = 0.04     # estimates must agree within this relative spread, else no geometry scale
REST_N = 4            # rest position = median of the struck ball's first points
ONSET_PX, ONSET_R, ONSET_K = 1.5, 0.1, 2
MIN_PRE = 4


def _lin(t, y):
    A = np.vstack([np.ones_like(t), t]).T
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(c[0]), float(c[1])


def _geo_scale(tr1, tr2, d1, d2, k_post):
    """tr1 incoming, tr2 struck (lists of {t, cx, cy, r_raw|r}); -> px per metre or None."""
    if len(tr1) < MIN_PRE + 2 or len(tr2) < REST_N + ONSET_K + k_post:
        return None
    t2 = np.array([c["t"] for c in tr2], float)
    x2 = np.array([c["cx"] for c in tr2]); y2 = np.array([c["cy"] for c in tr2])
    r2 = float(np.median([c.get("r_raw", c["r"]) for c in tr2]))
    rest = (float(np.median(x2[:REST_N])), float(np.median(y2[:REST_N])))
    thr = max(ONSET_PX, ONSET_R * r2)
    away = np.hypot(x2 - rest[0], y2 - rest[1]) > thr
    on = next((i for i in range(REST_N, len(t2) - ONSET_K + 1) if away[i:i + ONSET_K].all()), None)
    if on is None:
        return None
    t_on = t2[on]
    w = (t2 >= t_on) & (t2 < t_on + k_post)
    if w.sum() < 3:
        return None
    ax, bx = _lin(t2[w], x2[w]); ay, by = _lin(t2[w], y2[w])
    sp = float(np.hypot(bx, by))
    if sp < 1e-6:
        return None
    tc = ((rest[0] - ax) * bx + (rest[1] - ay) * by) / (sp * sp)
    t1 = np.array([c["t"] for c in tr1], float)
    x1 = np.array([c["cx"] for c in tr1]); y1 = np.array([c["cy"] for c in tr1])
    m = t1 <= t_on - 1
    if m.sum() < MIN_PRE:
        return None
    a1x, b1x = _lin(t1[m], x1[m]); a1y, b1y = _lin(t1[m], y1[m])
    D = float(np.hypot(a1x + b1x * tc - rest[0], a1y + b1y * tc - rest[1]))
    return D / (d1 + d2)


def geo_scale(tr1, tr2, d1, d2):
    """median of the estimates over KS_POST, or None when one fails or they disagree by more than MAX_SPREAD."""
    v = [_geo_scale(tr1, tr2, d1, d2, k) for k in KS_POST]
    if any(x is None for x in v):
        return None
    m = float(np.median(v))
    return m if (max(v) - min(v)) / m <= MAX_SPREAD else None
