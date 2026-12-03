"""EXP-070 T-identity (exp/queue/EXP-070.md sec.2): online identity check of the two balls of a collision clip.

Question: do the two balls keep their APPEARANCE ORDER across the contact?  Two balls on a collision line cannot pass through each other, so the ball that looks like X and is on the far side
(along the pre-contact line of centres) before the contact must still be the far-side ball afterwards; if the far-side ball afterwards looks like the near-side ball before, the clip shows the balls
exchanged / passed through each other ("swapped"), whichever way the tracker labelled them. Output consistent / swapped / unknown + the frames used.
Inputs are the clip, the online measurer's per-frame ball positions (tracks_px of the m0.1.5-r-dev result of the same clip; only the two POSITIONS per frame are used, not which label they carry) and its contact time. Nothing else:
  * NOT imported: srm.measure_ind, any hidden reference, any simulator output; the decision never asks which labelling "fits the simulation better".
  * Appearance only: Lab contrast of a ball's inner disc against the ring around it (so a transparent / glass ball that mostly shows the background carries little signature),
    highlights removed by a per-disc intensity trim, frames where the two balls overlap or touch the picture edge are not used.
  * Two balls that look alike before the contact can only give "unknown" (never "swapped").
Parameters (DEFAULTS; tuned on the development clips only and written to freeze_070.json): see PARAMS.
Clip decoding: imageio.v3 when present (the nodes), else the ffmpeg command line (control machine)."""
import json
import re
import subprocess

import numpy as np

PARAMS = {
    "fps": 16.0,
    "pre_range": (-16, -2),        # frames relative to the contact frame
    "post_range": (2, 16),
    "min_sep_diam": 1.0,           # balls at least this many (mean) diameters apart (centre distance) in a frame that is used
    "max_frames": 4,               # per side
    "min_frames": 2,
    "disc_frac": 0.6,              # inner disc radius / ball radius
    "ring": (1.3, 1.9),            # ring radii / ball radius
    "trim": (10, 85),              # percentile band of the disc intensity kept (removes highlights and the darkest rim)
    "sep_min": 10.0,               # pre-contact signature distance of the two balls below which they "look alike" -> unknown
    "noise_k": 2.0,                # ... or below noise_k x the within-ball temporal spread
    "score_t": 0.25,               # |(d_same - d_swap) / (d_same + d_swap)| needed for a verdict
    "edge_px": 6,
}


# ------------------------------------------------------------------------------------------------ decoding
def read_frames(path):
    """-> uint8 array [T, H, W, 3] (RGB)."""
    try:
        import imageio.v3 as iio
        return np.stack([np.asarray(f)[..., :3] for f in iio.imiter(path)])
    except ImportError:
        pass
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-i", path, "-f", "null", "-"], capture_output=True, text=True)
    m = re.search(r"Stream .*Video:.*?, (\d+)x(\d+)", p.stderr)
    w, h = int(m.group(1)), int(m.group(2))
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def _lab(rgb):
    """sRGB uint8 [...,3] -> CIE Lab float (D65)."""
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


# ------------------------------------------------------------------------------------------------ signature
def _signature(frame_lab, cx, cy, r, P):
    H, W = frame_lab.shape[:2]
    y0, y1, x0, x1 = int(max(0, cy - 2 * r)), int(min(H, cy + 2 * r + 1)), int(max(0, cx - 2 * r)), int(min(W, cx + 2 * r + 1))
    if y1 - y0 < 4 or x1 - x0 < 4:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - cx, yy - cy)
    patch = frame_lab[y0:y1, x0:x1]
    disc = patch[d <= P["disc_frac"] * r]
    ring = patch[(d >= P["ring"][0] * r) & (d <= P["ring"][1] * r)]
    if len(disc) < 8 or len(ring) < 8:
        return None
    lo, hi = np.percentile(disc[:, 0], P["trim"])
    disc = disc[(disc[:, 0] >= lo) & (disc[:, 0] <= hi)]
    if len(disc) < 4:
        return None
    return np.median(disc, 0) - np.median(ring, 0)


def _rows_cols(tr):
    a = np.array([[np.nan, np.nan] if p is None else p for p in tr], float)
    if np.nanmax(a[:, 1]) <= 0:                       # the measurer writes y as minus the picture row
        a[:, 1] = -a[:, 1]
    return a


def _pick(frames_rel, fc, P, T, diam, A, B, shape):
    out = []
    H, W = shape
    for rel in frames_rel:
        f = fc + rel
        if f < 0 or f >= T or np.isnan(A[f]).any() or np.isnan(B[f]).any():
            continue
        if np.hypot(*(A[f] - B[f])) < P["min_sep_diam"] * diam:
            continue
        if any(not (P["edge_px"] + diam / 2 < p[0] < W - P["edge_px"] - diam / 2 and P["edge_px"] + diam / 2 < p[1] < H - P["edge_px"] - diam / 2) for p in (A[f], B[f])):
            continue
        out.append(f)
    if len(out) > P["max_frames"]:
        out = [out[i] for i in np.linspace(0, len(out) - 1, P["max_frames"]).round().astype(int)]
    return out


def check(video_path, tracks_px, events, diam_px=None, params=None, frames=None):
    """-> {"status": consistent|swapped|unknown, "why": ..., "score": float|None, "pre_frames": [...], "post_frames": [...], "sep_pre": float|None, "d_same": ..., "d_swap": ...}."""
    P = {**PARAMS, **(params or {})}
    base = {"status": "unknown", "why": None, "score": None, "pre_frames": [], "post_frames": [], "sep_pre": None, "d_same": None, "d_swap": None}
    try:
        A, B = _rows_cols(tracks_px["ball1"]), _rows_cols(tracks_px["ball2"])
    except Exception as e:
        return {**base, "why": f"no_tracks: {type(e).__name__}"}
    T = min(len(A), len(B))
    both = np.hypot(*(A[:T] - B[:T]).T)           # contact frame = closest approach of the two tracked points (the measurer's own contact event is not used: it is often far off the clip)
    if not np.isfinite(both).any():
        return {**base, "why": "no_contact"}
    fc = int(np.nanargmin(both))
    d1, d2 = (diam_px or {}).get("ball1", 40.0), (diam_px or {}).get("ball2", 40.0)
    diam = (d1 + d2) / 2
    if frames is None:
        frames = read_frames(video_path)
    T = min(T, len(frames))
    pre = _pick(range(P["pre_range"][0], P["pre_range"][1] + 1), fc, P, T, diam, A, B, frames.shape[1:3])
    post = _pick(range(P["post_range"][0], P["post_range"][1] + 1), fc, P, T, diam, A, B, frames.shape[1:3])
    base.update(pre_frames=pre, post_frames=post, contact_frame=fc)
    if len(pre) < P["min_frames"] or len(post) < P["min_frames"]:
        return {**base, "why": "too_few_frames"}
    sg = lambda fs: float(np.mean([np.sign((A[f] - B[f]) @ (A[pre[0]] - B[pre[0]])) for f in fs]))
    base["track_order_flipped"] = bool(sg(post) < 0)            # the labelled tracks changed sides: one ball went through the other (evidence only; the verdict below follows the appearance rule)
    u = A[pre[0]] - B[pre[0]]
    u = u / (np.linalg.norm(u) + 1e-9)               # reference direction: from ball2's point to ball1's point at the first used pre-contact frame; the labels are not used after this
    sig = {}
    for f in sorted(set(pre) | set(post)):
        lab = _lab(frames[f])
        pa, pb = (A[f], B[f]) if float((A[f] - B[f]) @ u) >= 0 else (B[f], A[f])      # pa = far side along u, pb = near side
        r = (d1 + d2) / 4
        sig[f] = (_signature(lab, pa[0], pa[1], r, P), _signature(lab, pb[0], pb[1], r, P))
    def stack(fs, i):
        v = [sig[f][i] for f in fs if sig[f][i] is not None]
        return np.array(v) if len(v) >= P["min_frames"] else None
    pre1, pre2, post1, post2 = stack(pre, 0), stack(pre, 1), stack(post, 0), stack(post, 1)
    if any(x is None for x in (pre1, pre2, post1, post2)):
        return {**base, "why": "signature_failed"}
    m = lambda x: x.mean(0)
    sep = float(np.linalg.norm(m(pre1) - m(pre2)))
    noise = float(np.mean([pre1.std(0).mean(), pre2.std(0).mean(), post1.std(0).mean(), post2.std(0).mean()]))
    base["sep_pre"], base["noise"] = round(sep, 3), round(noise, 3)
    d_same = float(np.linalg.norm(m(pre1) - m(post1)) + np.linalg.norm(m(pre2) - m(post2)))
    d_swap = float(np.linalg.norm(m(pre1) - m(post2)) + np.linalg.norm(m(pre2) - m(post1)))
    base.update(d_same=round(d_same, 3), d_swap=round(d_swap, 3))
    if sep < P["sep_min"] or sep < P["noise_k"] * noise:
        return {**base, "why": "look_alike"}
    score = (d_same - d_swap) / (d_same + d_swap + 1e-9)
    base["score"] = round(score, 4)
    if score > P["score_t"]:
        return {**base, "status": "swapped", "why": "appearance_exchanged"}
    if score < -P["score_t"]:
        return {**base, "status": "consistent", "why": "appearance_kept"}
    return {**base, "why": "ambiguous"}


if __name__ == "__main__":
    import sys
    r = json.loads(open(sys.argv[2]).read())
    print(json.dumps(check(sys.argv[1], r["tracks_px"], r.get("events"), (r.get("checks") or {}).get("diam_px")), default=str))
