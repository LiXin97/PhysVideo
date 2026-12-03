"""m-new detection + tracking (EXP-074). Classical vision, CPU only.

track(video_path, objects) -> {fps, frames, tracks:{obj_id:[{t, cx, cy, r, r_fit, r_raw, sup_pin, conf}]}, gate:{pass, reasons[]}, diag}

Inputs: the video and the whitelist objects [{id, query, diameter_m}] only (no task text, no target values, no camera,
no program, no simulation, no hidden reference). Output coordinates are continuous image coordinates (pixel (i, j)
covers [i, i+1) x [j, j+1), so centre = index + 0.5). r is the clip-level radius in px: both balls lie at one depth, so one
scale s = max over balls of (fitted r / whitelist diameter) is used and r = diameter x s for each ball (r1 / r2 = d1 / d2 exactly;
the edge fit only ever reads low on dark balls). r_fit = the per-ball pinned fitted radius, r_raw = the per-frame free fit.
diag.size_lr = log((r_fit1 / r_fit2) / (d1 / d2)) before the override (gate: size_ratio_mismatch).

Pipeline: per-frame circle proposals (Hough + frame-difference blobs) -> radial sub-pixel edge fit (edge.py) -> joint
Viterbi over the two balls (continuity, no overlap, no order swap, radius prior) -> gap fill by local edge fit ->
role assignment (the ball that moves first is objects[0]'s role, the resting one objects[1]'s) -> independent temporal
gate (timegate.py). Does not import srm; no GroundingDINO / OWLv2 / SAM / CoTracker.
"""
import math

import numpy as np

from . import candidates as C
from . import edge, scale as scale_mod, timegate
from .video_io import read_video, to_gray

BIG = 1e3
LAMBDA = 4.0       # unary weight on edge score
MISS = 2.5         # unary cost of a missing ball
KMAX = 8
JUMP_R = 3.2       # allowed per-frame displacement in radii before the jump penalty bites
ORDER_PEN = 8.0
GONE = 0.6          # per-frame unary cost of the absorbing 'gone' state (cheaper than MISS)
GONE_ENTER = 4.0    # one-off cost of leaving the scene
# Both balls lie on one surface at one depth, so a clip has one metres-per-pixel scale. The edge radius reads low on dark /
# low-contrast balls (never high), so the clip scale is the larger of the two per-ball scales r_px / d_m; both radii are then
# set to d_m * scale. "none" keeps the per-ball fitted radii.
SCALE_MODE = "max"
GHOST_N, GHOST_R = 3, 1.2   # first frames of a tracked ball that define its rest 'ghost'; ghost match radius (x r)
GEO_W = 1.0        # weight of the contact-geometry scale (scale.py) in the clip scale; the rest is the larger per-ball edge scale
GEO_LO, GEO_HI = 0.8, 1.6   # geometry scale outside this band around the edge scale is ignored


def _frame_cands(gs, g8, gp, gc, gn, bg, rlo, rhi, hough=True):
    props = C.fg_proposals(gc, bg, rlo, rhi)
    if hough:
        props += C.hough_proposals(g8, rlo, rhi)
    if gp is not None or gn is not None:
        props += C.motion_proposals(gp, gc, gn, rlo, rhi)
    cs = C.frame_candidates(gs, props, rlo, rhi)
    return sorted(cs, key=lambda c: -c["score"])[:KMAX]


def _radius_scale(cand_lists):
    """Ball radius scale (px): densest log-bin of well-supported foreground circles over the clip."""
    rs = np.array([c["r"] for cl in cand_lists for c in cl if c["score"] >= 0.6])
    if len(rs) == 0:
        return None
    lr = np.log(rs)
    best, bn = None, 0
    for centre in np.unique(np.round(lr, 2)):
        sel = np.abs(lr - centre) < 0.22
        if sel.sum() > bn:
            best, bn = centre, sel.sum()
    sel = np.abs(lr - best) < 0.22
    return float(np.exp(np.median(lr[sel])))


def _pick_start(cands, ratio_expect, rmax_frames=3):
    """Pair of candidates at the start that look like two balls on one surface. -> (a, b, r_ref_a, r_ref_b) or None."""
    pool = []
    for t in range(min(rmax_frames, len(cands))):
        pool += [(t, c) for c in cands[t]]
    best, bs = None, -1e9
    for t, a in pool:
        for u, b in pool:
            if t != u or a is b:
                continue
            r = max(a["r"], b["r"])
            if np.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"]) < 1.4 * min(a["r"], b["r"]):
                continue
            if abs(a["cy"] - b["cy"]) > 2.5 * r:
                continue
            ratio = max(a["r"], b["r"]) / max(1e-6, min(a["r"], b["r"]))
            pen = abs(np.log(ratio / ratio_expect)) * 2.0
            s = a["score"] + b["score"] - pen
            if s > bs:
                best, bs = (a, b), s
    if best is None:
        return None
    a, b = best
    if a["cx"] > b["cx"]:
        a, b = b, a
    return a, b


def _viterbi(cands, ref_a, ref_b):
    """Joint two-ball Viterbi. A = left ball at start, B = right ball.
    Per-ball states: candidate k | missing (K, transient, may return) | gone (K+1, absorbing: left the scene, cannot come
    back as another circle). -> list of (a, b) with a, b = candidate index, "miss" or "gone"."""
    T = len(cands)
    ra, rb = ref_a["r"], ref_b["r"]
    rr = 0.5 * (ra + rb)

    def unary(cs):
        K = len(cs)
        U = np.zeros((K + 2, K + 2))

        def one(i, ref):
            if i == K:
                return MISS
            if i == K + 1:
                return GONE
            return -LAMBDA * cs[i]["score"] + 2.0 * abs(np.log(cs[i]["r"] / ref))
        for i in range(K + 2):
            for j in range(K + 2):
                u = one(i, ra) + one(j, rb)
                if i < K and j < K:
                    if i == j:
                        u += BIG
                    else:
                        d = np.hypot(cs[i]["cx"] - cs[j]["cx"], cs[i]["cy"] - cs[j]["cy"])
                        ov = 0.8 * (cs[i]["r"] + cs[j]["r"]) - d
                        if ov > 0:
                            u += 6.0 * ov / rr
                U[i, j] = u
        return U

    def move(cp, cn):
        Kp, Kn = len(cp), len(cn)
        M = np.zeros((Kp + 2, Kn + 2))
        for i in range(Kp):
            for k in range(Kn):
                d = np.hypot(cp[i]["cx"] - cn[k]["cx"], cp[i]["cy"] - cn[k]["cy"]) / rr
                M[i, k] = 3.0 * max(0.0, d - JUMP_R) ** 2 + 2.0 * abs(np.log(cn[k]["r"] / cp[i]["r"]))
        M[:Kp + 1, Kn + 1] = GONE_ENTER          # present / missing -> gone
        M[Kp + 1, :Kn + 1] = BIG                  # gone -> anything but gone
        M[Kp + 1, Kn + 1] = 0.0
        return M

    def sgn(cs, i, j):
        K = len(cs)
        if i >= K or j >= K:
            return 0.0
        return float(np.sign(cs[i]["cx"] - cs[j]["cx"]))

    V = unary(cands[0])
    V[:, len(cands[0]) + 1] += BIG
    V[len(cands[0]) + 1, :] += BIG                # nothing is gone at t = 0
    bps = []
    for t in range(1, T):
        cp, cn = cands[t - 1], cands[t]
        MA = move(cp, cn)
        Kp, Kn = len(cp), len(cn)
        Sp = np.array([[sgn(cp, i, j) for j in range(Kp + 2)] for i in range(Kp + 2)])
        Sn = np.array([[sgn(cn, i, j) for j in range(Kn + 2)] for i in range(Kn + 2)])
        flip = (Sp[:, :, None, None] * Sn[None, None, :, :]) < 0
        Tm = V[:, :, None, None] + MA[:, None, :, None] + MA[None, :, None, :] + ORDER_PEN * flip
        Tf = Tm.reshape(-1, Tm.shape[2], Tm.shape[3])
        am = Tf.argmin(axis=0)
        V = unary(cn) + np.take_along_axis(Tf, am[None], axis=0)[0]
        bps.append((am, Kp + 2))
    ia, ib = np.unravel_index(np.argmin(V), V.shape)
    path = [(ia, ib)]
    for t in range(T - 1, 0, -1):
        am, Kp2 = bps[t - 1]
        prev = am[path[-1][0], path[-1][1]]
        path.append((prev // Kp2, prev % Kp2))
    path.reverse()

    def lab(t, i):
        K = len(cands[t])
        return int(i) if i < K else ("miss" if i == K else "gone")
    return [(lab(t, i), lab(t, j)) for t, (i, j) in enumerate(path)]


def _track(video_path, objects, phenomenon=None, render=None, window=None):
    frames, fps = read_video(video_path)
    if render and render.get("fps"):
        fps = float(render["fps"])
    n = len(frames)
    g = [to_gray(f) for f in frames]
    g8 = [np.clip(x, 0, 255).astype(np.uint8) for x in g]
    gs = [edge.smooth(x, 1.0) for x in g]
    H, W = g[0].shape
    bg = C.background(g)
    rlo, rhi = 4.0, 0.15 * min(H, W)
    # stage 1: foreground-only circles over the whole clip give the ball radius scale (static clutter is not in the foreground)
    st1 = [_frame_cands(gs[t], g8[t], None, g[t], None, bg, rlo, rhi, hough=False) for t in range(n)]
    scale = _radius_scale(st1)
    if scale is not None:
        rlo, rhi = 0.6 * scale, 1.6 * scale
    cands = [_frame_cands(gs[t], g8[t], g[t - 1] if t > 0 else None, g[t], g[t + 1] if t + 1 < n else None, bg, rlo, rhi)
             for t in range(n)]
    d = {o["id"]: float(o["diameter_m"]) for o in objects}
    ids = [o["id"] for o in objects]
    # template proposals: the resting ball is not in the foreground, and a low-contrast one escapes Hough. Match the other ball's
    # appearance (resized by the whitelist diameter ratio) against every frame; edge support still has to confirm it.
    seeds = sorted([(c["score"], t, c) for t in range(min(n, 8)) for c in cands[t]], key=lambda z: -z[0])[:1]
    if seeds:
        _, ts, sc = seeds[0]
        ratios = {1.0, d[ids[1]] / d[ids[0]], d[ids[0]] / d[ids[1]]}
        tpls = [x for x in (C.make_template(g[ts], sc, q) for q in ratios) if x is not None]
        for t in range(n):
            props = [p for tp in tpls for p in C.template_proposals(g[t], tp)]
            if props:
                extra = C.frame_candidates(gs[t], props, rlo, rhi)
                cands[t] = sorted(C.dedupe(cands[t] + extra), key=lambda c: -c["score"])[:KMAX]
    ratio_expect = max(d[ids[0]], d[ids[1]]) / min(d[ids[0]], d[ids[1]])
    st = _pick_start(cands, ratio_expect)
    diag = {"n_cands": [len(c) for c in cands], "r_scale": scale}
    if st is None:
        return {"fps": fps, "frames": n, "tracks": {i: [] for i in ids},
                "gate": {"pass": False, "reasons": ["no_balls_at_start"]}, "diag": diag}
    a, b = st
    # re-filter every frame to the start radii (+-40%) so distractors of another size drop out
    for t in range(n):
        cands[t] = [c for c in cands[t] if 0.6 * min(a["r"], b["r"]) <= c["r"] <= 1.6 * max(a["r"], b["r"])]
    path = _viterbi(cands, a, b)
    trk = {"A": [None] * n, "B": [None] * n}
    gone = {"A": None, "B": None}
    for t, (i, j) in enumerate(path):
        for k, v in (("A", i), ("B", j)):
            if isinstance(v, int):
                trk[k][t] = cands[t][v]
            elif v == "gone" and gone[k] is None:
                gone[k] = t
    r_ref = {k: float(np.median([c["r"] for c in v if c is not None] or [a["r"] if k == "A" else b["r"]]))
             for k, v in trk.items()}
    # gap fill: local edge fit at the linearly-extrapolated position with the radius pinned
    for k in "AB":
        for t in range(n):
            if trk[k][t] is not None:
                continue
            prev = next((s for s in range(t - 1, -1, -1) if trk[k][s] is not None), None)
            nxt = next((s for s in range(t + 1, n) if trk[k][s] is not None), None)
            if prev is None or nxt is None or nxt - prev > 6 or (gone[k] is not None and t >= gone[k]):
                continue
            f = (t - prev) / (nxt - prev)
            x = trk[k][prev]["cx"] + f * (trk[k][nxt]["cx"] - trk[k][prev]["cx"])
            y = trk[k][prev]["cy"] + f * (trk[k][nxt]["cy"] - trk[k][prev]["cy"])
            other = trk["B" if k == "A" else "A"][t]
            ex = [(other["cx"], other["cy"], other["r"])] if other is not None else None
            fit = edge.refine(gs[t], x, y, r_ref[k], fixed_r=r_ref[k], exclude=ex)
            if fit and fit["support"] >= 0.4 and np.hypot(fit["cx"] - x, fit["cy"] - y) < 1.5 * r_ref[k]:
                fit["score"] = fit["support"] * fit["coverage"]
                fit["filled"] = True
                trk[k][t] = fit
    # pass 2: a rigid ball keeps its radius. Raw per-frame radii are kept (r_raw, used by the gate); positions are refit with the
    # radius pinned to the clip-level value, which removes frames where the free fit locked onto an inner shading edge.
    for k in "AB":
        good = [c for c in trk[k] if c is not None and c.get("score", 0) >= 0.6 and not c.get("filled")]
        if len(good) < 5:
            continue
        rk = float(np.median([c["r"] for c in good]))
        r_ref[k] = rk
        for t in range(n):
            c = trk[k][t]
            if c is None:
                continue
            other = trk["B" if k == "A" else "A"][t]
            ex = [(other["cx"], other["cy"], other["r"])] if other is not None else None
            f = edge.refine_center(gs[t], c["cx"], c["cy"], rk, exclude=ex)
            c["r_raw"] = c["r"]
            c["sup_pin"] = float(f["support"]) if f else 0.0
            if f and f["support"] >= 0.4 and np.hypot(f["cx"] - c["cx"], f["cy"] - c["cy"]) < 0.5 * rk:
                c["cx"], c["cy"], c["pinned"] = f["cx"], f["cy"], True
            c["r"] = rk
    # roles: the ball that moves first is the incoming one (objects[0]); the resting one is objects[1]
    def early_motion(k):
        xs = [(t, c["cx"], c["cy"]) for t, c in enumerate(trk[k]) if c is not None and t < max(6, n // 8)]
        if len(xs) < 3:
            return 0.0
        return float(np.hypot(xs[-1][1] - xs[0][1], xs[-1][2] - xs[0][2]) / max(1, xs[-1][0] - xs[0][0]))
    ma, mb = early_motion("A"), early_motion("B")
    role = {"A": ids[0], "B": ids[1]} if ma >= mb else {"B": ids[0], "A": ids[1]}
    tracks = {}
    for k in "AB":
        tracks[role[k]] = [{"t": t, "cx": float(c["cx"] + 0.5), "cy": float(c["cy"] + 0.5), "r": float(c["r"]),
                            "conf": float(c.get("score", 0.0)), "r_raw": float(c.get("r_raw", c["r"])), "sup_pin": float(c.get("sup_pin", c.get("score", 0.0))), **({"filled": True} if c.get("filled") else {})}
                           for t, c in enumerate(trk[k]) if c is not None]
    size_lr = None
    if len(ids) == 2 and all(tracks.get(i) for i in ids):
        sc = {i: float(np.median([c["r"] for c in tracks[i]])) / d[i] for i in ids}
        size_lr = math.log(sc[ids[0]] / sc[ids[1]])          # px-radius ratio against the whitelist diameter ratio
        if SCALE_MODE == "max":
            s_clip = max(sc.values())
            s_geo = None
            if phenomenon in ("collision", "collision_projectile"):
                s_geo = scale_mod.geo_scale(tracks[ids[0]], tracks[ids[1]], d[ids[0]], d[ids[1]])
            if s_geo is not None and GEO_LO * s_clip <= s_geo <= GEO_HI * s_clip:
                s_clip = GEO_W * s_geo + (1.0 - GEO_W) * s_clip
            diag["s_geo"], diag["s_max"] = s_geo, max(sc.values())
            for i in ids:
                for c in tracks[i]:
                    c["r_fit"] = c["r"]
                    c["r"] = d[i] * s_clip
    extras = _extras(cands, trk, n, g, bg)
    gate = timegate.temporal_gate(tracks, ids, n, (W, H), fps, extras=extras,
                                  gone={role[k]: gone[k] for k in 'AB'}, window=window, size_lr=size_lr)
    diag.update(early_motion={"A": ma, "B": mb}, role=role, r_ref=r_ref, size_lr=size_lr, extras=extras)
    return {"fps": fps, "frames": n, "tracks": tracks, "gate": gate, "diag": diag}


def _fg_fraction(g, bg, c, thr=5.0):
    h, w = g.shape
    x0, x1, y0, y1 = int(max(0, c['cx'] - c['r'])), int(min(w, c['cx'] + c['r'] + 1)), int(max(0, c['cy'] - c['r'])), int(min(h, c['cy'] + c['r'] + 1))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = np.hypot(xx - c['cx'], yy - c['cy']) <= 0.8 * c['r']
    return float((np.abs(g[y0:y1, x0:x1] - bg[y0:y1, x0:x1])[m] > thr).mean()) if m.any() else 0.0


def _extras(cands, trk, n, g=None, bg=None):
    """Per frame: strong ball-like candidates not assigned to either tracked ball (for duplicate / split checks)."""
    ex = []
    ghosts = []               # where a tracked ball first rested: the temporal median keeps a ball-shaped hole there after it leaves
    for k in ("A", "B"):
        first = [c for c in trk[k][:GHOST_N] if c is not None]
        if first:
            ghosts.append((float(np.median([c["cx"] for c in first])), float(np.median([c["cy"] for c in first])),
                           float(np.median([c["r"] for c in first]))))
    for t in range(n):
        used = [c for c in (trk["A"][t], trk["B"][t]) if c is not None]
        e = []
        for c in cands[t]:
            if c["score"] < 0.6:
                continue
            if g is not None and _fg_fraction(g[t], bg, c) < 0.4:
                continue          # static scenery that merely looks round is not an extra ball
            if any(np.hypot(c["cx"] - gx, c["cy"] - gy) <= GHOST_R * max(c["r"], gr) for gx, gy, gr in ghosts):
                continue
            if all(np.hypot(c["cx"] - u["cx"], c["cy"] - u["cy"]) > 1.2 * max(c["r"], u["r"]) for u in used):
                e.append((float(c["cx"] + 0.5), float(c["cy"] + 0.5), float(c["r"]), float(c["score"])))
        ex.append(e)
    return ex


def track(video_path, objects, phenomenon=None, render=None, window=None):
    """Public entry. A video that cannot be decoded or a tracker failure is an unmeasurable clip (gate fails with the reason),
    never an exception: one bad file must not stop a validation or holdout run."""
    try:
        res = _track(video_path, objects, phenomenon, render, window)
    except Exception as e:  # noqa: BLE001
        res = {"fps": float((render or {}).get("fps") or 0.0), "frames": 0, "tracks": {o["id"]: [] for o in objects},
               "gate": {"pass": False, "reasons": [f"tracker_error:{type(e).__name__}"], "version": timegate.VERSION,
                        "window": list(window) if window else None, "events": {}, "params": timegate.PARAMS},
               "diag": {"error": repr(e)[:300]}}
    return res
