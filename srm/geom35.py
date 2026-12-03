"""EXP-035 generation-time geometry constraints (2026-10-19; exp/queue/EXP-035.md, task section, approved 03:35Z).
A candidate task that fails either constraint is redrawn (physspec.make_task for the GEOM35 splits).
(1) ray-plane angle: for every measured role the simulated path is split into segments and each segment's plane is
    taken exactly as m-alt does (measure_alt.segments / plane_of); the role's simulated centre is projected through the
    scene camera (camera.project), turned back into a ray (measure_alt.rays) and intersected with the plane
    (measure_alt.intersect). A segment's angle is the median over its in-image frames (m-alt's per-segment statistic);
    every segment of the whole clip (not only those overlapping the fit window) must reach MIN_RAY_PLANE_DEG = 30
    (twice m-alt's 15-degree guard).
(2) in frame / occlusion over the MEASURED interval (D-177 add. 34, 10-19: "all 81 frames" removed -- the struck ball
    rolling out of frame after the collision rejected nearly every collision candidate): for every measured role, from
    frame 0 to END = the last frame used by the union of the three rulers' fit segments (m0.1.4: sim fit window; m-alt:
    every ray-plane segment overlapping the fit window; m-ind: its own window, estimator run on the simulated truth
    centres -- NaN where the centre is outside the image, as a real track would be), all computed on the simulation:
    (2a) frame 0 fully inside the image; (2b) every frame 0..END inside (sim.visibility's in-frame test); then on the
    Blender truth render (render_blender <stem>_seg.npz, IndexOB pass), frames 0..END only: the role's mask must not
    touch the image border, and the share of the role's silhouette CORE (pixels whose centre ray hits the sphere,
    eroded by CORE_ERODE_PX so that the 1-spp pixel-filter jitter at the rim does not count) labelled as the role is its
    visible fraction; a frame is occluded when that is < OCC_VISIBLE_FRAC. Constraint: occluded frames <= 20 % of the
    interval for every role. After END nothing is required.
CLI (node, after render_blender): python3 -m srm.geom35 --tasks LIST --renders DIR --out FILE.jsonl
"""
import argparse
import json
import os

import numpy as np

from .camera import project, sphere_px_diameter
from .consts import FPS, HEIGHT, WIDTH
from .measure_alt import intersect, plane_of, rays, segments

MIN_RAY_PLANE_DEG = 30.0
OCC_VISIBLE_FRAC = 0.9
OCC_MAX_FRAC = 0.2
CORE_ERODE_PX = 2


def _radius(o):
    return o["size"].get("radius") or 0.5 * max(o["size"].get(k, 0) for k in ("x", "y", "z"))


def ray_plane_segments(scene, states, roles, window=None, width=WIDTH, height=HEIGHT, fps=FPS):
    """{role: [{frames, kind, plane, n, angle_med_deg, in_window}]} -- constraint (1) statistics."""
    cam = scene["camera"]
    origin = np.asarray(cam["pos"], float)
    objs = {o["id"]: o for o in scene["objects"]}
    out = {}
    for r in roles:
        rad = _radius(objs[r])
        P = np.asarray(states[r]["pos"], float)
        V = np.asarray(states[r]["vel"], float)
        uv, z = project(P, cam, width, height)
        inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= width) & (uv[:, 1] >= 0) & (uv[:, 1] <= height)
        segs = []
        for s, e, kind in segments(P, V, rad, fps):
            p0, n, how = plane_of(P[s:e + 1], kind, rad, cam)
            idx = np.arange(s, e + 1)
            idx = idx[inside[idx]]
            med = None
            if len(idx):
                ang = intersect(origin, rays(cam, uv[idx], width, height), p0, n)[1]
                med = round(float(np.nanmedian(ang)), 2)
            segs.append({"frames": [int(s), int(e)], "kind": kind, "plane": how, "n": int(len(idx)), "angle_med_deg": med,
                         "in_window": None if window is None else bool(e >= window[0] and s <= window[1])})
        out[r] = segs
    return out


def min_angle(segs, window_only=False):
    a = [sg["angle_med_deg"] for L in segs.values() for sg in L
         if sg["angle_med_deg"] is not None and (not window_only or sg["in_window"])]
    return min(a) if a else None


def in_frame_full(scene, states, roles, width=WIDTH, height=HEIGHT, end=None):
    """{role: share of frames 0..end (default: all) whose analytic silhouette lies inside the image} (sim.visibility's test)."""
    cam = scene["camera"]
    objs = {o["id"]: o for o in scene["objects"]}
    out = {}
    for r in roles:
        P = np.asarray(states[r]["pos"], float)
        if end is not None:
            P = P[:int(end) + 1]
        uv, z = project(P, cam, width, height)
        d = sphere_px_diameter(P, _radius(objs[r]), cam, width)
        ok = (z > 0) & (uv[:, 0] - d / 2 >= 0) & (uv[:, 0] + d / 2 <= width) & (uv[:, 1] - d / 2 >= 0) & (uv[:, 1] + d / 2 <= height)
        out[r] = round(float(ok.mean()), 4)
    return out


END_RULERS = ("m0.1.4", "m-alt", "m-ind")     # which rulers' last frames enter END (D-177 add. 34 reads all three)


def measured_end(scene, sim, phen, roles, width=WIDTH, height=HEIGHT, fps=FPS):
    """(END, {ruler: last frame}) -- the last frame the union of the three rulers' fit segments uses, on the simulation."""
    from . import measure_ind
    cam = scene["camera"]
    objs = {o["id"]: o for o in scene["objects"]}
    win = sim["fit"]["window"]
    ends = {"m0.1.4": int(win[1])}
    # m-alt: the fit window fits.fit returns on the simulated WORLD track (u along the shared horizontal axis, v = z; frames whose
    # silhouette is not fully inside the image count as untracked = NaN), built exactly as measure_alt builds tracks_w (D-177 add. 35:
    # NOT the geometry segments, which run to the end of the clip)
    from . import fits
    from .measure_alt import CFG as ALT_CFG, basis, horizontal_dir
    allpos = np.concatenate([np.asarray(sim["states"][r]["pos"], float) for r in roles])
    e_u, ext = horizontal_dir(allpos[:, :2] - allpos[:, :2].mean(0))
    right = basis(cam["pos"], cam["look_at"])[1]
    if e_u is None or ext < ALT_CFG["flat_extent_m"]:
        e_u = np.array([right[0], right[1]]) / np.linalg.norm(right[:2])
    e_u = np.array([e_u[0], e_u[1], 0.0])
    if e_u @ right < 0:
        e_u = -e_u
    T = len(sim["states"][roles[0]]["pos"])
    t = np.arange(T) / fps
    tw, dm = {}, {}
    for r in roles:
        P = np.asarray(sim["states"][r]["pos"], float)
        uvr, zr = project(P, cam, width, height)
        dr = sphere_px_diameter(P, _radius(objs[r]), cam, width)
        okr = (zr > 0) & (uvr[:, 0] - dr / 2 >= 0) & (uvr[:, 0] + dr / 2 <= width) & (uvr[:, 1] - dr / 2 >= 0) & (uvr[:, 1] + dr / 2 <= height)
        X = P.copy()
        X[~okr] = np.nan
        tw[r] = np.stack([X @ e_u, X[:, 2]], 1)
        dm[r] = 2 * _radius(objs[r])
    fres = fits.fit(phen, t, tw, scale=1.0, diam=dm, fps=fps)
    ends["m-alt"] = int(fres["window"][1]) if fres.get("window") else None
    tracks, dpx, scales = {}, {}, []
    for r in roles:
        P = np.asarray(sim["states"][r]["pos"], float)
        uv, z = project(P, cam, width, height)
        d = sphere_px_diameter(P, _radius(objs[r]), cam, width)
        inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= width) & (uv[:, 1] >= 0) & (uv[:, 1] <= height)
        tr = np.array(uv, float)
        tr[~inside] = np.nan
        tracks[r] = tr
        dpx[r] = float(np.median(d[inside])) if inside.any() else float("nan")
        if dpx[r] > 0:
            scales.append(2 * _radius(objs[r]) / dpx[r])
    ends["m-ind"] = None
    if scales and phen in measure_ind.EST:
        _, ex = measure_ind.judge(phen, tracks, float(np.mean(scales)), dpx, None)
        if ex["window"] is not None:
            ends["m-ind"] = int(ex["window"][1])
    return max(v for k, v in ends.items() if v is not None and k in END_RULERS), ends


def silhouette(center, radius, cam, width=WIDTH, height=HEIGHT):
    """bool [height, width]: pixels whose centre ray (pixel (j + 0.5, i + 0.5) in project coordinates) hits the sphere."""
    uv, _ = project(np.asarray(center, float), cam, width, height)
    dpx = float(sphere_px_diameter(np.asarray(center, float), radius, cam, width))
    h = int(np.ceil(dpx)) + 4   # the perspective silhouette is an ellipse; its long half-axis stays within dpx here
    u0, u1 = max(0, int(uv[0]) - h), min(width, int(uv[0]) + h + 1)
    v0, v1 = max(0, int(uv[1]) - h), min(height, int(uv[1]) + h + 1)
    m = np.zeros((height, width), bool)
    if u1 <= u0 or v1 <= v0:
        return m
    jj, ii = np.meshgrid(np.arange(u0, u1) + 0.5, np.arange(v0, v1) + 0.5)
    d = rays(cam, np.stack([jj.ravel(), ii.ravel()], 1), width, height)
    c = np.asarray(center, float) - np.asarray(cam["pos"], float)
    t = d @ c
    hit = (t > 0) & (np.sum(c * c) - t * t <= radius * radius)
    m[v0:v1, u0:u1] = hit.reshape(jj.shape)
    return m


def erode(m, k=CORE_ERODE_PX):
    out = m.copy()
    for _ in range(k):
        e = out.copy()
        e[1:, :] &= out[:-1, :]
        e[:-1, :] &= out[1:, :]
        e[:, 1:] &= out[:, :-1]
        e[:, :-1] &= out[:, 1:]
        out = e
    return out


def truth_check(mask, ids, scene, states, roles, width=WIDTH, height=HEIGHT, end=None):
    """constraint (2b) on a truth render: mask uint8 [T, H, W] (1 + index into ids), frames 0..end only (default all).
    Returns {ok, end, roles: {role: {frames, out_of_frame, border, occluded, occluded_frac, min_visible_frac}}}."""
    cam = scene["camera"]
    objs = {o["id"]: o for o in scene["objects"]}
    T = mask.shape[0] if end is None else min(mask.shape[0], int(end) + 1)
    full = in_frame_full(scene, {r: {"pos": np.asarray(states[r]["pos"], float)[:T]} for r in roles}, roles, width, height)
    res, ok = {}, True
    for r in roles:
        k = list(ids).index(r) + 1
        rad = _radius(objs[r])
        P = np.asarray(states[r]["pos"], float)[:T]
        border = occl = 0
        vmin = 1.0
        for f in range(T):
            obj = mask[f] == k
            if obj[0, :].any() or obj[-1, :].any() or obj[:, 0].any() or obj[:, -1].any():
                border += 1
            sil = silhouette(P[f], rad, cam, width, height)
            core = erode(sil)
            if not core.any():
                core = sil
            v = float(obj[core].mean()) if core.any() else 0.0
            vmin = min(vmin, v)
            if v < OCC_VISIBLE_FRAC:
                occl += 1
        out_f = int(round((1 - full[r]) * T))
        res[r] = {"frames": T, "out_of_frame": out_f, "border": border, "occluded": occl,
                  "occluded_frac": round(occl / T, 4), "min_visible_frac": round(vmin, 4)}
        ok = ok and out_f == 0 and border == 0 and occl <= OCC_MAX_FRAC * T
    return {"ok": bool(ok), "end": T - 1, "roles": res}


def main():
    from .measure import ROLES
    from .sim import simulate
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="hidden task json paths, one per line (as render_blender --tasks)")
    ap.add_argument("--renders", required=True, help="render_blender --out dir (<stem>_seg.npz)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for p in [l.strip() for l in open(a.tasks) if l.strip()]:
        task = json.load(open(p))
        tid, phen = task["task_id"], task["phenomenon"]
        sp = os.path.join(a.renders, f"{tid}_seg.npz")
        if not os.path.exists(sp):
            rows.append({"task_id": tid, "sim_id": task["sim_id"], "ok": False, "error": "no seg.npz"})
            continue
        z = np.load(sp)
        sim = simulate(task["scene"], phen)
        assert sim["sim_id"] == task["sim_id"], tid
        end, ends = measured_end(task["scene"], sim, phen, ROLES[phen])
        r = truth_check(z["mask"], [str(x) for x in z["ids"]], task["scene"], sim["states"], ROLES[phen], end=end)
        r["ruler_ends"] = ends
        rows.append({"task_id": tid, "sim_id": task["sim_id"], **r})
    with open(a.out + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print("GEOM35_CHECK", len(rows), "ok", sum(r["ok"] for r in rows))


if __name__ == "__main__":
    main()
