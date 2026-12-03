"""m-alt (EXP-024, third measurer; rules pre-registered 2026-10-18T02:1xZ / 02:3xZ before any G1 number).
Differs from m0.1.4 and m-ind in detector, tracking role and geometry. Reads the video, the visible task (query nouns)
and the PROGRAM that produced the clip (camera, object radii, initial state, constraints) with its simulation; never
the hidden reference.
  detect    OWLv2 (cfg owl, google/owlv2-base-patch16-ensemble, Apache-2.0) on frame 0, text = the visible query noun;
            each role takes the candidate nearest to the role's initial position projected through the program's camera.
  track     SAM2.1 (hiera-large) video propagation from the frame-0 boxes; per frame mask centroid and area.
  geometry  camera.project of the program's camera, inverted exactly, turns each centroid into a ray, intersected with the
            role's plane for that frame. Planes come from the program's own simulation: the simulated path is split into
            ground segments (touching the ground, |z - r| small and vz ~ 0, for >= ground_min_frames frames) and airborne
            segments; every segment uses the vertical plane fitted to its simulated horizontal path (principal direction
            in x-y); a segment without horizontal displacement uses the vertical plane through it whose normal is the
            camera's horizontal view direction. cfg ground_plane "z=r" puts ground segments on the plane z = r instead
            (off by default: with the side cameras of PhysSpec the ray is almost parallel to that plane).
            World tracks (u = metres along one horizontal axis shared by the roles, oriented like the image u axis;
            v = z, up) go to srm.fits with scale 1.0 and diameters in metres: the definitions of the hidden refs.
  checks    unmeasurable when failed:
            - the fit's own status; track coverage in the fit window >= coverage; fit R² >= the m0.1.4 floor;
            - geometry: per segment, median over its tracked frames of the angle between ray and plane; a segment with
              tracked frames in the fit window and a median < min_ray_plane_deg -> "poor geometry";
            - camera (apparent size): per frame whose mask does not touch the border, ratio = d_mask / d_pred with
              d_mask = 2 sqrt(A / pi) and d_pred = camera.sphere_px_diameter at the reconstructed point; a role with
              >= size_min_frames such frames and median |ratio - 1| > size_max_dev -> "camera mismatch"; no role with
              enough frames -> camera_check "uncheckable" (counted, not a failure).
            reported only: (z - r) / r on ground and simulated contact frames; reprojection of a per-segment ballistic
            fit of the world track (median px; 3 px is the descriptive threshold).
Output records follow measure.py (quantities / checks / events / tracks), so callers can treat m-alt like m-ind.
CLI (one process per GPU):
  python -m srm.measure_alt --cfg srm/m-alt-dev.json --items items.jsonl --out out.jsonl [--shard i/n]
  items: {"video_id", "path", "task": <visible task json>, "scene": <json path holding "scene" (or a SceneSpec), or a
          SceneSpec>[, "fps"]}; resumable (done video_ids skipped).
"""
import argparse
import json
import os
import shutil
import tempfile
import time

import numpy as np

from . import fits
from .camera import basis, focal_px, project, sphere_px_diameter
from .consts import FPS, FRAMES, PRIMARY
from .fits import nfr
from .measure import ROLES, noun_of, r2_floor, read_video

MEASURE_VERSION = "m-alt-dev"   # v2.1 module: copy of measure_alt.py (frozen m-alt-v2) with ONLY the camera-size check changed (flag "v21"); with "v21": false this module reproduces m-alt-v2
# Directory holding the third-party model weights (SAM 2.1, CoTracker3, ...). Download them yourself and
# point SRM_MODELS_ROOT at the directory; see README.
MODELS = os.environ.get("SRM_MODELS_ROOT", "<MODELS_ROOT>")
CFG = {
    "owl": "owlv2-base-patch16-ensemble", "owl_revision": "cfd3195ba4ea9592eec887ded089f4c08eff231d", "owl_text": "{noun}", "owl_score": 0.10, "owl_nms_iou": 0.3,
    "sam2_cfg": "configs/sam2.1/sam2.1_hiera_l.yaml", "sam2_ckpt": f"{MODELS}/sam2.1-hiera-large/sam2.1_hiera_large.pt",
    "px_center": 0.5,              # mask pixel indices -> camera.project coordinates (pixel centres)
    "border_px": 2, "min_area_px": 12,
    "ground_plane": "vertical",    # "vertical" (pre-registered) | "z=r" (switch, off)
    "ground_tol_frac": 0.02, "ground_vz_mps": 0.05, "ground_min_frames": 3, "flat_extent_m": 0.01,
    "coverage": 0.8,
    "min_ray_plane_deg": 15.0,
    "size_max_dev": 0.20, "size_min_frames": 8,
    "reproj_px_desc": 3.0,
    # m-alt-v2 (EXP-046 step 0, 10-21: first-frame miss repair). Off in v1 / dev: with it off the code path is unchanged.
    "init_box": False,             # on: when OWLv2 finds no candidate for a role (or only one farther than init_far_diam predicted diameters
                                   # from the program's frame-0 projection) the program's projected frame-0 box prompts SAM2 instead
    "init_far_diam": 1.5,
    "init_area_ratio": [0.5, 2.0],  # SAM2's frame-0 mask area / predicted disc area must lie in this range ...
    "init_cent_diam": 0.5,          # ... and its centroid within this many predicted diameters of the box centre, else unmeasurable
    # m-alt-v2.1 (11-03, D-305 add. 45 supp. 2; post-hoc robustness check of EXP-075 only; measurement itself unchanged, only the camera-size check):
    "v21": False,                  # on: size frames = frames where the role's mask dilated by size_dilate_px touches neither another tracked object's mask nor the image border
                                   # (fewer than size_min_frames of them -> the v2 frame set); tolerance 0.2 + size_tol_px / d_pred (median predicted diameter in px of the frames used);
                                   # a role is flagged only if v2 ALSO flags it (so v2.1 is never stricter than v2, by construction)
    "size_dilate_px": 2, "size_tol_px": 2.0,
}


def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def _dilate(m, r):
    """binary dilation of a bool mask by a disk of radius r px (numpy only; shifted copies OR-ed, cropped to the bounding box)."""
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = max(ys.min() - r - 1, 0), min(ys.max() + r + 2, m.shape[0]), max(xs.min() - r - 1, 0), min(xs.max() + r + 2, m.shape[1])
    c = m[y0:y1, x0:x1]; o = np.zeros_like(c); h, w = c.shape
    for dy, dx in zip(*np.nonzero(_disk(r))):
        dy, dx = int(dy) - r, int(dx) - r
        o[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] |= c[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    out = np.zeros_like(m)
    out[y0:y1, x0:x1] = o
    return out


def load_cfg(path):
    global MEASURE_VERSION
    c = json.load(open(path))
    MEASURE_VERSION = c.pop("version", MEASURE_VERSION)
    # the released configs write model paths as <MODELS_ROOT>/...; resolve them from SRM_MODELS_ROOT
    c = {k: v.replace("<MODELS_ROOT>", MODELS) if isinstance(v, str) else v for k, v in c.items()}
    CFG.update(c)
    return CFG


def model_dir(name):
    """a model directory: absolute as given, else the node copy /tmp/models/<name> when staged, else MODELS/<name>."""
    if os.path.isabs(name):
        return name
    return next((d for d in (f"/tmp/models/{name}", f"{MODELS}/{name}") if os.path.isdir(d)), f"{MODELS}/{name}")


def load_scene(spec):
    if isinstance(spec, dict):
        return spec.get("scene", spec)
    d = json.load(open(spec))
    return d.get("scene", d)


# ---------------------------------------------------------------------------------------------------- geometry
def rays(cam, px, width, height):
    """pixel (n, 2) in camera.project coordinates (u right, v down) -> unit ray directions (n, 3); inverse of project."""
    fwd, right, up = basis(cam["pos"], cam["look_at"])
    f = focal_px(cam["fov_deg"], width)
    px = np.asarray(px, float)
    d = fwd[None] + ((px[:, 0] - width / 2) / f)[:, None] * right[None] + ((height / 2 - px[:, 1]) / f)[:, None] * up[None]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def intersect(origin, d, p0, n):
    """rays origin + t d (d unit) with the plane (p0, n unit) -> points (n, 3) (NaN when parallel or behind), and the
    angle between each ray and the plane in degrees."""
    dn = d @ n
    t = ((p0 - origin) @ n) / np.where(np.abs(dn) < 1e-12, np.nan, dn)
    X = origin[None] + t[:, None] * d
    X[~(t > 0)] = np.nan
    return X, np.degrees(np.arcsin(np.clip(np.abs(dn), 0, 1)))


def horizontal_dir(xy):
    """principal direction of a horizontal path (k, 2) and its extent (max distance from the mean)."""
    c = xy - xy.mean(0)
    ext = float(np.max(np.linalg.norm(c, axis=1))) if len(c) else 0.0
    if len(c) < 2 or ext == 0:
        return None, ext
    w, v = np.linalg.eigh(c.T @ c)
    return v[:, np.argmax(w)], ext


def segments(pos, vel, radius, fps=FPS):
    """simulated path -> [(start, end, kind)] with kind "ground" (in contact, >= ground_min_frames) or "air"."""
    T = len(pos)
    g = (np.abs(pos[:, 2] - radius) <= max(CFG["ground_tol_frac"] * radius, 1e-3)) & (np.abs(vel[:, 2]) <= CFG["ground_vz_mps"])
    nmin = nfr(CFG["ground_min_frames"], fps)
    kind = np.array(["air"] * T, dtype=object)
    i = 0
    while i < T:
        if g[i]:
            j = i
            while j + 1 < T and g[j + 1]:
                j += 1
            if j - i + 1 >= nmin:
                kind[i:j + 1] = "ground"
            i = j + 1
        else:
            i += 1
    out, s = [], 0
    for k in range(1, T + 1):
        if k == T or kind[k] != kind[s]:
            out.append((s, k - 1, str(kind[s])))
            s = k
    return out


def plane_of(seg_pos, kind, radius, cam):
    """(p0, n, how) for one segment of the simulated path (seg_pos (k, 3))."""
    if kind == "ground" and CFG["ground_plane"] == "z=r":
        return np.array([0.0, 0.0, radius]), np.array([0.0, 0.0, 1.0]), "z=r"
    e, ext = horizontal_dir(seg_pos[:, :2])
    p0 = np.array([*seg_pos[:, :2].mean(0), 0.0])
    if e is None or ext < CFG["flat_extent_m"]:
        fwd = basis(cam["pos"], cam["look_at"])[0]
        h = np.array([fwd[0], fwd[1], 0.0])
        return p0, h / np.linalg.norm(h), "camera_normal"
    return p0, np.array([-e[1], e[0], 0.0]), "sim_fit"


# ---------------------------------------------------------------------------------------------------- measurer
class AltMeasurer:
    def __init__(self, device="cuda"):
        import torch
        from sam2.build_sam import build_sam2_video_predictor
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch, self.device = torch, device
        self.sam = build_sam2_video_predictor(CFG["sam2_cfg"], CFG["sam2_ckpt"], device=device)
        self.oproc = Owlv2Processor.from_pretrained(model_dir(CFG["owl"]))
        self.owl = Owlv2ForObjectDetection.from_pretrained(model_dir(CFG["owl"])).to(device).eval()

    def detect(self, frame, noun):
        """OWLv2 boxes (x0, y0, x1, y1 px) and scores >= owl_score, greedy NMS. The processor pads the image to a square
        at the bottom / right, so normalised boxes are relative to that square."""
        torch = self.torch
        from PIL import Image
        H, W = frame.shape[:2]
        inp = self.oproc(text=[[CFG["owl_text"].format(noun=noun)]], images=Image.fromarray(frame), return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.owl(**inp)
        sc = torch.sigmoid(out.logits[0, :, 0]).float().cpu().numpy()
        cx, cy, w, h = out.pred_boxes[0].float().cpu().numpy().T
        S = max(H, W)
        bx = np.stack([(cx - w / 2) * S, (cy - h / 2) * S, (cx + w / 2) * S, (cy + h / 2) * S], 1)
        keep = []
        for i in np.argsort(-sc):
            if sc[i] < CFG["owl_score"]:
                break
            if all(_iou(bx[i], bx[j]) < CFG["owl_nms_iou"] for j in keep):
                keep.append(i)
        return [(bx[i], float(sc[i])) for i in keep]

    def segment(self, frames, boxes):
        """frame-0 boxes per object -> masks [n_obj, T, H, W] bool (SAM2.1 propagation)."""
        torch = self.torch
        from PIL import Image
        tmp = tempfile.mkdtemp(prefix="srm_malt_", dir="/tmp")
        try:
            for i, f in enumerate(frames):
                Image.fromarray(f).save(os.path.join(tmp, f"{i:05d}.jpg"), quality=95)
            masks = np.zeros((len(boxes), len(frames)) + frames.shape[1:3], bool)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                st = self.sam.init_state(video_path=tmp, offload_video_to_cpu=True)
                for oi, b in enumerate(boxes):
                    self.sam.add_new_points_or_box(st, frame_idx=0, obj_id=oi, box=b)
                for fi, oids, logits in self.sam.propagate_in_video(st, start_frame_idx=0):
                    for j, oi in enumerate(oids):
                        masks[oi, fi] = (logits[j, 0] > 0).cpu().numpy()
                self.sam.reset_state(st)
            return masks
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def measure(self, video_path, task, scene, video_id=None, fps=FPS, init_override=None):
        """init_override: {role: (x_px, y_px)} replaces the program's projected frame-0 position of a role for the detection step ONLY (selection
        and the v2 fallback box); geometry still uses the program. For the pre-freeze negative controls (wrong box / wrong object); never set in a run."""
        from .sim import simulate
        t0 = time.time()
        phen = task["phenomenon"]
        out = {"video_id": video_id or os.path.basename(video_path), "measure_version": MEASURE_VERSION,
               "malt_code": os.environ.get("SRM_COMMIT"), "phenomenon": phen, "quantities": {}, "events": [],
               "checks": {}}
        if fps != FPS:
            out["fps"] = fps
        frames = read_video(video_path)
        T, H, W = frames.shape[:3]
        roles = ROLES[phen]
        vis = {o["id"]: o for o in task["objects"]}
        prog = {o["id"]: o for o in scene["objects"]}
        cam = scene["camera"]
        if any(r not in prog or prog[r].get("shape") != "sphere" for r in roles):
            return _unmeasurable(out, phen, "a role is not a sphere of the program", t0)
        sim = simulate(scene, phen) if (fps, T) == (FPS, FRAMES) else simulate(scene, phen, fps=fps, frames=T)
        if not sim.get("ok"):
            return _unmeasurable(out, phen, "the program does not simulate", t0)
        # ---- detection on frame 0, roles by nearest projected initial position
        p_init = {r: project(np.asarray(prog[r]["init"]["pos"], float), cam, W, H)[0] for r in roles}
        d_init = {r: float(sphere_px_diameter(np.asarray(prog[r]["init"]["pos"], float), float(prog[r]["size"]["radius"]), cam, W)) for r in roles}
        if init_override:
            p_init = {r: np.asarray(init_override.get(r, p_init[r]), float) for r in roles}
        cands, sel = {}, {}
        for r in roles:
            n = noun_of(vis[r]["query"])
            if n not in cands:
                cands[n] = self.detect(frames[0], n)
        taken, boxes = set(), []
        for r in roles:
            n = noun_of(vis[r]["query"])
            best = None
            for ci, (b, s) in enumerate(cands[n]):
                if (n, ci) in taken:
                    continue
                c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
                dist = float(np.linalg.norm(c - p_init[r]))
                if best is None or dist < best[0]:
                    best = (dist, ci, b, s)
            if CFG["init_box"] and (best is None or best[0] > CFG["init_far_diam"] * d_init[r]):
                # v2: the program's projected frame-0 box initialises the object (SAM2 box prompt); size and track still come from the real mask
                cx, cy = float(p_init[r][0]), float(p_init[r][1])
                hd = d_init[r] / 2
                b = np.array([max(cx - hd, 0.0), max(cy - hd, 0.0), min(cx + hd, W - 1.0), min(cy + hd, H - 1.0)])
                boxes.append(b)
                sel[r] = {"noun": n, "source": "program_box", "owl_nearest_px": None if best is None else round(best[0], 1),
                          "box": [round(float(x), 1) for x in b]}
                continue
            if best is None:
                out["selection"] = {"candidates": {k: len(v) for k, v in cands.items()}, "roles": sel}
                return _unmeasurable(out, phen, f"no {n} found in the first frame", t0)
            taken.add((n, best[1]))
            boxes.append(best[2])
            sel[r] = {"noun": n, "score": round(best[3], 4), "dist_px": round(best[0], 1),
                      "box": [round(float(x), 1) for x in best[2]]}
        out["selection"] = {"candidates": {k: len(v) for k, v in cands.items()}, "roles": sel}
        masks = self.segment(frames, boxes)
        for oi, r in enumerate(roles):          # v2: a program-box initialisation must land on a disc of about the predicted size
            if sel[r].get("source") != "program_box":
                continue
            m0 = masks[oi, 0]
            a0 = int(m0.sum())
            lo, hi = CFG["init_area_ratio"]
            if a0 < CFG["min_area_px"]:
                return _unmeasurable(out, phen, f"program box found no object for {r} in the first frame", t0)
            ys, xs = np.nonzero(m0)
            ratio = a0 / (np.pi * (d_init[r] / 2) ** 2)
            dc = float(np.hypot(xs.mean() + CFG["px_center"] - p_init[r][0], ys.mean() + CFG["px_center"] - p_init[r][1])) / d_init[r]
            sel[r].update(mask_area_ratio=round(float(ratio), 3), centroid_off_diam=round(dc, 3))
            if not (lo <= ratio <= hi) or dc > CFG["init_cent_diam"]:
                return _unmeasurable(out, phen, f"program box did not give a ball-sized object for {r} (area ratio {ratio:.2f}, centroid off {dc:.2f} d)", t0)
        # ---- per-frame centroid / size
        origin = np.asarray(cam["pos"], float)
        allpos = np.concatenate([np.asarray(sim["states"][r]["pos"], float) for r in roles])
        e_u, ext = horizontal_dir(allpos[:, :2] - allpos[:, :2].mean(0))
        right = basis(cam["pos"], cam["look_at"])[1]
        if e_u is None or ext < CFG["flat_extent_m"]:
            e_u = np.array([right[0], right[1]]) / np.linalg.norm(right[:2])
        e_u = np.array([e_u[0], e_u[1], 0.0])
        if e_u @ right < 0:
            e_u = -e_u
        t = np.arange(T) / fps
        tracks_w, tracks_px, diam, geo, size, zr, reproj = {}, {}, {}, {}, {}, {}, {}
        size21 = {}
        for oi, r in enumerate(roles):
            rad = float(prog[r]["size"]["radius"])
            diam[r] = 2 * rad
            spos = np.asarray(sim["states"][r]["pos"], float)
            svel = np.asarray(sim["states"][r]["vel"], float)
            px = np.full((T, 2), np.nan)
            area = np.full(T, np.nan)
            inner = np.zeros(T, bool)
            clean = np.zeros(T, bool)       # v2.1 only
            for f in range(T):
                m = masks[oi, f]
                a = int(m.sum())
                if a < CFG["min_area_px"]:
                    continue
                ys, xs = np.nonzero(m)
                px[f] = (xs.mean() + CFG["px_center"], ys.mean() + CFG["px_center"])
                area[f] = a
                b = CFG["border_px"]
                inner[f] = not (xs.min() < b or ys.min() < b or xs.max() >= W - b or ys.max() >= H - b)
                if CFG["v21"]:
                    dm_ = _dilate(m, CFG["size_dilate_px"]); yd, xd = np.nonzero(dm_)
                    other = any(masks[oj, f][dm_].any() for oj in range(len(roles)) if oj != oi)
                    clean[f] = (not other) and not (xd.min() < b or yd.min() < b or xd.max() >= W - b or yd.max() >= H - b)
            X = np.full((T, 3), np.nan)
            ang = np.full(T, np.nan)
            segs = segments(spos[:T], svel[:T], rad, fps)
            seg_log = []
            ok = np.isfinite(px[:, 0])
            for (s, e, kind) in segs:
                p0, n, how = plane_of(spos[s:e + 1], kind, rad, cam)
                idx = np.arange(s, e + 1)
                idx = idx[ok[idx]]
                if len(idx):
                    X[idx], ang[idx] = intersect(origin, rays(cam, px[idx], W, H), p0, n)
                seg_log.append({"frames": [int(s), int(e)], "kind": kind, "plane": how, "n_tracked": int(len(idx)),
                                "angle_med_deg": round(float(np.nanmedian(ang[idx])), 2) if len(idx) else None})
            geo[r] = seg_log
            # world track: u along the shared horizontal axis, v = z (up)
            tracks_w[r] = np.stack([X @ e_u, X[:, 2]], 1)
            tracks_px[r] = px
            # apparent-size check (frames not touching the border)
            fin = inner & np.isfinite(X[:, 0])
            if fin.sum():
                dm = 2 * np.sqrt(area[fin] / np.pi)
                dp = np.array([sphere_px_diameter(x, rad, cam, W) for x in X[fin]])
                rr = dm / dp
                size[r] = {"n": int(fin.sum()), "med_abs_dev": round(float(np.median(np.abs(rr - 1))), 4),
                           "med_ratio": round(float(np.median(rr)), 4)}
            else:
                size[r] = {"n": 0, "med_abs_dev": None, "med_ratio": None}
            if CFG["v21"]:
                fin21 = clean & np.isfinite(X[:, 0])
                use, src = (fin21, "clean") if fin21.sum() >= CFG["size_min_frames"] else (fin, "fallback_v2")
                if use.sum():
                    dm21 = 2 * np.sqrt(area[use] / np.pi)
                    dp21 = np.array([sphere_px_diameter(x, rad, cam, W) for x in X[use]])
                    r21 = dm21 / dp21; dpm = float(np.median(dp21))
                    size21[r] = {"n": int(use.sum()), "source": src, "n_clean": int(fin21.sum()), "med_abs_dev": round(float(np.median(np.abs(r21 - 1))), 4),
                                 "med_ratio": round(float(np.median(r21)), 4), "d_pred_med_px": round(dpm, 2), "tol": round(CFG["size_max_dev"] + CFG["size_tol_px"] / dpm, 4)}
                else:
                    size21[r] = {"n": 0, "source": src, "n_clean": 0, "med_abs_dev": None, "med_ratio": None, "d_pred_med_px": None, "tol": None}
            # reported only: (z - r) / r on ground segments and simulated contact frames
            gf = np.zeros(T, bool)
            for (s, e, kind) in segs:
                if kind == "ground":
                    gf[s:e + 1] = True
            gf |= np.abs(spos[:T, 2] - rad) <= max(CFG["ground_tol_frac"] * rad, 1e-3)
            gf &= np.isfinite(X[:, 2])
            zr[r] = {"n": int(gf.sum()), "med_rel": round(float(np.median((X[gf, 2] - rad) / rad)), 4) if gf.any() else None}
            reproj[r] = _reproj_ballistic(X, px, segs, cam, W, H, t)
        res = fits.fit(phen, t, tracks_w, scale=1.0, diam=diam, fps=fps)
        win = res.get("window") or [0, T - 1]
        cov = float(np.mean([np.isfinite(tracks_w[r][win[0]:win[1] + 1, 0]).mean() for r in roles]))
        poor = [(r, sg["frames"], sg["angle_med_deg"]) for r in roles for sg in geo[r]
                if sg["angle_med_deg"] is not None and sg["frames"][1] >= win[0] and sg["frames"][0] <= win[1]
                and sg["angle_med_deg"] < CFG["min_ray_plane_deg"]]
        chk = [r for r in roles if size[r]["n"] >= CFG["size_min_frames"]]
        cam_bad_v2 = [r for r in chk if size[r]["med_abs_dev"] > CFG["size_max_dev"]]
        if CFG["v21"]:   # flagged by v2.1 = flagged by v2 AND still outside the v2.1 tolerance on the v2.1 frame set (never stricter than v2)
            cam_bad = [r for r in cam_bad_v2 if size21[r]["n"] >= CFG["size_min_frames"] and size21[r]["med_abs_dev"] > size21[r]["tol"]]
        else:
            cam_bad = cam_bad_v2
        camera_check = "uncheckable" if not chk else ("mismatch" if cam_bad else "ok")
        out["checks"] = {"track_coverage": round(cov, 3), "fit_r2": round(float(res["r2"]), 4), "window": win,
                         "geometry": geo, "poor_geometry_segments": len(poor), "size": size,
                         "camera_check": camera_check, "z_minus_r": zr, "reproj_px": reproj,
                         **({"size_v21": size21, "camera_check_v2": ("uncheckable" if not chk else ("mismatch" if cam_bad_v2 else "ok"))} if CFG["v21"] else {}),
                         "u_axis": [round(float(x), 6) for x in e_u[:2]]}
        out["events"] = res.get("events", [])
        reason = ""
        if res["status"] != "ok":
            reason = res["reason"]
        elif poor:
            reason = f"poor geometry: ray-plane angle {poor[0][2]:.1f} deg < {CFG['min_ray_plane_deg']:g} ({poor[0][0]})"
        elif cam_bad:
            dv, tl = (size21[cam_bad[0]]["med_abs_dev"], size21[cam_bad[0]]["tol"]) if CFG["v21"] else (size[cam_bad[0]]["med_abs_dev"], CFG["size_max_dev"])
            reason = f"camera mismatch: apparent size off by {dv:.0%} ({cam_bad[0]}, > {tl:.0%})"
        elif cov < CFG["coverage"]:
            reason = f"object lost in {100 * (1 - cov):.0f}% of the fitted frames"
        elif res["r2"] < r2_floor(phen):
            reason = f"trajectory does not fit the expected motion (R²={res['r2']:.3f})"
        conf = min(1.0, cov) * float(np.clip((res["r2"] - r2_floor(phen)) / (1 - r2_floor(phen)), 0, 1))
        status = "unmeasurable" if reason else "ok"
        for q in PRIMARY[phen]:
            val = res["quantities"].get(q)
            out["quantities"][q] = {"value": val, "unit": "", "sigma": None, "confidence": round(conf, 3),
                                    "status": status if val is not None else "unmeasurable", "reason": reason}
        out["secondary"] = res.get("secondary", {})
        out["tracks_world"] = {r: np.round(tracks_w[r], 5).tolist() for r in roles}
        out["tracks_px"] = {r: np.round(tracks_px[r], 2).tolist() for r in roles}
        out["wall_s"] = round(time.time() - t0, 1)
        return out


def _reproj_ballistic(X, px, segs, cam, W, H, t):
    """reported only: per airborne segment with >= 5 tracked frames, fit u, y linear and z quadratic in t (world),
    reproject and compare with the tracked centroids; median px over those frames (None if no such segment)."""
    errs = []
    for (s, e, kind) in segs:
        if kind != "air":
            continue
        idx = np.arange(s, e + 1)
        idx = idx[np.isfinite(X[idx, 0])]
        if len(idx) < 5:
            continue
        fit = np.stack([np.polyval(np.polyfit(t[idx], X[idx, k], 1 if k < 2 else 2), t[idx]) for k in range(3)], 1)
        errs.extend(np.linalg.norm(project(fit, cam, W, H)[0] - px[idx], axis=1).tolist())
    return round(float(np.median(errs)), 3) if errs else None


def _unmeasurable(out, phen, reason, t0):
    for q in PRIMARY[phen]:
        out["quantities"][q] = {"value": None, "unit": "", "sigma": None, "confidence": 0.0,
                                "status": "unmeasurable", "reason": reason}
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    if a.cfg:
        load_cfg(a.cfg if os.path.isabs(a.cfg) else os.path.join(os.path.dirname(os.path.dirname(__file__)), a.cfg))
    i, n = map(int, a.shard.split("/"))
    items = [json.loads(l) for l in open(a.items) if l.strip()][i::n]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["video_id"] for l in open(a.out) if l.strip()}
    m = AltMeasurer()
    with open(a.out, "a") as fh:
        for it in items:
            if it["video_id"] in done:
                continue
            task = json.load(open(it["task"]))
            try:
                rec = m.measure(it["path"], task, load_scene(it["scene"]), video_id=it["video_id"], fps=it.get("fps", FPS),
                                init_override=it.get("init_override"))
            except Exception as e:      # one bad clip must not stop the shard; logged as unmeasurable with the error
                rec = _unmeasurable({"video_id": it["video_id"], "measure_version": MEASURE_VERSION,
                                     "phenomenon": task["phenomenon"], "quantities": {}, "checks": {}},
                                    task["phenomenon"], f"error: {type(e).__name__}: {e}", time.time())
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
    print("MALT_DONE", i, len(items), flush=True)


if __name__ == "__main__":
    main()
