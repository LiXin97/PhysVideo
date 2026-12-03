"""T-measure (PLAN §1.4, §3): measure the task's primary quantities from a finished video only.

Reads only the video and the task's visible object list (query noun, diameter); never the simulation or program.
Pipeline: GroundingDINO (first frames, re-detect once when lost) -> SAM2.1 video masks -> per-frame centroid and
equivalent diameter -> CoTracker3 background tracks for camera motion -> ruler (task diameter / median px diameter)
-> srm.fits (same fits T-sim uses) -> confidence and status.

Batch CLI (one process per GPU):
  python -m srm.measure --items items.jsonl --out results_<k>.jsonl --shard k/n
  items.jsonl: {"video_id", "path", "task": <visible task json path>[, "fps": 24]} ; resumable (done video_ids skipped)
Thresholds live in THRESH and are frozen with MEASURE_VERSION after calibration on the development set (EXP-001 D).

Frame rate (EXP-009, D-093/D-094): measure(..., fps=) / --fps / an item's "fps" give the clip's frame rate (default
consts.FPS = 16: every output byte unchanged). The frame count is the clip's own length (T = len(frames)). The time
axis is k / fps; every frame window below and in fits.py is defined at 16 fps and converted with fits.nfr() to the same
time span; the camera threshold (px per frame at 16 fps) becomes THRESH["camera_px_per_frame"] * 16 / fps. Records of a
non-default rate carry "fps" (and checks.camera_threshold_px_per_frame); 16 fps records have no new key.
"""
import argparse
import itertools
import json
import os
import shutil
import tempfile
import time

import numpy as np

from . import fits
from .consts import FPS, PRIMARY
from .fits import nfr

MEASURE_VERSION = "m0.1-dev"           # becomes "m0.1" when thresholds are frozen
# Directory holding the third-party model weights (SAM 2.1, CoTracker3, ...). Download them yourself and
# point SRM_MODELS_ROOT at the directory; see README.
MODELS = os.environ.get("SRM_MODELS_ROOT", "<MODELS_ROOT>")
THRESH = {
    "box": 0.30, "text": 0.25,            # GroundingDINO
    "camera_px_per_frame": 2.0,           # PLAN §3.2
    "ruler_cv": 0.15,                      # PLAN §3.3
    "coverage": 0.8,                       # PLAN §3.5
    "r2": {"freefall": 0.98, "projectile": 0.98, "bounce": 0.95, "pendulum": 0.90, "collision": 0.95},
    "border_px": 2,                        # masks touching the border are dropped (partial objects)
    "min_area_px": 12,
    # object selection (D-015 A2): "top1" = highest DINO score; "motion" = among the top n_cand candidates take the
    # moving ones (max centroid displacement >= max(3 px, static_frac x diameter)), highest score first; if fewer
    # than needed move, fill with the highest-scoring static ones. Candidates and the choice are logged either way.
    "select": "motion", "n_cand": 3, "static_frac": 0.5,
    # ruler (D-015 B1): SAM masks come out ~1 px wider than the rendered silhouette; subtracted from the
    # equivalent diameter. Estimated on the (re-rendered) development set D, frozen in the cfg file.
    "px_offset": 0.0,
    # m0.1.2: with several roles, a later role skips candidates whose detection box overlaps an already chosen one by
    # IoU > distinct_iou (two roles must be two objects). None = off (m0.1 / m0.1.1 behaviour).
    "distinct_iou": None,
    # m0.1.3: phenomena whose two roles are chosen from the pooled candidates of both nouns and assigned by motion
    # order (the ball moving first is ball1, the one at rest before contact is ball2), as for same-noun pairs.
    # None = roles follow noun order (m0.1 .. m0.1.2).
    "motion_roles": None,
    # re-detection pass (objects lost >= 3 frames): only fill a role's empty frame if the re-detected mask overlaps no
    # other role's mask in that frame by IoU > distinct_iou (a struck ball that left the frame was filled with the
    # bob's mask, which broke the ruler; C2 dev check). None = off.
    "redetect_distinct": None,
    # m0.1.4 (D-024, PLAN v0.2.5 §3.2): camera motion = |(x, y)| of per-axis SIGNED median shifts inside the fit window.
    # Primary estimate per axis: 1-D background intensity profiles (y: row profile over the columns no object ever
    # covers; x: column profile over the rows no object ever covers; object masks of all frames widened by
    # profile_margin_diam x the median object diameter). An axis with < profile_min_lines lines left, or a profile
    # std < profile_min_contrast (grey levels), uses the CoTracker background tracks' signed per-frame median instead.
    # None = m0.1 .. m0.1.3 behaviour (median over frames of the per-frame median |track displacement|).
    "camera_mode": None,
    "profile_min_lines": 20, "profile_margin_diam": 1.0, "profile_min_contrast": 0.5, "profile_max_shift": 15.0,
    # m0.2 (EXP-005), event chains only (CHAIN phenomena; every other phenomenon keeps the greedy per-query choice):
    # "joint" = one candidate per query chosen jointly, maximising (number of moving objects, summed DINO score) over
    # all tuples of pairwise-distinct objects (IoU <= distinct_iou), instead of query by query in object order (the
    # greedy choice gave a colour query its top-scoring but wrong-coloured ball and left the right one to a later
    # query: on the chaintrain tuning pool 5 role swaps, and 5 clips left with no separate object for the last query,
    # reported as 'found fewer than 3'). Roles still follow the task's object list (colour + noun).
    # None = greedy (m0.1 .. m0.1.4).
    "assign": None,
}
ROLES = {"freefall": ["ball1"], "projectile": ["ball1"], "bounce": ["ball1"], "pendulum": ["bob"],
         "collision": ["ball1", "ball2"], "projectile_bounce": ["ball1"], "pendulum_collision": ["ball1", "ball2"],
         "collision_projectile": ["ball1", "ball2"],
         "ramp_box": ["ball1", "box1"], "ball_chain": ["ball1", "ball2", "ball3"]}   # m0.2 event chains (EXP-005)
CHAIN = ("ramp_box", "ball_chain")


# composite phenomena are fitted by a single-phenomenon fit (fits.FITS) and use that fit's R² floor (m0.1.1)
R2_BASE = {"projectile_bounce": "bounce", "pendulum_collision": "collision", "collision_projectile": "collision"}


def r2_floor(phen):
    return THRESH["r2"][R2_BASE.get(phen, phen)]


def read_video(path):
    import imageio.v3 as iio
    v = iio.imread(path, plugin="pyav") if path.endswith(".mp4") else iio.imread(path)
    return np.asarray(v)[..., :3]


def noun_of(query):
    return query.split("(")[0].strip()


class Measurer:
    def __init__(self, device="cuda", sam2_cfg="configs/sam2.1/sam2.1_hiera_l.yaml",
                 sam2_ckpt=f"{MODELS}/sam2.1-hiera-large/sam2.1_hiera_large.pt",
                 dino=f"{MODELS}/grounding-dino-base", cotracker=f"{MODELS}/cotracker3/scaled_offline.pth"):
        import torch
        from sam2.build_sam import build_sam2_video_predictor
        from transformers import AutoProcessor, GroundingDinoForObjectDetection
        self.torch, self.device = torch, device
        self.sam = build_sam2_video_predictor(sam2_cfg, sam2_ckpt, device=device)
        self.dproc = AutoProcessor.from_pretrained(dino)
        self.dino = GroundingDinoForObjectDetection.from_pretrained(dino).to(device).eval()
        from cotracker.predictor import CoTrackerPredictor
        self.cot = CoTrackerPredictor(checkpoint=cotracker, offline=True, window_len=60).to(device).eval()

    # ------------------------------------------------------------------ detection
    def detect(self, frame, noun, k=1):
        torch = self.torch
        from PIL import Image
        im = Image.fromarray(frame)
        inp = self.dproc(images=im, text=f"{noun.lower()}.", return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.dino(**inp)
        res = self.dproc.post_process_grounded_object_detection(out, inp.input_ids, threshold=THRESH["box"],
                                                                text_threshold=THRESH["text"],
                                                                target_sizes=[im.size[::-1]])[0]
        boxes, scores = res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()
        order = np.argsort(-scores)
        keep = []
        for i in order:      # greedy NMS so two balls of the same noun are kept separately
            if all(_iou(boxes[i], boxes[j]) < 0.3 for j in keep):
                keep.append(i)
            if len(keep) == k:
                break
        return [(boxes[i], float(scores[i])) for i in keep]

    # ------------------------------------------------------------------ segmentation
    def segment(self, frames, boxes_at):
        """boxes_at: {frame_idx: [box per object]} -> masks [n_obj, T, H, W] bool"""
        torch = self.torch
        T = len(frames)
        tmp = tempfile.mkdtemp(prefix="srm_sam_", dir="/tmp")
        try:
            from PIL import Image
            for i, f in enumerate(frames):
                Image.fromarray(f).save(os.path.join(tmp, f"{i:05d}.jpg"), quality=95)
            n_obj = max(len(b) for b in boxes_at.values())
            masks = np.zeros((n_obj, T) + frames.shape[1:3], bool)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                st = self.sam.init_state(video_path=tmp, offload_video_to_cpu=True)
                for fi, bxs in boxes_at.items():
                    for oi, b in enumerate(bxs):
                        self.sam.add_new_points_or_box(st, frame_idx=fi, obj_id=oi, box=b)
                start = min(boxes_at)
                for rev in (False, True):
                    if rev and start == 0:
                        continue
                    for fi, oids, logits in self.sam.propagate_in_video(st, start_frame_idx=start, reverse=rev):
                        for j, oi in enumerate(oids):
                            masks[oi, fi] = (logits[j, 0] > 0).cpu().numpy()
                self.sam.reset_state(st)
            return masks
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # ------------------------------------------------------------------ camera motion
    def camera_motion(self, frames, obj_masks):
        """m0.1 .. m0.1.3 statistic: median over frames of the per-frame median |background track displacement|."""
        tr, vi = self.camera_tracks(frames, obj_masks)
        return _tracker_stat(tr, vi)

    def camera_tracks(self, frames, obj_masks):
        """CoTracker3 tracks [T, N, 2] and visibility [T, N] of a background grid (first-frame masks eroded); None
        when fewer than 10 background points."""
        torch = self.torch
        T, H, W = frames.shape[:3]
        bg = ~obj_masks.any(0)[0]
        import cv2
        bg = cv2.erode(bg.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        ys, xs = np.mgrid[16:H - 16:24, 16:W - 16:24]
        pts = [(x, y) for x, y in zip(xs.ravel(), ys.ravel()) if bg[y, x]]
        if len(pts) < 10:
            return None, None
        q = torch.tensor([[0.0, x, y] for x, y in pts], device=self.device)[None]
        vid = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].float().to(self.device)
        with torch.no_grad():
            tracks, vis = self.cot(vid, queries=q)
        return tracks[0].cpu().numpy(), vis[0].cpu().numpy() > 0.5      # [T, N, 2], [T, N]

    # ------------------------------------------------------------------ object selection
    def select_objects(self, frames, nouns, pool=False, fps=FPS, joint=False):
        """-> {"masks": [k, T, H, W] bool or None, "log": {...}}. Detect up to n_cand candidates per object in the
        first frames (first 12 at 16 fps) that show enough of them, segment all candidates, then choose per
        THRESH["select"] (joint: m0.2 event chains, see THRESH["assign"] and _choose)."""
        T = len(frames)
        k = len(nouns)
        same = len(set(nouns)) == 1
        nc = max(int(THRESH["n_cand"]), k)
        groups, fi = None, None
        hits = [0] * k               # joint only (logged on failure): frames in which each query found >= 1 box
        for f in range(0, min(T, nfr(12, fps))):
            if same:
                det = self.detect(frames[f], nouns[0], nc)
                if len(det) >= k:
                    groups, fi = [det], f
                    break
            else:            # different nouns: candidates per object, object order = role order
                det = [self.detect(frames[f], nn, int(THRESH["n_cand"])) for nn in nouns]
                if all(len(d) >= 1 for d in det):
                    groups, fi = det, f
                    break
                hits = [h + (len(d) >= 1) for h, d in zip(hits, det)]
        log = {"mode": THRESH["select"], "frame": fi, "candidates": [], "chosen": []}
        if groups is None:
            if joint and not same:
                log["query_hit_frames"] = dict(zip(nouns, hits))
            return {"masks": None, "log": log}
        flat = [(g, b, sc) for g, d in enumerate(groups) for b, sc in d]
        allm = self.segment(frames, {fi: [b for _, b, _ in flat]})
        info = []
        for j, (g, b, sc) in enumerate(flat):
            cs, ds = [], []
            for f in range(T):
                a = allm[j, f].sum()
                if a >= THRESH["min_area_px"]:
                    ys, xs = np.nonzero(allm[j, f])
                    cs.append((xs.mean(), ys.mean()))
                    ds.append(2 * np.sqrt(a / np.pi))
            mot = float(max(np.hypot(c[0] - cs[0][0], c[1] - cs[0][1]) for c in cs)) if cs else 0.0
            dia = float(np.median(ds)) if ds else 0.0
            moving = bool(cs) and mot >= max(3.0, THRESH["static_frac"] * dia)
            info.append({"group": g, "box": [round(float(x), 1) for x in b], "score": round(sc, 3),
                         "motion_px": round(mot, 1), "diam_px": round(dia, 1), "moving": moving})
        log["candidates"] = info
        chosen = _choose(flat, info, k, same, pool, joint=joint)
        log["chosen"] = chosen
        if len(chosen) < k:          # only with distinct_iou: no separate object left for a role
            log["missing_role"] = True
            return {"masks": None, "log": log}
        if (same or pool) and k == 2:          # keep score order inside the chosen pair; roles are assigned later by motion
            chosen = sorted(chosen, key=lambda i: -info[i]["score"])
        return {"masks": allm[chosen], "log": log}

    # ------------------------------------------------------------------ main entry
    def measure(self, video_path, task, video_id=None, thumbnails_dir=None, fps=FPS):
        t0 = time.time()
        if fps == FPS:
            fps = FPS            # 16.0 -> 16: the default path keeps its exact int arithmetic
        phen = task["phenomenon"]
        objs = task["objects"]
        out = {"video_id": video_id or os.path.basename(video_path), "measure_version": MEASURE_VERSION,
               "phenomenon": phen, "quantities": {}, "events": [], "checks": {}, "thumbnails": None}
        if fps != FPS:
            out["fps"] = fps
        frames = read_video(video_path)
        T, H, W = frames.shape[:3]
        nouns = [noun_of(o["query"]) for o in objs]
        noun = nouns[0]
        k = len(objs)
        same = len(set(nouns)) == 1
        pooled = bool(THRESH.get("motion_roles")) and phen in THRESH["motion_roles"] and k == 2 and not same
        joint = THRESH.get("assign") == "joint" and phen in CHAIN
        sel = (self.select_objects(frames, nouns, pool=pooled, fps=fps, joint=True) if joint else
               self.select_objects(frames, nouns, pool=pooled, fps=fps))
        out["selection"] = {**sel["log"], **({"pooled_roles": True} if pooled else {})}
        if sel["masks"] is None:
            if joint and sel["log"].get("missing_role"):
                return self._unmeasurable(out, phen, f"no {k} separate objects among the candidates of "
                                                     f"{sorted(set(nouns))}", t0)
            return self._unmeasurable(out, phen, f"found fewer than {k} of {sorted(set(nouns))} in the first frames", t0)
        masks = sel["masks"]
        # one re-detection pass for objects lost for >=3 consecutive frames (at 16 fps)
        nl = nfr(3, fps)
        lost = [(oi, f) for oi in range(k) for f in range(T - nl + 1) if not masks[oi, f:f + nl].any(axis=(1, 2)).any()]
        if lost:
            f = lost[0][1]
            det = self.detect(frames[f], noun, k) if same else [d for nn in nouns for d in self.detect(frames[f], nn, 1)]
            if len(det) == k:
                cent = [_centroid(masks[oi, f - 1]) if f > 0 else None for oi in range(k)]
                boxes = _match_boxes([d[0] for d in det], cent)
                masks2 = self.segment(frames, {f: boxes})
                for oi in range(k):
                    gone = ~masks[oi].any(axis=(1, 2))
                    if THRESH.get("redetect_distinct") and k > 1:
                        for g in np.nonzero(gone)[0]:
                            m2 = masks2[oi, g]
                            for oj in range(k):
                                if oj != oi and masks[oj, g].any():
                                    inter = np.logical_and(m2, masks[oj, g]).sum()
                                    uni = np.logical_or(m2, masks[oj, g]).sum()
                                    if uni and inter / uni > THRESH["distinct_iou"]:
                                        gone[g] = False
                                        break
                    masks[oi][gone] = masks2[oi][gone]
        uv, dpx = {}, {}
        for oi in range(k):
            c = np.full((T, 2), np.nan)
            d = np.full(T, np.nan)
            for f in range(T):
                m = masks[oi, f]
                a = m.sum()
                if a < THRESH["min_area_px"]:
                    continue
                ys, xs = np.nonzero(m)
                b = THRESH["border_px"]
                if xs.min() < b or ys.min() < b or xs.max() >= W - b or ys.max() >= H - b:
                    continue
                c[f] = (xs.mean(), -ys.mean())          # v axis up
                d[f] = 2 * np.sqrt(a / np.pi) - THRESH["px_offset"]
            uv[oi], dpx[oi] = c, d
        # role assignment
        roles = ROLES[phen]
        if k == 2 and (same or pooled):
            n12, n4 = nfr(12, fps), nfr(4, fps)          # first 12 / 4 frames at 16 fps
            mv = [np.nanmax(np.abs(uv[oi][:n12, 0] - np.nanmedian(uv[oi][:n4, 0])))
                  if np.isfinite(uv[oi][:n12, 0]).sum() >= n4 else 0 for oi in range(2)]
            order = [int(np.argmax(mv)), 1 - int(np.argmax(mv))]          # incoming ball moves first
        else:
            order = list(range(k))
        tracks = {r: uv[order[i]] for i, r in enumerate(roles)}
        diam_px = {r: float(np.nanmedian(dpx[order[i]])) for i, r in enumerate(roles)}
        diam_m = {o["id"]: o.get("diameter_m") for o in objs}      # m0.2: a box (size_m) is not a ruler
        # ruler (PLAN §3.3)
        scales, cvs = [], []
        for i, r in enumerate(roles):
            dd = dpx[order[i]]
            dd = dd[np.isfinite(dd)]
            if len(dd) >= 5 and diam_m.get(r):
                scales.append(diam_m[r] / np.median(dd))
                cvs.append(float(np.std(dd) / np.mean(dd)))
        if not scales:
            return self._unmeasurable(out, phen, "object lost in most frames", t0)
        scale = float(np.mean(scales))
        ruler_cv = float(max(cvs))
        trk, vis = self.camera_tracks(frames, masks)
        cam_tracker = _tracker_stat(trk, vis)
        res = fits.fit(phen, np.arange(T) / fps, tracks, scale=scale, diam=diam_px, fps=fps)
        win = res.get("window") or [0, T - 1]
        if THRESH.get("camera_mode") == "profile":
            camx = camera_profile(frames, masks, win, trk, vis, max(diam_px.values()))
            cam = camx["camera_motion_px"]
        else:
            camx, cam = None, cam_tracker
        cov = float(np.mean([np.isfinite(tracks[r][win[0]:win[1] + 1, 0]).mean() for r in roles]))
        cam_thr = THRESH["camera_px_per_frame"] if fps == FPS else THRESH["camera_px_per_frame"] * FPS / fps
        out["checks"] = {"track_coverage": round(cov, 3), "camera_motion_px": round(cam, 2) if cam == cam else None,
                         **({"camera_motion_px_tracker": round(cam_tracker, 2) if cam_tracker == cam_tracker else None,
                             **{k_: v_ for k_, v_ in camx.items() if k_ != "camera_motion_px"}} if camx else {}),
                         "ruler_cv": round(ruler_cv, 3), "n_objects_found": k, "fit_r2": round(res["r2"], 4),
                         "scale_m_per_px": scale, "window": win,
                         "diam_px": {r: round(v, 2) for r, v in diam_px.items()}}
        if fps != FPS:
            out["checks"]["camera_threshold_px_per_frame"] = round(cam_thr, 4)
        out["events"] = res.get("events", [])
        reason = ""
        if res["status"] != "ok":
            reason = res["reason"]
        elif cam == cam and cam > cam_thr:
            reason = f"camera moving ({cam:.1f} px/frame)"
        elif cov < THRESH["coverage"]:
            reason = f"object lost in {100 * (1 - cov):.0f}% of the fitted frames"
        elif res["r2"] < r2_floor(phen):
            reason = f"trajectory does not fit the expected motion (R²={res['r2']:.3f})"
        if phen in CHAIN and res["status"] == "ok":       # m0.2: per-pair checks (EXP-005)
            chk = _chain_checks(phen, res, frames, {r: masks[order[i]] for i, r in enumerate(roles)}, diam_px, fps)
            out["checks"].update(chk["checks"])
            if not reason and chk["reason"]:
                reason = chk["reason"]
        conf = (min(1.0, cov) * float(np.clip((res["r2"] - r2_floor(phen)) / (1 - r2_floor(phen)), 0, 1))
                * float(np.clip(1 - ruler_cv / (2 * THRESH["ruler_cv"]), 0, 1)))
        status = "unmeasurable" if reason else "ok"
        for q in PRIMARY[phen]:
            val = res["quantities"].get(q)
            out["quantities"][q] = {"value": val, "unit": "", "sigma": None, "confidence": round(conf, 3),
                                    "status": status if val is not None else "unmeasurable", "reason": reason}
        out["secondary"] = res.get("secondary", {})
        if thumbnails_dir:
            out["thumbnails"] = _overlay(frames, tracks, thumbnails_dir, out["video_id"])
        out["tracks_px"] = {r: np.round(tracks[r], 2).tolist() for r in roles}
        if phen == "collision_projectile" and THRESH.get("c3_refit"):
            _c3_refit(out, fps)         # EXP-046 step 0 (10-21): C3 approach speed only, everything else untouched
        out["summary_for_agent"] = _summary(out)
        out["wall_s"] = round(time.time() - t0, 1)
        return out

    def _unmeasurable(self, out, phen, reason, t0):
        for q in PRIMARY[phen]:
            out["quantities"][q] = {"value": None, "unit": "", "sigma": None, "confidence": 0.0,
                                    "status": "unmeasurable", "reason": reason}
        out["summary_for_agent"] = f"unmeasurable: {reason}"
        out["wall_s"] = round(time.time() - t0, 1)
        return out


def _c3_refit(out, fps):
    """EXP-046 approach-speed refit (spec exp/queue/EXP-046.md; fit tools/exp046/fit_c3.py): corrected = m0.1.4 value * exp(b0 +
    b1 log r + b2 log n + b3 log v), r = checks.diam_px.ball1 / 2 (px), n = window frames, v = median ball1 centroid step inside the
    window (px / frame), all read from this clip's own stored output. Not applied (value stays m0.1.4, checks.c3_refit.applied false)
    when the quantity is not ok or any input is invalid. The m0.1.4 value is kept in checks.approach_speed_mps_raw."""
    q = out["quantities"].get("approach_speed_mps")
    if not q or q.get("status") != "ok" or q.get("value") is None:
        return
    ck = out["checks"]
    beta = THRESH["c3_refit"]["beta"]
    win = ck.get("window")
    d = (ck.get("diam_px") or {}).get("ball1")
    r = d / 2 if d else None
    n = (win[1] - win[0] + 1) if win else None
    v = None
    if win:
        seg = np.array(out["tracks_px"]["ball1"], dtype=float)[win[0]:win[1] + 1]
        st = np.linalg.norm(np.diff(seg, axis=0), axis=1)
        st = st[np.isfinite(st)]
        v = float(np.median(st)) if len(st) else None
    ok = fps == FPS and all(x is not None and np.isfinite(x) and x > 0 for x in (r, n, v))
    info = {"applied": bool(ok), "r_px": r, "n_frames": n, "v_px_per_frame": v}
    if ok:
        f = float(np.exp(beta[0] + beta[1] * np.log(r) + beta[2] * np.log(n) + beta[3] * np.log(v)))
        ck["approach_speed_mps_raw"] = q["value"]
        q["value"] = q["value"] * f
        info["factor"] = f
    ck["c3_refit"] = info


def _tracker_stat(tr, vi):
    """m0.1 .. m0.1.3 camera statistic (unsigned)."""
    if tr is None:
        return float("nan")
    T = tr.shape[0]
    d = np.linalg.norm(np.diff(tr, axis=0), axis=-1)    # [T-1, N]
    ok = vi[1:] & vi[:-1]
    per_frame = [np.median(d[t][ok[t]]) for t in range(T - 1) if ok[t].sum() >= 5]
    return float(np.median(per_frame)) if per_frame else float("nan")


def _shift_1d(a, b, maxs):
    """s (px, 0.1 steps) such that b(x) ~ a(x - s): content moved by +s. Mean squared difference on the overlap."""
    n = len(a)
    x = np.arange(n, dtype=np.float64)
    best, bs = np.inf, 0.0
    for s in np.arange(-maxs, maxs + 1e-6, 0.1):
        lo, hi = int(np.ceil(max(0.0, s))), int(np.floor(min(n - 1.0, n - 1 + s)))
        if hi - lo < n // 4:
            continue
        xs = x[lo:hi + 1]
        e = np.mean((b[lo:hi + 1] - np.interp(xs - s, x, a)) ** 2)
        if e < best:
            best, bs = e, s
    return float(bs)


def camera_profile(frames, masks, win, trk, vis, diam):
    """m0.1.4 camera motion (PLAN v0.2.5 §3.2). frames [T, H, W, 3]; masks [k, T, H, W]; win = fit window [a, b]."""
    T, H, W = frames.shape[:3]
    g = frames.astype(np.float32).mean(axis=-1)                       # [T, H, W] grey
    m = int(np.ceil(THRESH["profile_margin_diam"] * (diam if diam == diam else 0.0)))
    cover_c = masks.any(axis=(0, 1, 2))                               # columns any object ever covers
    cover_r = masks.any(axis=(0, 1, 3))                               # rows
    def widen(c):
        idx = np.nonzero(c)[0]
        w = np.zeros_like(c)
        for i in idx:
            w[max(0, i - m):i + m + 1] = True
        return w
    keep_c, keep_r = ~widen(cover_c), ~widen(cover_r)
    a, b = int(win[0]), int(win[1])
    pairs = [t for t in range(max(0, a), min(T - 1, b))] or list(range(T - 1))
    out = {"camera_axis_source": {}, "camera_axis_fallback": {}, "camera_xy": [None, None],
           "camera_lines_kept": {"x": int(keep_r.sum()), "y": int(keep_c.sum())}, "camera_profile_contrast": {}}
    vec = []
    for ax, name, keep in ((1, "x", keep_r), (0, "y", keep_c)):
        val, src, why = None, "tracker", None
        if keep.sum() >= THRESH["profile_min_lines"]:
            prof = np.median(g[:, :, keep], axis=2) if name == "y" else np.median(g[:, keep, :], axis=1)
            con = float(np.std(prof[0]))
            out["camera_profile_contrast"][name] = round(con, 3)
            if con >= THRESH["profile_min_contrast"]:
                sh = [_shift_1d(prof[t], prof[t + 1], THRESH["profile_max_shift"]) for t in pairs]
                val, src = float(np.median(sh)), "profile"
            else:
                why = "low_contrast"
        else:
            why = "few_lines"
        out["camera_axis_fallback"][name] = why          # why the tracker was used (None = profile)
        if val is None and trk is not None:
            d = np.diff(trk[..., 0 if name == "x" else 1], axis=0)    # [T-1, N]
            ok = vis[1:] & vis[:-1]
            pf = [np.median(d[t][ok[t]]) for t in pairs if ok[t].sum() >= 5]
            val = float(np.median(pf)) if pf else None
        out["camera_axis_source"][name] = src if val is not None else "none"
        out["camera_xy"][0 if name == "x" else 1] = None if val is None else round(val, 3)
        vec.append(0.0 if val is None else val)
    known = [v for v in out["camera_xy"] if v is not None]
    out["camera_motion_px"] = float(np.hypot(*vec)) if known else float("nan")
    out["bg_visible_first_last_frac"] = (round(float((vis[0] & vis[-1]).mean()), 3) if vis is not None else None)
    return out


def _choose(flat, info, k, same, pool, joint=False):
    """Candidate choice of Measurer.select_objects (pure: also replayed on CPU from the logged candidates).
    flat: [(group, box, score)], info: [{"moving": bool, "score": float, ...}] (same order). Returns the chosen
    candidate indices in role order (k of them, fewer only when distinct_iou leaves no separate object)."""
    def iou(i, j):
        a, b = flat[i][1], flat[j][1]
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix
        return ix / u if u > 0 else 0.0

    def order(idx):
        by_score = sorted(idx, key=lambda i: -info[i]["score"])
        if THRESH["select"] == "motion":
            mv = [i for i in by_score if info[i]["moving"]]
            st = [i for i in by_score if not info[i]["moving"]]
            by_score = mv + st
        return by_score

    def pick(idx, n, taken):
        by_score = order([i for i in idx if i not in taken])
        if THRESH.get("distinct_iou") is None:
            return by_score[:n]
        out, held = [], list(taken)
        for i in by_score:
            if len(out) == n:
                break
            if all(iou(i, j) <= THRESH["distinct_iou"] for j in held):
                out.append(i)
                held.append(i)
        return out

    if same or pool:     # pool: both nouns' candidates together, k distinct objects (roles assigned by motion)
        return pick(list(range(len(flat))), k, set())
    if joint:            # m0.2 event chains: one candidate per query, all queries at once (THRESH["assign"])
        dist = THRESH.get("distinct_iou")
        best, best_key = [], None
        per = [order([j for j in range(len(flat)) if flat[j][0] == g]) for g in range(k)]
        for tup in itertools.product(*per):
            if any(tup[a] == tup[b] or (dist is not None and iou(tup[a], tup[b]) > dist)
                   for a in range(k) for b in range(a + 1, k)):
                continue
            key = (sum(info[i]["moving"] for i in tup) if THRESH["select"] == "motion" else 0,
                   sum(info[i]["score"] for i in tup))
            if best_key is None or key > best_key:      # ties: the first tuple in per-query preference order
                best, best_key = list(tup), key
        return best
    chosen = []
    for g in range(k):
        chosen += pick([j for j in range(len(flat)) if flat[j][0] == g], 1, set(chosen))
    return chosen


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _centroid(m):
    ys, xs = np.nonzero(m)
    return (xs.mean(), ys.mean()) if len(xs) else None


def _match_boxes(boxes, cents):
    if len(boxes) == 1 or any(c is None for c in cents):
        return boxes
    bc = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
    d01 = np.hypot(*np.subtract(bc[0], cents[0])) + np.hypot(*np.subtract(bc[1], cents[1]))
    d10 = np.hypot(*np.subtract(bc[1], cents[0])) + np.hypot(*np.subtract(bc[0], cents[1]))
    return boxes if d01 <= d10 else boxes[::-1]


def _overlay(frames, tracks, d, vid):
    import cv2
    os.makedirs(d, exist_ok=True)
    T = len(frames)
    pick = np.linspace(0, T - 1, 8).astype(int)
    tiles = []
    for f in pick:
        im = frames[f].copy()
        for r, tr in tracks.items():
            for g in range(0, f + 1):
                if np.isfinite(tr[g, 0]):
                    cv2.circle(im, (int(tr[g, 0]), int(-tr[g, 1])), 2, (255, 0, 0), -1)
        tiles.append(cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2)))
    grid = np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:], 1)], 0)
    p = os.path.join(d, f"{vid}_overlay.jpg")
    cv2.imwrite(p, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    return p


def _chain_checks(phen, res, frames, masks, diam_px, fps=FPS):
    """m0.2 (EXP-005): (1) the struck object of every contact pair is at rest before its contact: median displacement
    from rest over the 8 frames before the start frame <= chain_premotion_frac x the start threshold, else
    unmeasurable (D-124: chain_premotion_frac may be a dict per phenomenon, null = check off for that phenomenon);
    (2) identity_swap_suspect (log only, never changes status): for each object of each contact, mean
    RGB inside its mask over frames [c-8, c-3] vs [c+3, c+8] differs by > swap_color_dist (D-042: appearance swap)."""
    sec, ev = res.get("secondary", {}), res.get("events", [])
    pairs = ([("box1", "box_premotion", fits.RAMP_BOX_THR_FRAC * diam_px["ball1"])] if phen == "ramp_box" else
             [("ball2", "ball2_premotion", fits.CHAIN_THR_FRAC * diam_px["ball2"]),
              ("ball3", "ball3_premotion", fits.CHAIN_THR_FRAC * diam_px["ball3"])])
    reason = ""
    pre = {}
    frac = THRESH["chain_premotion_frac"]
    frac = frac.get(phen) if isinstance(frac, dict) else frac
    for obj, key, thr in pairs:
        v = sec.get(key)
        pre[obj] = None if v is None or v != v else round(float(v), 3)
        if frac is not None and v is not None and v == v and v > frac * thr and not reason:
            reason = f"{obj} moving before its contact ({v:.2f} px from rest)"
    sus, det = False, []
    T = len(frames)
    (c8, c2), (c3, c9) = (nfr(8, fps), nfr(2, fps)), (nfr(3, fps), nfr(9, fps))   # windows in frames at 16 fps
    for e in ev:
        c = int(round(e["t"] * fps))
        for obj in e.get("pair", []):
            m = masks.get(obj)
            if m is None:
                continue
            col = []
            for a, b in ((c - c8, c - c2), (c + c3, c + c9)):
                px = [frames[f][m[f]] for f in range(max(0, a), min(T, b)) if m[f].sum() >= THRESH["min_area_px"]]
                col.append(np.concatenate(px).mean(0) if px else None)
            if col[0] is not None and col[1] is not None:
                dist = float(np.linalg.norm(col[0] - col[1]))
                det.append({"object": obj, "t": round(e["t"], 3), "rgb_change": round(dist, 1)})
                sus = sus or dist > THRESH["swap_color_dist"]
    return {"reason": reason, "checks": {"struck_premotion_px": pre, "identity_swap_suspect": sus,
                                         "identity_colour_change": det}}


def _summary(out):
    parts = []
    for q, v in out["quantities"].items():
        if v["status"] == "ok":
            parts.append(f"{q}={v['value']:.4g} (confidence {v['confidence']:.2f})")
        else:
            parts.append(f"{q}: unmeasurable ({v['reason']})")
    c = out["checks"]
    parts.append(f"tracked {100 * c.get('track_coverage', 0):.0f}% of fitted frames, camera motion "
                 f"{c.get('camera_motion_px')} px/frame, ruler CV {c.get('ruler_cv')}")
    return "; ".join(parts)


def load_cfg(path):
    """freeze point: a JSON {"version": "m0.1", "thresh": {...}} overrides THRESH / MEASURE_VERSION."""
    global MEASURE_VERSION
    cfg = json.load(open(path))
    THRESH.update(cfg["thresh"])
    MEASURE_VERSION = cfg["version"]
    fits.PEND_P05 = THRESH.get("pend_p05")      # m0.1.5p: arc-based pendulum period where m0.1.4 says "fewer than 1.5 periods"; absent = m0.1.4 behaviour


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=None, help="frozen threshold file, e.g. srm/m0.1.json")
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--thumbs", default=None)
    ap.add_argument("--fps", type=float, default=None,
                    help="clip frame rate for every item without its own 'fps' (default consts.FPS = 16)")
    a = ap.parse_args()
    if a.cfg:
        load_cfg(a.cfg)
    k, n = map(int, a.shard.split("/"))
    items = [json.loads(l) for i, l in enumerate(open(a.items)) if l.strip() and i % n == k]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["video_id"] for l in open(a.out) if l.strip()}
    items = [it for it in items if it["video_id"] not in done]
    m = Measurer()
    with open(a.out, "a") as f:
        for it in items:
            task = json.load(open(it["task"]))
            fps = it.get("fps") or a.fps or FPS
            try:
                r = m.measure(it["path"], task, it["video_id"], a.thumbs, fps=fps)
            except Exception as e:      # a crash on one video is recorded, not fatal for the batch
                r = {"video_id": it["video_id"], "error": repr(e)[:500], "measure_version": MEASURE_VERSION}
            r["task_id"] = task["task_id"]
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(json.dumps({"video_id": r["video_id"], "wall_s": r.get("wall_s"),
                              "q": {q: v.get("value") for q, v in r.get("quantities", {}).items()}}), flush=True)
    print("MEASURE_DONE", flush=True)


if __name__ == "__main__":
    main()
