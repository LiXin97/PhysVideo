"""m-o3 (EXP-096, third ruler; spec exp/queue/EXP-096.md). OWLv2-base detection + CoTracker3 point tracking + the human_quant
fits (o3_quant.py = verbatim copy of a version of tools/exp054/human_quant.py that includes pendulum_collision).

Standalone: imports none of srm.fits / measure / measure_ind / measure_alt (o3_quant asserts it; this module imports o3_quant FIRST, before
anything else of the package). Shares with m0.1.4 nothing but the task definition (the visible task: phenomenon, objects' query nouns and
diameters); with m-alt the detector family (OWLv2); with m-ind the tracker (CoTracker3 scaled_offline). Never reads the program, the simulation
or the hidden reference.

Pipeline per clip (frames at 16 fps, 81 frames; other rates use the same frame counts scaled by nfr below):
  detect   OWLv2 on the first frames 0..11 (nfr), text = the object's noun (query text before "(") -- one query per distinct noun, the
           detection frame is the first frame in which every role has a candidate (same noun: >= k candidates). Candidates: score >= owl_score,
           greedy NMS (iou < owl_nms_iou), at most n_cand per noun.
  track    CoTracker3 (scaled_offline, backward_tracking) on a grid_n x grid_n grid inside the inscribed circle (radius grid_r_frac x half the
           shorter box side) of every candidate box, queried at the detection frame. Object centre per frame = per-axis median of the visible
           points; NaN when fewer than vis_min_frac of the points are visible or the centre is within one box radius of the border.
  roles    PROGRAM-FREE. A candidate "moves" if its centre leaves its detection-frame position by >= max(3 px, static_frac x box diameter). Candidates
           are taken moving first, then by score; a chosen candidate must overlap an already chosen one by IoU <= distinct_iou. Roles follow the task's
           object list when the roles have different nouns and the phenomenon has one role; for two roles (collision, collision_projectile,
           pendulum_collision) the candidates of all nouns of the task are pooled and the object that moves first in frames 0..11 (largest
           departure from the median of its first 4 frames) is ball1 (incoming / bob), the other ball2 (struck).
  ruler    diameter in px of each role = median over every ruler_step-th frame of the OWLv2 box size (mean of width and height) of the box that
           contains the tracked centre (nearest centre), boxes touching the border dropped, needs >= 3 boxes, times ruler_gain, minus
           ruler_off_px (per-phenomenon key ruler_off_px_<phenomenon> overrides). scale = mean over roles of diameter_m / diameter_px (o3_quant).
  fit      o3_quant.quantities(phenomenon, tracks [u, v up-positive, NaN = no point], (T, fps), diam_px, diameter_m).
A clip is "unmeasurable" when a stage fails or a quantity has no value. Output record (resumable jsonl, one per clip): measure_version, quantities
{name: {value, status, reason}}, checks, video_id, task, raw (tracks, boxes) so that fits can be re-run without GPU.
CLI (one process per GPU): python -m srm.measure_o3 --cfg srm/m-o3-v1.json --items items.jsonl --out out.jsonl [--shard i/n]
items: {"video_id", "path", "task": <visible task json path>[, "fps"]}.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from . import o3_quant as Q            # first: asserts that fits / measure* are not loaded yet
from .consts import FPS, PRIMARY

# Directory holding the third-party model weights (SAM 2.1, CoTracker3, ...). Download them yourself and
# point SRM_MODELS_ROOT at the directory; see README.
MODELS = os.environ.get("SRM_MODELS_ROOT", "<MODELS_ROOT>")
VERSION = "m-o3-v1"
CFG = {}


def load_cfg(path):
    global CFG
    CFG = {k: v for k, v in json.load(open(path)).items() if not k.startswith("_")}
    return CFG


def nfr(n, fps=FPS):
    if fps == FPS or n == 0:
        return n
    return max(1, int(np.floor(n * fps / FPS + 0.5)))


def noun_of(query):
    return query.split("(")[0].strip()


def read_video(path):
    import imageio.v3 as iio
    v = iio.imread(path, plugin="pyav") if path.endswith(".mp4") else iio.imread(path)
    return np.asarray(v)[..., :3]


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


class O3Measurer:
    def __init__(self, device="cuda"):
        import torch
        from cotracker.predictor import CoTrackerPredictor
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch, self.device = torch, device
        od = f"{MODELS}/{CFG['owl']}"
        self.oproc = Owlv2Processor.from_pretrained(od)
        self.owl = Owlv2ForObjectDetection.from_pretrained(od).to(device).eval()
        self.cot = CoTrackerPredictor(checkpoint=f"{MODELS}/cotracker3/scaled_offline.pth", offline=True, window_len=60).to(device).eval()

    def detect(self, frame, noun, k):
        """OWLv2 boxes (x0, y0, x1, y1 px), scores >= owl_score, greedy NMS, at most k. The processor pads the image to a square at the
        bottom / right, so normalised boxes are relative to that square."""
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
            if sc[i] < CFG["owl_score"] or len(keep) >= k:
                break
            if all(_iou(bx[i], bx[j]) < CFG["owl_nms_iou"] for j in keep):
                keep.append(i)
        return [(bx[i], float(sc[i])) for i in keep]

    def _track(self, frames, queries):
        torch = self.torch
        q = torch.tensor(queries, dtype=torch.float32, device=self.device)[None]
        vid = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].float().to(self.device)
        with torch.no_grad():
            tr, vi = self.cot(vid, queries=q, backward_tracking=True)
        return tr[0].cpu().numpy(), vi[0].cpu().numpy() > 0.5

    def measure_raw(self, frames, task, fps=FPS):
        T, H, W = frames.shape[:3]
        phen = task["phenomenon"]
        base = Q.ALIAS.get(phen, phen)
        if base not in Q.ROLES:
            return {"error": f"phenomenon {phen!r} not defined for this ruler"}
        roles = Q.ROLES[base]
        k = len(roles)
        objs = task["objects"]
        nouns = [noun_of(o["query"]) for o in objs]
        uniq = sorted(set(nouns))
        nc = int(CFG["n_cand"])
        pooled = k == 2                      # two-role phenomena: pool the candidates of all nouns, roles by motion order
        groups, fi = None, None
        for f in range(min(T, nfr(12, fps))):
            det = {nn: self.detect(frames[f], nn, max(nc, k)) for nn in uniq}
            if pooled:
                cand = []
                for nn in uniq:
                    for b, sc in det[nn]:
                        if all(_iou(b, c[0]) < CFG["owl_nms_iou"] for c in cand):
                            cand.append((b, sc))
                if len(cand) >= k:
                    groups, fi = [cand], f
                    break
            else:
                if all(len(det[nn]) >= 1 for nn in nouns[:k]):
                    groups, fi = [det[nn] for nn in nouns[:k]], f
                    break
        if groups is None:
            return {"error": f"found fewer than {k} of {uniq} in the first frames"}
        flat = [(g, b, sc) for g, d in enumerate(groups) for b, sc in d]
        n = int(CFG["grid_n"])
        g1 = np.linspace(-1, 1, n)
        gx, gy = np.meshgrid(g1, g1)
        inside = gx ** 2 + gy ** 2 <= 1.0
        queries, owner = [], []
        for j, (_, b, _) in enumerate(flat):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            r = CFG["grid_r_frac"] * min(b[2] - b[0], b[3] - b[1]) / 2
            for x, y in zip(gx[inside], gy[inside]):
                queries.append([float(fi), cx + r * x, cy + r * y])
                owner.append(j)
        tr, vi = self._track(frames, queries)
        owner = np.asarray(owner)
        cents, info = [], []
        for j, (g, b, sc) in enumerate(flat):
            sel = np.where(owner == j)[0]
            c = np.full((T, 2), np.nan)
            dia = float(np.mean([b[2] - b[0], b[3] - b[1]]))
            for t in range(T):
                ok = sel[vi[t, sel]]
                if len(ok) >= CFG["vis_min_frac"] * len(sel):
                    x, y = np.median(tr[t, ok, 0]), np.median(tr[t, ok, 1])
                    if dia / 2 <= x <= W - dia / 2 and dia / 2 <= y <= H - dia / 2:
                        c[t] = (x, y)
            okc = np.isfinite(c[:, 0])
            mot = float(np.nanmax(np.hypot(c[okc, 0] - c[fi, 0], c[okc, 1] - c[fi, 1]))) if okc.any() and okc[fi] else 0.0
            cents.append(c)
            info.append({"group": g, "box": [round(float(x), 1) for x in b], "score": round(sc, 3), "diam_px": dia,
                         "motion_px": round(mot, 1), "moving": mot >= max(3.0, CFG["static_frac"] * dia)})

        def pick(cand, nn, taken):
            cand = sorted([i for i in cand if i not in taken], key=lambda i: (not info[i]["moving"], -info[i]["score"]))
            out = []
            for i in cand:
                if len(out) == nn:
                    break
                if all(_iou(flat[i][1], flat[j][1]) <= CFG["distinct_iou"] for j in list(taken) + out):
                    out.append(i)
            return out
        if pooled:
            chosen = pick(list(range(len(flat))), k, set())
        else:
            chosen = []
            for g in range(k):
                chosen += pick([j for j in range(len(flat)) if flat[j][0] == g], 1, set(chosen))
        if len(chosen) < k:
            return {"error": "no separate object left for a role", "candidates": info}
        uv = [np.c_[cents[i][:, 0], -cents[i][:, 1]] for i in chosen]
        if pooled:
            n12, n4 = nfr(12, fps), nfr(4, fps)
            mv = [np.nanmax(np.abs(u[:n12, 0] - np.nanmedian(u[:n4, 0]))) if np.isfinite(u[:n12, 0]).sum() >= n4 else 0 for u in uv]
            order = [int(np.argmax(mv)), 1 - int(np.argmax(mv))]
            uv = [uv[i] for i in order]
            chosen = [chosen[i] for i in order]
        # ruler boxes: every ruler_step-th frame, the OWLv2 box that contains the tracked centre (nearest centre)
        role_noun = [nouns[i] for i in range(k)]
        boxes = [[] for _ in range(k)]
        for t in range(0, T, nfr(int(CFG["ruler_step"]), fps)):
            dets = []
            for nn in uniq:
                dets += [(nn, d[0]) for d in self.detect(frames[t], nn, max(k, 2))]
            for oi in range(k):
                c = uv[oi][t]
                if not np.isfinite(c).all():
                    continue
                x, y = c[0], -c[1]
                best = None
                for nn, b in dets:
                    if (not pooled and nn != role_noun[oi]) or not (b[0] <= x <= b[2] and b[1] <= y <= b[3]):
                        continue
                    dd = np.hypot((b[0] + b[2]) / 2 - x, (b[1] + b[3]) / 2 - y)
                    if best is None or dd < best[0]:
                        best = (dd, b)
                if best is None:
                    continue
                b = best[1]
                if b[0] <= 2 or b[1] <= 2 or b[2] >= W - 3 or b[3] >= H - 3:
                    continue
                boxes[oi].append([t, float(b[2] - b[0]), float(b[3] - b[1])])
        return {"frame": fi, "candidates": info, "chosen": chosen, "tracks": [np.round(u, 3).tolist() for u in uv],
                "ruler_boxes": boxes, "n_points_per_object": int(inside.sum())}


def from_raw(raw, task, fps=FPS):
    """raw + visible task -> record (m0.1.4-like schema: quantities {name: {value, status, reason}}, checks)."""
    phen = task["phenomenon"]
    out = {"measure_version": VERSION, "phenomenon": phen, "quantities": {}, "checks": {}}
    if fps != FPS:
        out["fps"] = fps

    def unmeas(reason):
        out["quantities"] = {q: {"value": None, "status": "unmeasurable", "reason": reason} for q in PRIMARY[phen]}
        return out
    if "error" in raw:
        return unmeas(raw["error"])
    base = Q.ALIAS.get(phen, phen)
    roles = Q.ROLES[base]
    tracks = {r: np.asarray(raw["tracks"][i], float).reshape(-1, 2) for i, r in enumerate(roles)}
    diam_m = {o["id"]: o.get("diameter_m") for o in task["objects"]}
    dpx = {}
    for i, r in enumerate(roles):
        bx = raw["ruler_boxes"][i]
        if len(bx) >= 3:
            off = CFG.get("ruler_off_px_" + phen, CFG["ruler_off_px"])
            dpx[r] = float(np.median([(w + h) / 2 for _, w, h in bx])) * CFG["ruler_gain"] - off
    if len(dpx) < len(roles) or any(not (v > 0) for v in dpx.values()):
        return unmeas("ruler: ball box not found")
    res = Q.quantities(phen, tracks, (len(next(iter(tracks.values()))), fps), dpx, {r: diam_m.get(r) for r in roles})
    qs = {}
    for name in PRIMARY[phen]:
        v = res["quantities"].get(name)
        st = res["q_status"].get(name, "ok")
        qs[name] = {"value": v, "status": "ok" if (v is not None and st == "ok") else "unmeasurable",
                    "reason": "" if st == "ok" else st.replace("human_unmeasurable: ", "")}
    out["quantities"] = qs
    out["checks"] = {"scale_m_per_px": res.get("scale_m_per_px"), "diam_px": res.get("diam_px"), "frame": raw.get("frame")}
    out["secondary"] = res.get("secondary", {})
    return out


def _visible(path):
    t = json.load(open(path))
    return {"task_id": t["task_id"], "phenomenon": t["phenomenon"], "objects": t["objects"]}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--refit", action="store_true", help="items are earlier output records (with 'raw'): re-run the fits only, no GPU")
    a = ap.parse_args(argv)
    load_cfg(a.cfg if os.path.isabs(a.cfg) or os.path.exists(a.cfg) else os.path.join(os.path.dirname(os.path.dirname(__file__)), a.cfg))
    i, n = map(int, a.shard.split("/"))
    items = [json.loads(x) for x in open(a.items) if x.strip()][i::n]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(x)["video_id"] for x in open(a.out) if x.strip()}
    if a.refit:
        with open(a.out, "a") as fo:
            for r in items:
                if r["video_id"] in done:
                    continue
                rec = from_raw(r["raw"], r["task"], fps=r.get("fps") or FPS)
                rec.update(video_id=r["video_id"], task=r["task"], raw=r["raw"])
                fo.write(json.dumps(rec) + "\n")
        return
    m = O3Measurer()
    with open(a.out, "a") as fo:
        for it in items:
            if it["video_id"] in done:
                continue
            t0 = time.time()
            task = _visible(it["task"])
            fps = it.get("fps") or FPS
            try:
                frames = read_video(it["path"])
                raw = m.measure_raw(frames, task, fps=fps)
            except Exception as e:      # noqa: BLE001 -- one bad clip must not stop the shard; recorded as unmeasurable
                raw = {"error": f"exception: {type(e).__name__}: {str(e)[:200]}"}
            rec = from_raw(raw, task, fps=fps)
            rec.update(video_id=it["video_id"], task=task, raw=raw, wall_s=round(time.time() - t0, 1), commit=os.environ.get("SRM_COMMIT"))
            fo.write(json.dumps(rec) + "\n")
            fo.flush()


if __name__ == "__main__":
    main()
