"""EXP-002 WMReward reproduction check (spec lines 33-34): can the reproduced V-JEPA 2 surprise separate physically
plausible clips from corrupted ones (object duplicate / vanish / 2x slow-mo)?  AUC = P(score_good < score_bad).

Subcommands
  lists    (control machine) pre-register the clip lists and corruption assignment -> prereg_lists.json
  build    (node, CPU) decode -> corrupt (or identity) -> re-encode libx264 crf 12 -> items_<set>.jsonl
  analyze  (anywhere) scores jsonl -> summary.json (AUC, 10k bootstrap CI, per-type AUC, quantiles, timing)

Pre-registered rules (fixed before any score of the 200/200 clips was seen):
  * G1 (primary): good = first 20 tids per phenomenon P1..P5 in G1.txt order (100 Blender truth renders);
    bad = the next 20 per phenomenon (G1.txt order, positions 21-40 within each phenomenon), corrupted.
  * G2 (secondary, report-only): from EXP-001/r3 g2_drift.jsonl in file order, keep pass_vs_sim == true;
    good = first 20 per phenomenon (Wan `<tid>__base.mp4`), bad = next 20 per phenomenon, corrupted.
  * corruption type for the j-th (0-based) bad clip of phenomenon index p (P1 -> 0): TYPES[(j + p) % 3].
  * moving object = the seg id with the largest centroid path length (sum of |delta centroid| between consecutive
    frames where it is visible in both).
  * onset t0 = 40 if the object's mask is non-empty at frame 40, else the midpoint of its visible span.
  * all object masks are dilated by 3 px (7x7 ellipse) before pasting / inpainting (same for both sets).
  * duplicate: for t >= t0, the object's (dilated-mask) pixels are pasted at (x + dx, y), dx = 2 * bbox width at t0,
    sign toward the image centre (+ if centroid x < W/2), dy = 0; parts falling outside the frame are clipped.
  * vanish: for t >= t0, the object's dilated-mask pixels are replaced by a background plate = per-pixel temporal
    median over frames where the pixel is outside every dilated object mask (plain median where always covered).
    Shadows are not removed.
  * slow-mo: frames 0..40 each shown twice, trimmed to 81 frames (half speed), 16 fps kept.
  * good clips go through the identical decode -> libx264 (crf 12, preset medium, yuv420p) path (identity), so
    good and bad are both encoded twice and codec artefacts cannot separate the groups.
  * expectation written before scoring: slow-mo may score LOWER surprise than the original (smoother motion);
    a per-type AUC < 0.5 there is a finding, not a bug.
"""
import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np

TYPES = ["duplicate", "vanish", "slowmo"]
PHEN = ["P1", "P2", "P3", "P4", "P5"]
N_PER = 20
ONSET = 40
DILATE_PX = 3
CRF = 12
FPS = 16
G1_LIST = os.environ.get("SRM_G1_LIST", "<G1_LIST_FILE>")
ROOT = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
G2_DRIFT = f"{ROOT}/exp/results/EXP-001/r3/g2_drift.jsonl"
ASSETS = "/tmp/srm/exp001/r3/assets"
WAN = "/tmp/srm/exp001/r3/videos"


# ---------------------------------------------------------------- lists
def split(tids):
    by = defaultdict(list)
    for t in tids:
        by[t[:2]].append(t)
    good, bad = [], []
    for p, ph in enumerate(PHEN):
        assert len(by[ph]) >= 2 * N_PER, (ph, len(by[ph]))
        good += [{"tid": t, "type": "identity"} for t in by[ph][:N_PER]]
        bad += [{"tid": t, "type": TYPES[(j + p) % 3]} for j, t in enumerate(by[ph][N_PER:2 * N_PER])]
    return good, bad


def cmd_lists(a):
    g1 = [l.strip() for l in open(a.g1) if l.strip()]
    g2 = [json.loads(l) for l in open(a.g2) if l.strip()]
    g2 = [r["task_id"] for r in g2 if r.get("pass_vs_sim") is True]
    out = {}
    for name, tids, src in [("g1", g1, "truth"), ("g2", g2, "wan")]:
        good, bad = split(tids)
        for r in good + bad:
            r["src"] = src
        out[name] = {"good": good, "bad": bad}
    out["meta"] = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "g1_list": a.g1,
                   "g2_drift": a.g2, "types": TYPES, "n_per": N_PER, "onset": ONSET, "dilate_px": DILATE_PX,
                   "crf": CRF, "rule": "type = TYPES[(j + p) % 3]"}
    for k in ("g1", "g2"):
        c = defaultdict(int)
        for r in out[k]["bad"]:
            c[r["type"]] += 1
        out["meta"][f"{k}_bad_type_counts"] = dict(c)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = a.out + ".tmp"
    json.dump(out, open(tmp, "w"), indent=1)
    os.replace(tmp, a.out)
    print(json.dumps(out["meta"]))


# ---------------------------------------------------------------- corruptions
def read_video(path):
    import imageio.v3 as iio
    return np.asarray(iio.imread(path, plugin="pyav"))[..., :3]


def write_mp4(path, frames, fps=FPS, crf=CRF):
    import imageio_ffmpeg
    tmp = path + ".part.mp4"
    h, w = frames[0].shape[:2]
    gen = imageio_ffmpeg.write_frames(tmp, (w, h), fps=fps, codec="libx264", quality=None, pix_fmt_in="rgb24",
                                      pix_fmt_out="yuv420p", macro_block_size=16, ffmpeg_log_level="error",
                                      output_params=["-crf", str(crf), "-preset", "medium"])
    gen.send(None)
    for fr in frames:
        gen.send(np.ascontiguousarray(fr, dtype=np.uint8))
    gen.close()
    os.replace(tmp, path)


def dilate(masks, px=DILATE_PX):
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return np.stack([cv2.dilate(m.astype(np.uint8), k) > 0 for m in masks])


def moving_object(mask, n_ids):
    best, best_len = 1, -1.0
    for i in range(1, n_ids + 1):
        m = mask == i
        area = m.sum((1, 2))
        ys, xs = np.mgrid[:m.shape[1], :m.shape[2]]
        cen = []
        for t in range(len(m)):
            if area[t] > 0:
                cen.append((t, (m[t] * xs).sum() / area[t], (m[t] * ys).sum() / area[t]))
            else:
                cen.append(None)
        L = 0.0
        for a_, b_ in zip(cen[:-1], cen[1:]):
            if a_ is not None and b_ is not None:
                L += float(np.hypot(b_[1] - a_[1], b_[2] - a_[2]))
        if L > best_len:
            best, best_len = i, L
    return best, best_len


def corrupt(frames, mask, ids, ctype):
    """frames uint8 [T,H,W,3]; mask uint8 [T,H,W] (1+i = object i). Returns (frames, info)."""
    T, H, W = mask.shape
    info = {"type": ctype}
    if ctype == "identity":
        return frames, info
    if ctype == "slowmo":
        return np.repeat(frames[:41], 2, axis=0)[:T], info
    obj, plen = moving_object(mask, len(ids))
    m = dilate(mask == obj)
    vis = np.where(m.sum((1, 2)) > 0)[0]
    t0 = ONSET if m[ONSET].any() else int((vis[0] + vis[-1]) // 2)
    info.update(obj=str(ids[obj - 1]), obj_path_px=round(plen, 1), t0=int(t0))
    out = frames.copy()
    if ctype == "duplicate":
        ys, xs = np.where(m[t0])
        bw = int(xs.max() - xs.min() + 1)
        cx = xs.mean()
        dx = (2 * bw) * (1 if cx < W / 2 else -1)
        info.update(dx=int(dx), bbox_w=bw)
        n = 0
        for t in range(t0, T):
            ys, xs = np.where(m[t])
            if len(xs) == 0:
                continue
            x2 = xs + dx
            ok = (x2 >= 0) & (x2 < W)
            out[t, ys[ok], x2[ok]] = frames[t, ys[ok], xs[ok]]
            n += int(ok.any())
        info["n_frames_affected"] = n
    elif ctype == "vanish":
        import torch
        allm = dilate(mask > 0)
        f = torch.from_numpy(frames).float()
        f[torch.from_numpy(allm)] = float("nan")
        plate = torch.nanmedian(f, dim=0).values
        plain = torch.from_numpy(np.median(frames, axis=0)).float()
        plate = torch.where(torch.isnan(plate), plain, plate).round().clamp(0, 255).byte().numpy()
        n = 0
        for t in range(t0, T):
            if m[t].any():
                out[t][m[t]] = plate[m[t]]
                n += 1
        info["n_frames_affected"] = n
    return out, info


def build_one(job):
    r, set_name, outdir = job
    tid, ctype, src = r["tid"], r["type"], r["src"]
    vpath = f"{ASSETS}/{tid}_rgb.mp4" if src == "truth" else f"{WAN}/{tid}__base.mp4"
    vid = f"{set_name}:{tid}:{ctype}"
    dst = f"{outdir}/{set_name}/{tid}__{ctype}.mp4"
    frames = read_video(vpath)
    d = np.load(f"{ASSETS}/{tid}_seg.npz", allow_pickle=True)
    mask, ids = d["mask"], list(d["ids"])
    assert mask.shape[0] == frames.shape[0] and mask.shape[1:] == frames.shape[1:3], (tid, mask.shape, frames.shape)
    out, info = corrupt(frames, mask, ids, ctype)
    if not os.path.exists(dst):
        write_mp4(dst, out)
    return {"video_id": vid, "path": dst, "set": set_name, "tid": tid, "phen": tid[:2], "src": src, "source": vpath,
            "label": "good" if ctype == "identity" else "bad", **info}


def cmd_build(a):
    from multiprocessing import Pool
    L = json.load(open(a.lists))
    for s in a.sets.split(","):
        os.makedirs(f"{a.outdir}/{s}", exist_ok=True)
        jobs = [(r, s, a.outdir) for r in L[s]["good"] + L[s]["bad"]]
        with Pool(a.workers) as p:
            res = p.map(build_one, jobs, chunksize=1)
        with open(f"{a.outdir}/items_{s}.jsonl.tmp", "w") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
        os.replace(f"{a.outdir}/items_{s}.jsonl.tmp", f"{a.outdir}/items_{s}.jsonl")
        print("BUILT", s, len(res), flush=True)


# ---------------------------------------------------------------- analysis
def auc(good, bad):
    g = np.asarray(good)[:, None]
    b = np.asarray(bad)[None, :]
    return float(((g < b).sum() + 0.5 * (g == b).sum()) / (g.size * b.size))


def boot_auc(good, bad, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    good, bad = np.asarray(good), np.asarray(bad)
    v = np.empty(n)
    for i in range(n):
        v[i] = auc(good[rng.integers(0, len(good), len(good))], bad[rng.integers(0, len(bad), len(bad))])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def quant(x):
    x = np.asarray(x)
    return {"n": int(len(x)), "mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()),
            "q25": float(np.percentile(x, 25)), "median": float(np.median(x)), "q75": float(np.percentile(x, 75)),
            "max": float(x.max())}


def cmd_analyze(a):
    rows = [json.loads(l) for f in a.scores for l in open(f) if l.strip()]
    out = {"wmr_version": sorted({r["wmr_version"] for r in rows}), "sets": {}}
    for s in sorted({r["set"] for r in rows}):
        R = [r for r in rows if r["set"] == s]
        good = [r["wmr_score"] for r in R if r["label"] == "good"]
        bad = [r["wmr_score"] for r in R if r["label"] == "bad"]
        d = {"n_good": len(good), "n_bad": len(bad), "auc": auc(good, bad), "auc_ci95": boot_auc(good, bad),
             "scores_good": quant(good), "scores_bad": quant(bad), "per_type": {}, "per_phen": {},
             "sec_per_clip": quant([r["sec"] for r in R]), "sec_model_per_clip": quant([r["sec_model"] for r in R])}
        for t in TYPES:
            bt = [r["wmr_score"] for r in R if r["type"] == t]
            if bt:
                d["per_type"][t] = {"n_bad": len(bt), "auc": auc(good, bt), "auc_ci95": boot_auc(good, bt),
                                    "scores": quant(bt)}
        for ph in PHEN:
            gp = [r["wmr_score"] for r in R if r["label"] == "good" and r["phen"] == ph]
            bp = [r["wmr_score"] for r in R if r["label"] == "bad" and r["phen"] == ph]
            if gp and bp:
                d["per_phen"][ph] = {"auc": auc(gp, bp), "n_good": len(gp), "n_bad": len(bp)}
        d["weak_flag"] = d["auc"] < 0.7
        out["sets"][s] = d
    tmp = a.out + ".tmp"
    json.dump(out, open(tmp, "w"), indent=1)
    os.replace(tmp, a.out)
    for s, d in out["sets"].items():
        print(s, "AUC %.3f [%.3f, %.3f]" % (d["auc"], *d["auc_ci95"]),
              {t: round(v["auc"], 3) for t, v in d["per_type"].items()})


def cmd_paired(a):
    """within-clip delta = score(corrupted) - score(same tid, identity path); report-only diagnostic."""
    S = {(r["set"], r["tid"]): r for f in a.scores for r in map(json.loads, open(f)) if r["label"] == "bad"}
    P = {(r["set"].replace("paired", ""), r["tid"]): r for f in a.paired for r in map(json.loads, open(f))}
    rng = np.random.default_rng(0)
    out = {}
    for s in sorted({k[0] for k in S}):
        d = {}
        for t in TYPES + ["all"]:
            keys = [k for k, r in S.items() if k[0] == s and (t == "all" or r["type"] == t)]
            delta = np.array([S[k]["wmr_score"] - P[k]["wmr_score"] for k in keys])
            bm = [delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(10000)]
            d[t] = {"n": len(delta), "frac_corrupt_higher": float((delta > 0).mean()),
                    "frac_corrupt_lower": float((delta < 0).mean()), "mean_delta": float(delta.mean()),
                    "mean_delta_ci95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                    "median_delta": float(np.median(delta))}
        out[s] = d
    json.dump(out, open(a.out, "w"), indent=1)
    for s, d in out.items():
        for t, v in d.items():
            print(s, t, "up %.2f down %.2f mean %+.4f [%+.4f, %+.4f]" % (
                v["frac_corrupt_higher"], v["frac_corrupt_lower"], v["mean_delta"], *v["mean_delta_ci95"]))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("lists")
    p.add_argument("--g1", default=G1_LIST)
    p.add_argument("--g2", default=G2_DRIFT)
    p.add_argument("--out", required=True)
    p = sp.add_parser("build")
    p.add_argument("--lists", required=True)
    p.add_argument("--outdir", default="/tmp/wmr/clips")
    p.add_argument("--sets", default="g1,g2")
    p.add_argument("--workers", type=int, default=16)
    p = sp.add_parser("analyze")
    p.add_argument("--scores", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = sp.add_parser("paired")
    p.add_argument("--scores", nargs="+", required=True)
    p.add_argument("--paired", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"lists": cmd_lists, "build": cmd_build, "analyze": cmd_analyze, "paired": cmd_paired}[a.cmd](a)


if __name__ == "__main__":
    main()
