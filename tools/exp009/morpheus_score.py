"""EXP-009 / 009b: Morpheus official scores (physics-from-video/Morpheus @ee3b6ae, default parameters) on our clips.
The official code is not modified; this script only arranges inputs the way its walker expects and collects
combined_scores.json.

Geometry (D-111 add. 6): our clips are 832x480 with the real 1280x1024 photo scaled to 600x480 between 116 px grey bars.
We undo that exactly (crop columns 116:716, cv2.resize to 1280x1024, INTER_LINEAR, cv2.imwrite as the official resize
does), so frame 0 is the photo the official click labels were made on.
Slot: every clip goes under single_frame_conditioning/WAN-2.1/plain/<experiment>/<clip_key>/ (generated-video
treatment of the official code: trajectory cropping on, //4 windows, min_period 10; no fps is read anywhere, frame
index / 100 as time, the same as the official 81-frame WAN-2.1 clips).
Labels: the official walker uses the video_0 clicks for generated videos (video_5 for holonomic_pendulum). Our clip
continues real video N, so each clip gets its own one-clip tree and a labels.json whose default key holds the
official clicks of video N (labels.json is a CLI input, --labels-json).

usage:
  prep    --clips C.jsonl --root R [--labels L]   rows {"clip_key", "mp4", "task_id": "MRW-<exp>-vNN", ...}
  run     --root R --code /path/morpheus_code [--device cuda|cpu] [--shard i/n] [--sam2_ckpt P]
  collect --root R --clips C.jsonl --out scores.jsonl
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

LABELS = "<MORPHEUS_DL_DIR>/code/prompts/reference_images/labels.json"
SAM2_CKPT = (os.environ.get("SRM_MODELS_ROOT", "<MODELS_ROOT>") + "/sam2.1-hiera-large/sam2.1_hiera_large.pt")
HF_HOME = (os.environ.get("SRM_MODELS_ROOT", "<MODELS_ROOT>") + "/morpheus_hf_home")
PAD, W0, H0 = 116, 600, 480        # our 832x480 layout
FULL = (1280, 1024)                # official tracking geometry
SLOT = ("single_frame_conditioning", "WAN-2.1", "plain")


def parse_task(task_id):
    m = re.fullmatch(r"MRW-(.+)-v(\d+)", task_id)
    if not m:
        raise ValueError(f"not a Morpheus task id: {task_id}")
    return m.group(1), int(m.group(2))


def default_key(exp):
    return "video_5_fps30" if exp == "holonomic_pendulum" else "video_0_fps30"


def labels_for(all_labels, exp, n):
    ent = all_labels.get(exp, {})
    keys = [k for k in ent if re.fullmatch(rf"video_{n}_fps30(_cropped)?", k)]
    if not keys:
        return None
    return {exp: {default_key(exp): ent[sorted(keys)[0]]}}


def clip_dirs(root, key, exp):
    base = os.path.join(root, key)
    vid = os.path.join(base, "in", *SLOT, "non_holonomic_pendulum" if exp == "non_holonomic" else exp, key)
    return base, vid, os.path.join(base, "out")


def prep(a):
    import cv2
    all_labels = json.load(open(a.labels))
    rows = [json.loads(l) for l in open(a.clips) if l.strip()]
    errs = []
    for r in rows:
        exp, n = parse_task(r["task_id"])
        base, vid, _ = clip_dirs(a.root, r["clip_key"], exp)
        if os.path.exists(os.path.join(base, "prep_done")):
            continue
        lab = labels_for(all_labels, exp, n)
        if lab is None:
            errs.append({"clip_key": r["clip_key"], "error": f"no official labels for {exp} video_{n}"})
            continue
        fr = os.path.join(vid, "frames_for_tracking")
        os.makedirs(fr, exist_ok=True)
        cap = cv2.VideoCapture(r["mp4"])
        k = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            h, w = f.shape[:2]
            if (w, h) != (PAD * 2 + W0, H0):
                raise ValueError(f"{r['mp4']}: frame {w}x{h}, expected {PAD * 2 + W0}x{H0}")
            cv2.imwrite(os.path.join(fr, f"{k:05d}.jpg"), cv2.resize(f[:, PAD:PAD + W0], FULL, interpolation=cv2.INTER_LINEAR))
            k += 1
        cap.release()
        if k == 0:
            errs.append({"clip_key": r["clip_key"], "error": f"no frames decoded from {r['mp4']}"})
            continue
        rel = os.path.relpath(vid, os.path.join(base, "in"))
        json.dump({"experiment": exp, "model": SLOT[1], "conditioning": SLOT[0], "prompt_type": SLOT[2],
                   "path_to_video": rel + "/output_video.mp4", "path_to_frames": rel + "/frames_for_tracking"},
                  open(os.path.join(vid, "info.json"), "w"), indent=4)
        json.dump(lab, open(os.path.join(base, "labels.json"), "w"), indent=1)
        json.dump({**r, "experiment": exp, "video_n": n, "frames": k}, open(os.path.join(base, "clip.json"), "w"))
        open(os.path.join(base, "prep_done"), "w").close()
    with open(os.path.join(a.root, "prep_errors.jsonl"), "a") as f:
        for e in errs:
            f.write(json.dumps(e) + "\n")
    print(f"prep: {len(rows)} clips, {len(errs)} errors")


def run(a):
    i, n = map(int, a.shard.split("/"))
    bases = sorted(d for d in glob.glob(os.path.join(a.root, "*")) if os.path.exists(os.path.join(d, "prep_done")))
    env = {**os.environ, "PYTHONPATH": a.code + os.pathsep + os.environ.get("PYTHONPATH", ""),
           "HF_HOME": a.hf_home, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "MPLBACKEND": "Agg"}
    tlog = open(os.path.join(a.root, f"timing_{i}.jsonl"), "a")
    for x, base in enumerate(bases):
        if x % n != i:
            continue
        c = json.load(open(os.path.join(base, "clip.json")))
        out = os.path.join(base, "out")
        if glob.glob(os.path.join(out, "**", "combined_scores.json"), recursive=True):
            continue
        cmd = [a.python, "-m", "morpheus.cli.track_and_score", "--input-dir", os.path.join(base, "in"),
               "--output-dir", out, "--methods", SLOT[1], "--conditioning", SLOT[0], "--experiments", c["experiment"],
               "--calculate-scores", "--labels-json", os.path.join(base, "labels.json"),
               "--sam2-checkpoint", a.sam2_ckpt, "--sam2-config-dir", os.path.join(a.code, "configs")]
        if a.device:
            cmd += ["--device", a.device]
        t0 = time.time()
        with open(os.path.join(base, "run.log"), "w") as lf:
            rc = subprocess.call(cmd, cwd=a.code, env=env, stdout=lf, stderr=subprocess.STDOUT)
        tlog.write(json.dumps({"clip_key": c["clip_key"], "rc": rc, "wall_s": round(time.time() - t0, 1),
                               "device": a.device, "t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        tlog.flush()
    print("MSC_RUN_DONE", a.shard)


def collect(a):
    rows = [json.loads(l) for l in open(a.clips) if l.strip()]
    timing = {}
    for f in glob.glob(os.path.join(a.root, "timing_*.jsonl")):
        for l in open(f):
            t = json.loads(l)
            timing[t["clip_key"]] = t
    out, n_ok = [], 0
    for r in rows:
        exp, n = parse_task(r["task_id"])
        base, _, o = clip_dirs(a.root, r["clip_key"], exp)
        cs = glob.glob(os.path.join(o, "**", "combined_scores.json"), recursive=True)
        rec = {**r, "experiment": exp, "video_n": n, "wall_s": timing.get(r["clip_key"], {}).get("wall_s")}
        if cs:
            s = json.load(open(cs[0]))
            rec.update({k: s.get(k) for k in ("physical_score", "statistical_score", "individual_physical_scores",
                                              "individual_statistical_scores")})
            ok = all(isinstance(s.get(k), (int, float)) for k in ("physical_score", "statistical_score"))
            rec["status"] = "ok" if ok else "missing_score"
            n_ok += ok
        else:
            rec["status"] = "error"
            lg = os.path.join(base, "run.log")
            rec["error_tail"] = open(lg).read()[-600:] if os.path.exists(lg) else "not run / not prepared"
        out.append(rec)
    with open(a.out + ".tmp", "w") as f:
        for rec in out:
            f.write(json.dumps(rec) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"collect: {n_ok}/{len(out)} with both scores -> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--clips", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--labels", default=LABELS, help="official labels.json (node: from morpheus_code_ee3b6ae.tar)")
    p = sub.add_parser("run")
    p.add_argument("--root", required=True)
    p.add_argument("--code", default="<MORPHEUS_DL_DIR>/code", help="dir containing the morpheus package + configs/")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--device", default=None, choices=[None, "cuda", "cpu"])
    p.add_argument("--shard", default="0/1")
    p.add_argument("--sam2_ckpt", default=SAM2_CKPT)
    p.add_argument("--hf_home", default=HF_HOME)
    p = sub.add_parser("collect")
    p.add_argument("--root", required=True)
    p.add_argument("--clips", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"prep": prep, "run": run, "collect": collect}[a.cmd](a)


if __name__ == "__main__":
    main()
