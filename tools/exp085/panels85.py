#!/usr/bin/env python3
"""EXP-085 blind-read panels (11-04; spec exp/queue/EXP-085.md). CPU only, zero generation.
Sample (numpy default_rng(85), one stream, in this order):
  1. tasks = the 300 Unseen test3 tasks (keys of exp/results/EXP-052/readout_052.json "picks"), family = task-id prefix (C3, P1..P5).
  2. T2V set: 60 tasks, stratified by family (largest-remainder proportional allocation, families in sorted order; within a family rng.choice(sorted tasks, replace=False)).
     Delivered clip = the 397B-VLM pick of the T2V x8 pool (EXP-052/t2v/vlm_scores.jsonl, selector v2): highest vlm_score among the 8 clips, errored scores dropped, all errored -> k=1;
     ties among the top clips are broken uniformly at random by the same stream (the readout counts tied picks in expectation, readout52.py A1.pick_values "expected").
  3. Reconciliation set: 30 tasks drawn the same way (continuing the stream, independent of the T2V draw, overlap with the T2V tasks allowed);
     delivered clip = readout_052.json picks[task]["alocked"] (test3_r1).
Panel: 8 frames evenly over the whole clip, two rows of four (416x240 each, 1664 wide), a white banner above with ONLY the task text (English prompt, wrapped). No reading, arm or task id on the image.
File names: 6-hex codes from the same rng (90 unique, shuffled assignment). key.json (code -> set, task, family, video_id) is written beside, NOT inside panels/. Missing mp4 -> MISSING.txt, no re-draw."""
import glob, json, math, os, sys, tarfile, tempfile
import cv2, numpy as np
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-052"); OUT = f"{PV}/exp/results/EXP-085"
os.makedirs(f"{OUT}/panels", exist_ok=True)
picks = json.load(open(f"{PV}/exp/results/EXP-052/readout_052.json"))["picks"]; tasks = sorted(picks); assert len(tasks) == 300
fam = {t: t.split("-")[0] for t in tasks}; fams = sorted(set(fam.values()))
rng = np.random.default_rng(85)
def strat(n):
    cnt = {f: sum(1 for t in tasks if fam[t] == f) for f in fams}; q = {f: n * cnt[f] / 300 for f in fams}; a = {f: int(math.floor(q[f])) for f in fams}
    for f in sorted(fams, key=lambda f: (-(q[f] - a[f]), f))[: n - sum(a.values())]: a[f] += 1
    out = []
    for f in fams:
        ts = [t for t in tasks if fam[t] == f]; out += [str(x) for x in rng.choice(ts, size=a[f], replace=False)]
    return out, a
t2v_tasks, a1 = strat(60); rec_tasks, a2 = strat(30)
vl = {}
for l in open(f"{CK}/t2v/vlm_scores.jsonl"):
    r = json.loads(l); vl[r["video_id"]] = None if r.get("error") else r.get("vlm_score")
rows = []
for t in t2v_tasks:
    vids = [f"{t}__t2v{k}" for k in range(1, 9)]; ok = [(v, vl.get(v)) for v in vids if vl.get(v) is not None]
    if ok:
        top = max(s for _, s in ok); tied = [v for v, s in ok if s == top]; v = tied[int(rng.integers(0, len(tied)))]
    else: tied = [vids[0]]; v = vids[0]
    rows.append({"set": "t2v", "task": t, "family": fam[t], "video_id": v, "tied_top_n": len(tied)})
for t in rec_tasks: rows.append({"set": "recon", "task": t, "family": fam[t], "video_id": picks[t]["alocked"], "tied_top_n": None})
with open(f"{OUT}/sample.jsonl", "w") as f:
    f.write(json.dumps({"_header": "EXP-085 sample, numpy default_rng(85); t2v alloc %s recon alloc %s; see tools/exp085/panels85.py docstring" % (a1, a2)}) + "\n")
    for r in rows: f.write(json.dumps(r) + "\n")
idx = {}
for t in sorted(glob.glob(f"{CK}/t2v/t2v_*_videos.tar") + glob.glob(f"{CK}/sync/*/*.tar")):
    try:
        for n in tarfile.open(t).getnames():
            if n.endswith(".mp4"): idx.setdefault(os.path.basename(n)[:-4], (t, n))
    except Exception as e: print("tar fail", t, e)
codes = []
while len(codes) < len(rows):
    c = "%06x" % int(rng.integers(0, 1 << 24))
    if c not in codes: codes.append(c)
order = [int(x) for x in rng.permutation(len(rows))]
def wrap(txt, w=118):
    out, cur = [], ""
    for wd in txt.split():
        if len(cur) + len(wd) + 1 > w: out.append(cur); cur = wd
        else: cur = (cur + " " + wd).strip()
    return out + [cur]
key, missing = {}, []
tmp = tempfile.mkdtemp(prefix="p85_")
for r, code in zip([rows[i] for i in order], codes):
    v = r["video_id"]
    if r["set"] == "recon":      # shared first clips are rendered under first_cache-* episodes: the delivered video's file name is the path recorded in the episode state.json
        try:
            vv = json.load(open(f"{CK}/test3_r1/episodes/{v.rsplit('-v', 1)[0]}/state.json"))["videos"][v]; v = os.path.basename(vv["path"])[:-4]
        except Exception: pass
    if v not in idx: missing.append(f"{r['set']}\t{r['task']}\t{v}\tNO_MP4_IN_TARS"); continue
    t, n = idx[v]; p = f"{tmp}/{v}.mp4"
    with tarfile.open(t) as tf, open(p, "wb") as o: o.write(tf.extractfile(n).read())
    cap = cv2.VideoCapture(p); fr = []
    while True:
        ok, im = cap.read()
        if not ok: break
        fr.append(im)
    if len(fr) < 8: missing.append(f"{r['set']}\t{r['task']}\t{v}\tTOO_FEW_FRAMES {len(fr)}"); continue
    sel = [int(round(x)) for x in np.linspace(0, len(fr) - 1, 8)]
    tiles = [cv2.resize(fr[i], (416, 240), interpolation=cv2.INTER_AREA) for i in sel]
    grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    prompt = json.load(open(f"{PV}/data/physspec/v1/visible/test3/{r['task']}.json"))["text"]
    from PIL import Image, ImageDraw, ImageFont      # DejaVu Sans: the prompts contain degree and superscript-2 signs that cv2's Hershey fonts cannot draw
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17); lines = wrap(prompt, 150)
    bim = Image.new("RGB", (1664, 12 + 24 * len(lines)), (255, 255, 255)); dr = ImageDraw.Draw(bim)
    for k2, ln in enumerate(lines): dr.text((8, 6 + 24 * k2), ln, fill=(0, 0, 0), font=font)
    band = cv2.cvtColor(np.array(bim), cv2.COLOR_RGB2BGR)
    cv2.imwrite(f"{OUT}/panels/{code}.jpg", np.vstack([band, grid]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    key[code] = {"set": r["set"], "task": r["task"], "family": r["family"], "video_id": r["video_id"], "file_stem": v, "frames": sel, "n_frames": len(fr), "tied_top_n": r["tied_top_n"]}
    os.remove(p)
json.dump({"seed": 85, "n": len(key), "codes": key}, open(f"{OUT}/key.json", "w"), indent=1)
open(f"{OUT}/MISSING.txt", "w").write("".join(m + "\n" for m in missing))
print("PANELS", len(key), "MISSING", len(missing), "alloc", a1, a2)
