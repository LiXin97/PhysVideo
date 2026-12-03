"""Clip figure (D-215 addendum 3, 10-22): delivered videos of the locked reconciliation agent
on the unseen split (EXP-034 e34-test2-restricted-b8) above / below their simulation, plus measured and
simulated trajectories and the bill (set / simulated / measured).

Inputs, per task: the delivered clip (ANNOT-E2 copy, sha-checked against exp/results/ANNOT-E2/key.jsonl),
the episode's bill.json and sims/<sim_id>.json, and the runner's re-measurement export (frozen m0.1.4,
per-frame image positions plus the simulation projected with the render camera) and Blender RGB frames.
Until the runner files exist the simulation row falls back to the episode's preview sheet (nearest frame)
and the trajectory panel to the simulated path only; the script says so on stdout.

Writes figures/gen/clips/<key>.jpg (2 x n frame grid: simulation on top, generated video below) and
figures/gen/clips_data.tex (\\ClipBill<key>, \\ClipTraj<key>{sim|meas} coordinate lists).
Also the physics bill of Fig. 3b (D-218 addendum 1, [91]: the bounce episode, chosen by the same rule):
figures/gen/clips/BillBounce.jpg (2 x 2 cells of the measurer's own overlay sheet, label strip cropped) and
figures/gen/bill_data.tex (\\BillRatio, \\BillInterval rows: requested & simulated & measured & confidence).
"""
import hashlib, json, os, subprocess, sys, tempfile
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
EPS = os.path.join(CK, "EXP-034/e34-test2-restricted-b8/episodes")
# W229 (2026-11-17): the bill of Fig. 3b is the bounce prompt written for display (SP3-show-0001), not the Bounce row of
# TASKS, which stays the example of the supplement's figure. The bill is the delivered episode's; the overlay strip is the
# thumbnail of the cached episode of the same clip.
BILL_EPS = os.path.join(CK, "EXP-111/show_r1/episodes")
BILL_EP = "SP3-show-0001-restricted-399f5f"
BILL_SHEET = os.path.join(CK, "EXP-111/show_r1-cache/episodes/SP3-show-0001-first_cache-bdf5cc/thumbs/SP3-show-0001-first_cache-bdf5cc-v01_overlay.jpg")
CLIPS = os.path.join(CK, "ANNOT-E2/package/clips")
RUNNER = os.path.join(CK, "PAPER/fig_bill/out")  # export (tools/paper/fig_bill_export.py; frozen m0.1.4, code)
EXPORT = {"Proj": "F076_P2-test2-0011", "Comp": "F194_C3-test2-0010", "Bounce": "F131_P3-test2-0016"}
OUT = os.path.join(ROOT, "paper/figures/gen")

TASKS = [  # key, episode, clip code, frames, tracked object, event label, quantities (bill name -> label, unit)
    ("Proj", "P2-test2-0011-restricted-3d2170", "F076", [0, 7, 14, 21], "ball1", "Projectile",
     [("flight_time_s", "flight time", "s"), ("peak_height_over_range", "peak height / range", "")]),
    ("Comp", "C3-test2-0010-restricted-278849", "F194", [0, 6, 16, 25], "ball2", "Collision, then projectile",
     [("struck_speed_ratio", "struck speed ratio", ""), ("approach_speed_mps", "approach speed", "m/s")]),  # the struck ball
    ("Bounce", "P3-test2-0016-restricted-f1acba", "F131", [0, 11, 23, 34, 46], "ball1", "Bounce",
     [("bounce_height_ratio", "bounce height ratio", ""), ("rebound_interval_s", "rebound interval", "s")]),
]
CELL = (416, 240)  # half of 832 x 480
GAP = 4


def sha_ok(clip, video_id):
    key = [json.loads(l) for l in open(os.path.join(ROOT, "exp/results/ANNOT-E2/key.jsonl"))]
    row = [r for r in key if r.get("video_id") == video_id]
    return len(row) == 1 and hashlib.sha256(open(clip, "rb").read()).hexdigest() == row[0]["sha256"]


def video_frames(clip, frames):
    with tempfile.TemporaryDirectory() as td:
        sel = "+".join(r"eq(n\,%d)" % f for f in frames)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", clip, "-vf", f"select='{sel}'", "-vsync", "0",
                        os.path.join(td, "f%02d.png")], check=True)
        return [Image.open(os.path.join(td, "f%02d.png" % (i + 1))).convert("RGB").copy() for i in range(len(frames))]


def sim_frames(key, ep, sim_id, frames):
    sim_png = lambda f: os.path.join(RUNNER, "sim_%s_f%02d.png" % (EXPORT[key], f))  # Blender RGB of the final program
    if all(os.path.exists(sim_png(f)) for f in frames):
        return [Image.open(sim_png(f)).convert("RGB") for f in frames], "blender"
    # fallback: preview sheet, 2 x 4 cells of 208 x 120 at frames 0, 11, 23, 34, 46, 57, 69, 80; label strip cropped
    sheet = Image.open(os.path.join(EPS, ep, "thumbs", f"sim_{sim_id}_rgb.jpg")).convert("RGB")
    grid = [0, 11, 23, 34, 46, 57, 69, 80]
    out = []
    for f in frames:
        k = min(range(8), key=lambda i: abs(grid[i] - f))
        x, y = (k % 4) * 208, (k // 4) * 120
        out.append(sheet.crop((x, y + 13, x + 208, y + 120)).resize((208, 120)))
    return out, "preview"


def grid_image(top, bottom):
    n = len(top)
    W, H = CELL
    im = Image.new("RGB", (n * W + (n - 1) * GAP, 2 * H + GAP), "white")
    for i, (a, b) in enumerate(zip(top, bottom)):
        im.paste(a.resize(CELL, Image.LANCZOS), (i * (W + GAP), 0))
        im.paste(b.resize(CELL, Image.LANCZOS), (i * (W + GAP), H + GAP))
    return im


def fmt(v):
    return ("%.4f" % v).rstrip("0").rstrip(".")


def main():
    os.makedirs(os.path.join(OUT, "clips"), exist_ok=True)
    tex = ["% generated by paper/tools/make_clip_figure.py -- do not edit (D-215 addendum 3; EXP-034 e34-test2-restricted-b8)"]
    for key, ep, code, frames, obj, label, qs in TASKS:
        bill = json.load(open(os.path.join(EPS, ep, "bill.json")))
        vid, sid = bill["final"]["video_id"], bill["final"]["sim_id"]
        clip = os.path.join(CLIPS, code + ".mp4")
        if not sha_ok(clip, vid):
            sys.exit(f"{key}: {clip} does not match {vid} in key.jsonl")
        gen = video_frames(clip, frames)
        sim, src = sim_frames(key, ep, sid, frames)
        grid_image(sim, gen).save(os.path.join(OUT, "clips", f"{key}.jpg"), quality=88, optimize=True)
        q = {x["name"]: x for x in bill["quantities"]}
        parts = []
        for name, lab, unit in qs:
            x = q[name]
            parts.append(r"%s %s\,/\,%s\,/\,%s%s" % (lab, fmt(x["target"]), fmt(x["sim"]), fmt(x["measured"]), (r"\," + unit) if unit else ""))
        tex.append(r"\newcommand{\ClipBill%s}{\ClipBillFmt{%s}{%s}}" % (key, label, "}{".join(parts)))  # label, then one argument per quantity
        # trajectories in image coordinates (px, y down -> plotted as -y); runner export has both, else simulated world x-z
        tr = os.path.join(RUNNER, EXPORT[key] + ".json")
        if os.path.exists(tr):
            t = json.load(open(tr))
            if any(abs(v) > 1e-3 for v in t["diff"].values()):
                sys.exit(f"{key}: re-measurement diff {t['diff']} does not fit the bill")
            m, s = (t["measured"], t["sim"]) if t["obj"] == obj else (t["measured_by_obj"][obj], t["sim_by_obj"][obj])
            last = frames[-1] + 2  # paths cover the frames shown (the struck ball's later bounces on the floor are left out)
            sim_xy = list(zip(s["x_px"], [-y for y in s["y_px"]]))[:last + 1]
            meas_xy = [(x, -y) for f, x, y, ok in zip(m["frame"], m["x_px"], m["y_px"], m["valid"]) if ok and f <= last]
            tsrc = "runner"
        else:
            st = json.load(open(os.path.join(EPS, ep, "sims", sid + ".json")))["states"][obj]["pos"]
            sim_xy = [(p[0], p[2]) for p in st]
            meas_xy = []
            tsrc = "sim-world-only"
        for name, xy in (("sim", sim_xy), ("meas", meas_xy)):
            tex.append(r"\expandafter\def\csname ClipTraj%s%s\endcsname{%s}" % (key, name, " ".join("(%.3f,%.3f)" % p for p in xy)))
        print(f"{key}: {ep} {code} frames {frames} sim-row={src} traj={tsrc}")
    bill_figure()
    with open(os.path.join(OUT, "clips_data.tex") + ".tmp", "w") as f:
        f.write("\n".join(tex) + "\n")
    os.replace(os.path.join(OUT, "clips_data.tex") + ".tmp", os.path.join(OUT, "clips_data.tex"))


def bill_figure():
    key, ep = "Bounce", BILL_EP
    bill = json.load(open(os.path.join(BILL_EPS, ep, "bill.json")))
    sheet = Image.open(BILL_SHEET).convert("RGB")
    cells = [sheet.crop((k * 208, 13, k * 208 + 208, 120)) for k in range(4)]  # the first row of the overlay strip: four frames of the delivered video
    im = Image.new("RGB", (2 * 208 + 3, 2 * 107 + 3), "white")
    for k, c in enumerate(cells):
        im.paste(c, ((k % 2) * 211, (k // 2) * 110))
    im.save(os.path.join(OUT, "clips", "Bill%s.jpg" % key), quality=92)
    q = {x["name"]: x for x in bill["quantities"]}
    row = lambda x: r"%s & %s & %s & %.2f" % (fmt(x["target"]), fmt(x["sim"]), fmt(x["measured"]), x["confidence"])
    tex = ["% generated by paper/tools/make_clip_figure.py -- do not edit (Fig. 3b bill: " + ep + ", " + bill["final"]["video_id"] + ")",
           r"\def\BillRatio{%s}" % row(q["bounce_height_ratio"]),
           r"\def\BillInterval{%s}" % row(q["rebound_interval_s"]),
           r"\def\BillStatus{%s}" % ("ok" if all(x["status"] == "ok" for x in q.values()) else "unmeasurable"),
           r"\def\BillGate{%s}" % ("pass" if bill["gate"]["pass"] else "fail")]
    with open(os.path.join(OUT, "bill_data.tex") + ".tmp", "w") as f:
        f.write("\n".join(tex) + "\n")
    os.replace(os.path.join(OUT, "bill_data.tex") + ".tmp", os.path.join(OUT, "bill_data.tex"))
    print(f"bill: {ep} {bill['final']['video_id']}")


if __name__ == "__main__":
    main()
