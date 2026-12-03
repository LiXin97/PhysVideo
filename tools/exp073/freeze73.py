#!/usr/bin/env python3
"""EXP-073 freeze (spec section 2: before any computation commit the task lists, seeds, delivered-clip video_id + sha256, scoring files and versions).
Reads the per-experiment inventories (inv052/inv047b/inv066/inv031c outputs) and the clip table, writes into exp/results/EXP-073/:
  inventory_units.jsonl     every unit of every comparison, a_clip/b_clip = sha256 (null = no clip / unreadable), a_vid/b_vid = video_id, reasons
  inventory_clips.jsonl     clip_id -> sha256, bytes, source (tar member / loose file); clips that cannot be read are listed with sha256 null
  inventory_manifest.json   per experiment: task list file + sha256, seeds file + sha256, scoring / reading files + sha256, registered readout script + its last commit, counts
usage: python3 -I freeze73.py INV_DIR CLIPS_TABLE CLIPS_MISSING OUT_DIR"""
import glob
import hashlib
import json
import os
import subprocess
import sys

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
inv, ctab, cmiss, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
sha = {}
for l in open(ctab):
    r = json.loads(l); sha[r["clip_id"]] = r
miss = {json.loads(l)["clip_id"]: json.loads(l)["reason"] for l in open(cmiss)}
n = 0
with open(f"{out}/inventory_units.jsonl", "w") as f:
    for e in ("066", "052", "047b", "031c"):
        for l in open(f"{inv}/units_{e}.jsonl"):
            r = json.loads(l)
            for s in ("a", "b"):
                v = r[f"{s}_clip"]
                r[f"{s}_vid"] = v
                r[f"{s}_clip"] = sha[v]["sha256"] if v in sha else None
                if v and v not in sha:
                    r[f"{s}_reason"] = "clip file unreadable: " + miss.get(v, "unknown")
            f.write(json.dumps(r) + "\n"); n += 1
with open(f"{out}/inventory_clips.jsonl", "w") as f:
    for v, r in sorted(sha.items()):
        f.write(json.dumps({"clip_id": v, "sha256": r["sha256"], "bytes": r["bytes"], "src": r["src"]}) + "\n")
    for v, why in sorted(miss.items()):
        f.write(json.dumps({"clip_id": v, "sha256": None, "reason": why}) + "\n")


def h(p):
    d = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            d.update(b)
    return d.hexdigest()


def files(*pats):
    fs = sorted({p for pat in pats for p in glob.glob(pat)})
    return {p.replace(CK, "CK").replace(PV, "PV"): h(p) for p in fs}


def last_commit(path):
    return subprocess.run(["git", "-C", PV, "log", "-1", "--format=%h %s", "--", path], capture_output=True, text=True).stdout.strip()


MAN = {
    "EXP-052": {"task_list": files(f"{PV}/exp/results/EXP-052/tasks_final.jsonl", f"{CK}/EXP-052/tasks_test3_order.txt"), "seeds": "generator seed 4352 / run order rng 4353; per-call seed = seed(task_id, k) (EXP-052.md section 2)",
                "scoring_files": files(f"{PV}/exp/results/EXP-052/readout_052.json", f"{PV}/exp/results/EXP-052/readout_052_secondary.json", f"{PV}/exp/results/EXP-052/offline/final_episodes.json",
                                       f"{PV}/exp/results/EXP-052/scores_test3_r1.jsonl", f"{CK}/EXP-052/offline/mind_*.jsonl", f"{CK}/EXP-052/offline/malt_*.jsonl", f"{CK}/EXP-052/offline/gate_*.jsonl",
                                       f"{CK}/EXP-052/t2v/pool_scores/gate_*.jsonl"),
                "readout_scripts": {"tools/exp052/readout52.py": last_commit("tools/exp052/readout52.py"), "tools/exp052/sec52.py": last_commit("tools/exp052/sec52.py")},
                "versions": "m0.1.4 + g0.1 (registered main), m-ind-v1.1 (240 single-event tasks), m-alt-v2; picks commit <RUN_COMMIT> (readout_052.json)"},
    "EXP-047b": {"task_list": files(f"{CK}/EXP-047b/tasks_admitted.txt"), "seeds": "evaluation seed set 1 (dir r1) only: exp/results/EXP-047b/seeds_eval.json",
                 "seeds_files": files(f"{PV}/exp/results/EXP-047b/seeds_eval.json"),
                 "scoring_files": files(f"{PV}/exp/results/EXP-047b/readout_047b.json", f"{CK}/EXP-047b/offline/ep_clip.json", f"{CK}/EXP-047b/offline/mind_*.jsonl", f"{CK}/EXP-047b/offline/malt_*.jsonl"),
                 "readout_scripts": {"tools/exp047b/readout47b.py": last_commit("tools/exp047b/readout47b.py")}, "versions": "m-ind-v1.1 (<RUN_COMMIT>) main on the 200 P5 tasks, m-alt-v2, online m0.1.5-r-dev; arm key arm5p = multi2"},
    "EXP-066": {"task_list": files(f"{PV}/exp/results/EXP-066/tasks_t66_600.txt"), "seeds_files": files(f"{PV}/exp/results/EXP-066/seeds_t66_600.json"), "seeds": "seed groups 1, 2 (e1, e2)",
                "scoring_files": files(f"{PV}/exp/results/EXP-066/readout_600_20261101T0120Z/cells_600.jsonl", f"{PV}/exp/results/EXP-066/readout_600_20261101T0120Z/readout66.json",
                                       f"{PV}/exp/results/EXP-066/readout_600_20261101T0120Z/readout66h.json", f"{CK}/EXP-066/blind_offline/tar_index.json"),
                "readout_scripts": {"tools/exp066/build_cells66.py": last_commit("tools/exp066/build_cells66.py"), "tools/exp066/readout66.py": last_commit("tools/exp066/readout66.py")},
                "versions": "m-ind-v1.1 (<RUN_COMMIT>) main, m-alt-v2, online m0.1.5-r-dev; final readout dir readout_600_20261101T0120Z (1068 bills per arm); 0049Z version void"},
    "EXP-031c": {"task_list": files(f"{CK}/EXP-019b/tasks_all.txt"), "seeds_files": files(f"{CK}/EXP-031c/evs1/seed_table.json"), "seeds": "s0 = s0_new (tag e31c-evs1) + s1-s4; frozen episode manifest (earliest finished episode per task)",
                "scoring_files": files(f"{PV}/exp/results/EXP-031c/readout_evs1_5seed_c/readout.json", f"{PV}/exp/results/EXP-031c/readout_evs1_5seed_c/per_task_matrix.json",
                                       f"{PV}/exp/results/EXP-031c/readout_evs1_5seed_c/episode_manifest.json"),
                "readout_scripts": {"tools/exp031c/e31c_readout_evs1.py": last_commit("tools/exp031c/e31c_readout_evs1.py"), "tools/exp031c/e31c_readout.py": last_commit("tools/exp031c/e31c_readout.py")},
                "versions": "m0.1.4 (registered), m-alt-v2, m-ind-v1.1 (P5 n=50); rulers read with version rerendered_original_ruler; episode manifest sha256 1323ae1b30239262..."},
}
tot = {}
for l in open(f"{out}/inventory_units.jsonl"):
    r = json.loads(l); tot[r["exp"]] = tot.get(r["exp"], 0) + 1
for e in MAN:
    MAN[e]["unit_rows"] = tot[e]
json.dump({"frozen_by": "", "units": n, "unique_clip_sha256": len({r["sha256"] for r in sha.values()}), "clips_unreadable": sorted(miss), "experiments": MAN, "code": {
    "tools/exp073": subprocess.run(["git", "-C", PV, "log", "-1", "--format=%h", "--", "tools/exp073"], capture_output=True, text=True).stdout.strip()},
    "camera_note": "EXP-052 and EXP-031c deliver clips rendered with the agent program's own camera, different from the hidden reference camera used for V_ref (checked: 031c 38/38 sampled differ; 052 sample differs); EXP-047b and EXP-066 cameras are frozen per the inventory scan"}, open(f"{out}/inventory_manifest.json", "w"), indent=1)
print("units", n, "clips", len(sha), "unreadable", len(miss))
