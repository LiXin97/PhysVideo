"""ANNOT-CONF (annotation v0.7 section 0 item 5, D-239 add. 2 / D-237 add. 6): conflict clips for human click-measurement. Report/packing only (no model, GPU, generator).
Sample (rules fixed here before any annotation):
  (a) EXP-052 test3, single-event tasks (P1-P5), delivered clips of A-locked (picks.alocked) and S-best8-m (picks.s8): m0.1.4 pass (readout_052.json per_task_pass, gate included) vs
      m-ind-v1.1 pass (CK/EXP-052/offline/mind_*.jsonl, tools/both_pass ind_ok AND the g0.1 gate: A-locked scores_test3_r1.jsonl gate_pass, S-best8-m offline/gate_*.jsonl);
      unmeasurable / no clip = not passed. Disagreeing clips (exactly one ruler passes) -> 30 per arm, stratified by phenomenon (largest remainder, ties by phenomenon order),
      within a stratum random without replacement; ONE numpy default_rng(4073) stream, A-locked first, then S-best8-m.
  (b) EXP-034b: all clips whose m-ind reading is "unmeasurable" (>= 1 primary quantity not ok; exp/results/EXP-034/replan_test2/mind_fail_strata.json classes tracking / no_event /
      fit / out_of_frame / occlusion; 8 lost A-locked clips included, re-rendered sha-identical): A-locked 24 + replan-stop 8. The A-locked ones are ANNOT-E2 clips (not repacked, the E
      annotation is used: codes in key); the replan-stop ones (sha-identical re-renders) are packed.
  (c) agreement control 20: from the EXP-052 delivered single-event clips of both arms where both rulers agree: 10 both-pass + 10 both-fail, default_rng(4074) (pool and 10/10 split
      are the runner's reading of "20 random clips both rulers agree on", flagged to research).
Opaque codes X001.. in a seeded random order (default_rng(40731)); key + sample notes only under exp/results/ANNOT-CONF/. Package: CK/ANNOT-CONF/package (page tools/annot_e2/page).
usage: python tools/annot_e2/make_conflict.py [--pack]"""
import collections, glob, json, os, subprocess, sys, tarfile, hashlib
import numpy as np
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>"); E52 = f"{CK}/EXP-052"
sys.path.insert(0, f"{PV}"); sys.path.insert(0, f"{PV}/tools/both_pass"); sys.path.insert(0, f"{PV}/tools/annot_e2")
from both_pass import ind_ok  # noqa: E402
import pkg_lib  # noqa: E402
PHENS = ("freefall", "projectile", "bounce", "pendulum", "collision"); PREF = {"P1": "freefall", "P2": "projectile", "P3": "bounce", "P4": "pendulum", "P5": "collision"}
OUT = f"{PV}/exp/results/ANNOT-CONF"; DST = f"{CK}/ANNOT-CONF/package"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
os.makedirs(OUT, exist_ok=True)


def alloc(counts, n):
    tot = sum(counts.values()); n = min(n, tot); q = {p: n * counts.get(p, 0) / tot for p in PHENS}; a = {p: int(q[p]) for p in PHENS}
    for p in sorted(PHENS, key=lambda p: (-(q[p] - a[p]), PHENS.index(p)))[: n - sum(a.values())]: a[p] += 1
    return a


R = json.load(open(f"{PV}/exp/results/EXP-052/readout_052.json")); order = R["per_task_pass"]["order"]; idx = {t: i for i, t in enumerate(order)}
FE = json.load(open(f"{PV}/exp/results/EXP-052/offline/final_episodes.json"))
mind = {}
for f in sorted(glob.glob(f"{E52}/offline/mind_*.jsonl")):
    for r in jl(f): mind[r["video_id"]] = r
gate = {}
for f in sorted(glob.glob(f"{E52}/offline/gate_*.jsonl")):
    for r in jl(f): gate[r["video_id"]] = bool(r["pass"])
a_gate = {r["episode_id"]: bool(r.get("gate_pass")) for r in jl(f"{PV}/exp/results/EXP-052/scores_test3_r1.jsonl") if r.get("delivered")}
rows = []
for t in order:
    if t.split("-")[0] not in PREF: continue
    hid = json.load(open(f"{PV}/data/physspec/v1/hidden/test3/{t}.json")); phen = hid["phenomenon"]
    for arm, pk, pp, fk in (("A-locked", "alocked", "A_locked", "alocked"), ("S-best8-m", "s8", "S_best8_m", "simonly")):
        vid = R["picks"][t].get(pk)
        if not vid: continue
        m014 = bool(R["per_task_pass"][pp][idx[t]]); ep = vid.rsplit("-v", 1)[0]
        g = a_gate.get(ep, False) if arm == "A-locked" else gate.get(vid, False)
        mi = bool(g and ind_ok(mind.get(vid), hid["key_quantities"], phen))
        mp4 = FE[f"{t}|{fk}"]["videos"].get(vid) or FE[f"{t}|alocked"]["videos"].get(vid) or FE[f"{t}|simonly"]["videos"].get(vid)
        rows.append({"task_id": t, "phenomenon": phen, "arm": arm, "video_id": vid, "mp4": mp4, "m014": m014, "mind": mi, "mind_has_reading": vid in mind})
tab = collections.Counter((r["arm"], r["m014"], r["mind"]) for r in rows)
print("table", {f"{a}|m014={x}|mind={y}": n for (a, x, y), n in sorted(tab.items())})
rng = np.random.default_rng(4073); picked = []
for arm in ("A-locked", "S-best8-m"):
    dis = [r for r in rows if r["arm"] == arm and r["m014"] != r["mind"]]; by = collections.defaultdict(list)
    for r in dis: by[r["phenomenon"]].append(r)
    al = alloc({p: len(by[p]) for p in PHENS}, 30)
    for p in PHENS:
        L = sorted(by[p], key=lambda r: r["task_id"])
        picked += [{**L[i], "group": "conflict052", "stratum_n": len(L)} for i in sorted(rng.choice(len(L), size=al[p], replace=False))] if al[p] else []
    print(arm, "disagree", len(dis), "alloc", al)
agree = [r for r in rows if r["m014"] == r["mind"]]; rng2 = np.random.default_rng(4074)
for flag in (True, False):
    L = sorted([r for r in agree if r["m014"] == flag], key=lambda r: (r["task_id"], r["arm"]))
    picked += [{**L[i], "group": "agree_pass" if flag else "agree_fail"} for i in sorted(rng2.choice(len(L), size=10, replace=False))]
S34 = json.load(open(f"{PV}/exp/results/EXP-034/replan_test2/mind_fail_strata.json"))["arms"]
UNM = ("tracking", "no_event", "fit", "out_of_frame", "occlusion")
a34 = sorted(t for c in UNM for t in S34["A_locked"]["tasks"].get(c, [])); r34 = sorted(t for c in UNM for t in S34["replan_stop"]["tasks"].get(c, []))
key2 = {(k["task_id"], k["arm"]): k for k in jl(f"{PV}/exp/results/ANNOT-E2/key.jsonl") if k.get("group") == "E2"}
dele = json.load(open(f"{PV}/exp/results/EXP-034/replan_test2/missing_delivered_clips_replan_stop.json"))
e_reuse = [{"task_id": t, "arm": "A-locked (034b)", "use_E2_item": key2[(t, "A_locked")]["item_code"], "video_id": key2[(t, "A_locked")]["video_id"]} for t in a34]
for r in r34: picked.append({"task_id": r, "phenomenon": json.load(open(f"{PV}/data/physspec/v1/hidden/test2/{r}.json"))["phenomenon"], "arm": "replan-stop (034b)", "video_id": dele[r]["video_id"], "group": "m_ind_unmeasurable_034b", "node_path": dele[r]["path"], "node": dele[r]["node"]})
seen, dedup = {}, []          # the same mp4 delivered by both arms (shared first_cache clip) is annotated once ("same SHA once", EXP-054 section 6); the key lists every (arm, task) it stands for
for r in picked:
    if r.get("mp4") and r["mp4"] in seen: seen[r["mp4"]].setdefault("also", []).append({"arm": r["arm"], "video_id": r["video_id"], "group": r["group"], "m014": r["m014"], "mind": r["mind"]}); continue
    if r.get("mp4"): seen[r["mp4"]] = r
    dedup.append(r)
print("same-mp4 duplicates merged:", len(picked) - len(dedup)); picked = dedup
perm = np.random.default_rng(40731).permutation(len(picked))
for n, i in enumerate(perm): picked[i]["item_code"] = f"X{n + 1:03d}"
picked.sort(key=lambda r: r["item_code"])
json.dump({"n_items": len(picked), "by_group": dict(collections.Counter(r["group"] for r in picked)), "n_034b_A_locked_reuse_E2": len(e_reuse), "rows_table": {f"{a}|m014={x}|mind={y}": n for (a, x, y), n in sorted(tab.items())}},
          open(f"{OUT}/sample_meta.json", "w"), indent=1)
with open(f"{OUT}/key.jsonl", "w") as f:
    for r in picked: f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump(e_reuse, open(f"{OUT}/e2_reuse_034b_A_locked.json", "w"), indent=1)
print("items", len(picked), dict(collections.Counter(r["group"] for r in picked)), "E2 reuse", len(e_reuse))
if "--pack" in sys.argv:
    os.makedirs(DST, exist_ok=True); src = {}
    need = {r["mp4"]: r for r in picked if r.get("mp4")}
    for sd in ("PV52R", "PV32C7"):
        for tp in sorted(glob.glob(f"{E52}/sync/{sd}/part_*.tar")):
            if not need: break
            with tarfile.open(tp) as tf:
                for m in tf:
                    if m.name in need and m.name not in src:
                        p = f"{CK}/ANNOT-CONF/src/{m.name}"; os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(tf.extractfile(m).read()); src[m.name] = p
    miss = [n for n in need if n not in src]; print("052 clips found", len(src), "missing", miss)
    for r in picked:
        if r.get("mp4"): r["src"] = src.get(r["mp4"])
        else:          # replan-stop clips: PV32C7 /tmp is lost after a reclaim; the hourly sync tars CK/e32_sync/PV32C7 hold them (checked by name)
            p = f"{CK}/ANNOT-CONF/src/{r['video_id']}.mp4"; os.makedirs(os.path.dirname(p), exist_ok=True)
            if not os.path.exists(p):
                for tp in sorted(glob.glob(f"{CK}/e32_sync/PV32C7/part_*.tar")):
                    with tarfile.open(tp) as tf:
                        try: m = tf.getmember(r["video_id"] + ".mp4")
                        except KeyError: continue
                        open(p, "wb").write(tf.extractfile(m).read()); break
            if not os.path.exists(p): raise SystemExit(f"replan clip {r['video_id']} not found in e32_sync tars")
            r["src"] = p
    items = []
    for r in picked:
        pkg_lib.add_clip(DST, r["item_code"], r["src"]); split = "test3" if r["group"] != "m_ind_unmeasurable_034b" else "test2"
        items.append(pkg_lib.item(r["item_code"], json.load(open(f"{PV}/data/physspec/v1/visible/{split}/{r['task_id']}.json"))))
        r["sha256"] = hashlib.sha256(open(r["src"], "rb").read()).hexdigest()
    pkg_lib.write_items(DST, items, f"{PV}/tools/annot_e2/page/index.html")
    with open(f"{OUT}/key.jsonl", "w") as f:
        for r in picked: f.write(json.dumps({k: v for k, v in r.items() if k not in ("src",)}, ensure_ascii=False) + "\n")
    print("packed", len(items), "missing052", miss)
