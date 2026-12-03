"""D-219 add. 2: collect everything into exp/results/EXP-024/r3/d219_offscreen/d219_summary.json (diagnosis only; frozen readings untouched).
Sections: scan (key event off-screen / border, first part of D-219), traj (item 1: B / E counts per pool and phenomenon, delivered and picked clips of each arm that are flagged), c_class (item 2),
a1 / r3 (item 3: baseline vs V1 / V2 re-recordings for every variant), mind (m-ind on the flagged clips).
usage: python3 tools/r3/d219_report.py"""
import collections, glob, json, os
PV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>"); D = f"{PV}/exp/results/EXP-024/r3/d219_offscreen"; V = f"{CK}/EXP-024/r3/d219/variants"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]  # noqa: E731
out = {"item": "D-219 add. 2 diagnosis summary"}
sc = json.load(open(f"{D}/scan_counts.json")); out["scan"] = {"unique_sims": sc["unique_sims"], "n_clips": sc["n_clips"], "per_pool_all": {k.split("|")[0]: v for k, v in sc["counts"]["all_clips"].items() if k.endswith("|ALL")}}
rows = {}
for f in sorted(glob.glob(f"{D}/traj_*.jsonl")):
    pool = os.path.basename(f)[5:-6]
    for r in jl(f):
        rows[(pool, r["video_id"])] = r
cs = set(tuple(x.split("|", 1)) for x in json.load(open(f"{D}/c_candidates.json")))
tr = collections.defaultdict(lambda: collections.Counter())
for (pool, vid), r in rows.items():
    c = tr[f"{pool}/{r['phen']}"]; cl = r.get("cls_by_thr") or {}
    c["n_remeasured"] += 1; c["status_ok"] += bool(r["status_ok"]); c["E_event_off_ok"] += bool(r["event_off"] and r["status_ok"])
    for th in ("2.0", "3.0", "5.0"):
        c[f"B@{th[0]}px"] += cl.get(th) == "B"
    c["B@3px_geo"] += cl.get("3.0") == "B" and bool(r["event_off"] or r["event_edge"])
out["traj"] = {"per_pool_phenomenon": {k: dict(v) for k, v in sorted(tr.items())},
               "note": "R3 sim_only pool: every clip has tracks; ctl / alocked_e32 / e34_*: only the re-measured sets (bounce + projectile_bounce clips, freefall / projectile clips leaving or touching the frame, C candidates), collision not re-measured",
               "median_px_baseline_ok_clips": "about 1.8-1.9 px"}
# delivered / picked clips flagged
def flagged(pool, vid, thr="3.0", scope="all"):
    r = rows.get((pool, vid))
    if r is None:
        return None
    b = (r.get("cls_by_thr") or {}).get(thr) == "B" and (scope == "all" or r["event_off"] or r["event_edge"])
    return bool(b or (r["event_off"] and r["status_ok"]))
rs = json.load(open(f"{PV}/exp/results/EXP-024/r3/r3b_reselect_m014_offline.json"))["per_task"]
arm = {}
def pk_pass(t, vid):
    return bool(t["clip_pass"][int(vid.rsplit("-v", 1)[1]) - 1])
for nm, key in (("sim_only_r3/delivered_397B", "delivered"), ("sim_only_r3/measure_pick", "measure_pick")):
    ts_ = [t for t in rs.values() if t.get(key)]
    fl = [t for t in ts_ if flagged("sim_only_r3", t[key])]
    arm[nm] = {"clips": len(ts_), "flagged_B3_or_E": len(fl), "pass_m014_among_flagged": sum(pk_pass(t, t[key]) for t in fl)}
for pool in ("alocked_e32", "e34_restricted", "e34_restricted_vlm_video", "e34_measure_seq", "e34_sim_only"):
    dv = [(k, r) for k, r in rows.items() if k[0] == pool and r["delivered"]]
    arm[f"{pool}/delivered"] = {"remeasured_delivered_clips": len(dv), "flagged_B3_or_E": int(sum(bool(flagged(p, v)) for (p, v), _ in dv)), "pass_m014_among_flagged": int(sum(bool(flagged(p, v)) and r["pass"] for (p, v), r in dv))}
out["traj"]["flagged_delivered_or_picked"] = arm
# C class
cc = collections.Counter(); malt = {r["video_id"]: r for r in jl(f"{CK}/EXP-024/r3/d219/d219_malt_v2.jsonl")} if os.path.exists(f"{CK}/EXP-024/r3/d219/d219_malt_v2.jsonl") else {}
for pool, vid in cs:
    ph = rows[(pool, vid)]["phen"] if (pool, vid) in rows else "no_track_row"
    m = malt.get(f"{pool}|{vid}"); q = (m or {}).get("quantities") or {}
    cc[pool, "candidates"] += 1
    if m is not None:
        cc[pool, "malt_v2_all_primary_ok"] += bool(q) and all(x.get("status") == "ok" for x in q.values())
out["c_class"] = {"definition": "m0.1.4 status 'object lost' / 'found fewer than...' and the sim ball centre inside the frame in >= 90 % of the frames (all objects)", "candidates_total": len(cs),
                  "per_pool": {f"{p}/{k}": v for (p, k), v in sorted(cc.items())},
                  "unmeasurable_total_by_pool_from_scan": {k.split('|')[0]: v.get("unmeasurable_already", None) for k, v in sc["counts"]["all_clips"].items() if k.endswith("|ALL")}}
# a1 / r3 variants
base = json.load(open(f"{PV}/exp/results/EXP-002/test/a1_ctl.json")) if os.path.exists(f"{PV}/exp/results/EXP-002/test/a1_ctl.json") else None
a1 = {}
for f in sorted(glob.glob(f"{V}/out/a1_*.json")):
    r = json.load(open(f)); nm = r["name"]
    a1[nm] = {"n_flagged_ctl": r["n_flagged"], "n_mind_override": r["n_mind_override"],
              "b8_m014_300": {"pass": {s: v["mean"] for s, v in r["m014_300"]["b8"]["pass"].items()}, "diff": r["m014_300"]["b8"]["diff"]},
              "b8_mind_240": {"pass": {s: v["mean"] for s, v in r["mind_240"]["b8"]["pass"].items()}, "diff": r["mind_240"]["b8"]["diff"]},
              "flag_share_b8": r["flag_share_300"]["b8"]}
out["a1"] = a1
r3 = {}
for ver in ("v1", "v2"):
    p = f"{V}/out/r3_{ver}.json"
    if os.path.exists(p):
        r = json.load(open(p))
        r3[ver] = {nm: {"n_override": v["n_override"], "n_mind_fail": v.get("n_mind_fail"), "b8_m014_300": {k: v["m014_300"]["8"][k] if "8" in v["m014_300"] else v["m014_300"][8][k] for k in ("loop", "selection", "loop_minus_selection")},
                        "b8_mind_240": {k: (v["mind_240"].get("8") or v["mind_240"].get(8))[k] for k in ("loop_lo", "loop_hi", "selection", "lo_minus_sel", "hi_minus_sel")}} for nm, v in r["variants"].items()}
out["r3"] = r3
mc = json.load(open(f"{V}/mind_cmp.json"))["summary"]; out["mind_on_flagged"] = mc
json.dump(out, open(f"{D}/d219_summary.json", "w"), indent=1)
print("wrote", len(a1), "a1 variants;", {k: len(v) for k, v in r3.items()})
