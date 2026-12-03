"""EXP-055 readout (spec exp/queue/EXP-055.md sec. 5-6; 10-28). Report only, CPU. Committed BEFORE any formal clip is read.
Main (5.2) A-locked-055 minus S8-stop, b8, ruler m-alt-v2 + g0.1 (gate = the episode's own in-loop g0.1 of the delivered clip), on the fixed delivered clip, three sets:
            test (300), t30 (200), test2 (150). Task-paired bootstrap 10,000 draws seed 0 (A1.boot_idx / A1.ci, 95 % percentile), two-sided exact McNemar, Holm over the 3 comparisons.
            Established iff diff > 0, CI lower > 0, Holm-adjusted p <= 0.05, the set is complete (every planned task finished: delivered, or failed by the model / pre-repair) and
            measurability passes (m-alt-v2 unmeasurable share of the DELIVERED clips <= 30 % in both arms, also for the compound tasks C3 of the set).
Denominator always all planned tasks of the set: no clip / pre-repair failed / S1 failed / gate fail / unmeasurable = fail. Infra, lost clip, deadline = incomplete (not zero).
Pass (ruler R)  gate pass AND every primary quantity 'ok' AND within tolerance of the hidden reference (as tools/exp050/e50_readout.py).
650-pooled effect: description only, fixed weights 300:200:150, bootstrap within set.
Secondary (6) m-ind-v1.1 on single-event tasks (compound = N/A, not a failure), in-loop m0.1.4 + g0.1 (report), B - C (S3-prefix: B's clip if the pre-repair first passed S1 within 3 checks,
            else fail), strata (set / phenomenon / single vs compound), cost counts, extra-seed runs f1-r1 / f1-r2 on the 50-task subset.
Inputs  canon55.py (canonical episodes; f2 replaces the rerun tasks), CK/EXP-055/rulers55/{malt_v2_e55,mind_e55}.jsonl, episode state.json / agent_meta.json.
usage: python3 tools/exp055/readout55.py --out exp/results/EXP-055/readout55.json [--allow_incomplete]"""
import argparse, collections, json, math, os, sys
PV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PV, "tools", "d105")); sys.path.insert(0, os.path.join(PV, "code")); sys.path.insert(0, os.path.join(PV, "tools", "exp055"))
import common as K  # noqa: E402
import numpy as np  # noqa: E402
import canon55 as C  # noqa: E402
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402
E = C.E; SETS = ("test", "t30", "test2"); WEIGHT = {"test": 300, "t30": 200, "test2": 150}


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def r4(q):
    q = json.loads(json.dumps(q or {}))
    for x in q.values():
        if isinstance(x.get("value"), (int, float)):
            x["value"] = float(f"{x['value']:.4g}")
    return q


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--allow_incomplete", action="store_true"); a = ap.parse_args()
    have = C.I.clips_in_tars(); main_c, rr = C.canon_main(have); extra = C.canon_extra(have)
    malt = {r["video_id"]: r for r in jl(f"{E}/rulers55/malt_v2_e55.jsonl")}; mind = {r["video_id"]: r for r in jl(f"{E}/rulers55/mind_e55.jsonl")}
    hid_cache = {}

    def hidden(t):
        if t not in hid_cache:
            sp = t.split("-")[1]
            hid_cache[t] = (json.load(open(f"{PV}/data/physspec/v1/hidden/{sp}/{t}.json")), json.load(open(f"{PV}/data/physspec/v1/visible/{sp}/{t}.json")))
        return hid_cache[t]

    def episode_info(run, rec):
        ed = f"{E}/{run}/episodes/{rec['episode_id']}"; st = json.load(open(f"{ed}/state.json")); am = json.load(open(f"{ed}/agent_meta.json")) if os.path.exists(f"{ed}/agent_meta.json") else {}
        return st, am

    def reading(R, run, rec, st):
        vid = rec["final_video_id"]; v = st["videos"][vid]; g = bool((v.get("gate") or {}).get("pass"))
        if R == "m014":
            m = v.get("measure"); return None if not m else (r4(m.get("quantities")), g)
        row = (malt if R == "malt" else mind).get(f"{run}::{rec['episode_id']}::{vid}")
        return None if not row else (row.get("quantities") or {}, g)

    def score(R, t, run, rec):
        """-> dict(done, delivered, has, meas, pass) ; done False = task-arm not finished (infra / lost / pending / reading missing)"""
        s = rec.get("status")
        if s in ("prefail", "nodeliv"):
            return {"done": True, "delivered": False, "has": False, "meas": False, "pass": False}
        if s != "ok":
            return {"done": False, "delivered": False, "has": False, "meas": False, "pass": False}
        st, _ = episode_info(run, rec); rd = reading(R, run, rec, st)
        if rd is None:
            return {"done": R == "m014", "delivered": True, "has": False, "meas": False, "pass": False, "missing_reading": True}
        q, g = rd; hid, _vis = hidden(t); prim = PRIMARY[hid["phenomenon"]]; kq = hid["key_quantities"]
        ok = all((q.get(n) or {}).get("status") == "ok" for n in prim)
        return {"done": True, "delivered": True, "has": True, "meas": ok, "pass": bool(g and ok and all(within(n, q[n]["value"], kq[n]) for n in prim))}

    tasks = C.tasks_650(); bysplit = collections.defaultdict(list)
    for t in tasks:
        bysplit[t.split("-")[1]].append(t)
    assert {k: len(v) for k, v in bysplit.items()} == WEIGHT, {k: len(v) for k, v in bysplit.items()}
    S = {}      # R -> task -> arm -> score
    for R in ("malt", "mind", "m014"):
        S[R] = {t: {arm: score(R, t, main_c[f"{t}|{arm}"]["run"], main_c[f"{t}|{arm}"]) for arm in C.I.ARMS} for t in tasks}
    # S3-prefix (C): B's result if the pre-repair first passed S1 within 3 checks, else fail
    def cpass(R, t):
        r = main_c[f"{t}|s8stop"]; b = S[R][t]["s8stop"]
        return bool(b["pass"] and r.get("pre_s1") and (r.get("pre_j") or 99) <= 3)
    idx = {}
    bidx = lambda n: idx.setdefault(n, K.A1.boot_idx(n))  # noqa: E731

    def compare(R, tsel, x="alocked055", y="s8stop", ypass=None):
        xa = np.array([float(S[R][t][x]["pass"]) for t in tsel]); ya = np.array([float(ypass(t) if ypass else S[R][t][y]["pass"]) for t in tsel])
        d = xa - ya; ix = bidx(len(tsel)); b = int(((xa == 1) & (ya == 0)).sum()); c = int(((xa == 0) & (ya == 1)).sum())
        return {"n": len(tsel), "A": K.mean_ci(xa, ix), "B": K.mean_ci(ya, ix), "diff": K.mean_ci(d, ix), "A_only": b, "B_only": c, "mcnemar_p": round(mcnemar_exact(b, c), 6)}

    def unmeas(R, tsel, arm):
        sc = [S[R][t][arm] for t in tsel]; dl = [s for s in sc if s["delivered"]]
        return {"planned": len(sc), "delivered": len(dl), "unmeasurable_of_planned": round(sum(1 for s in sc if s["delivered"] and not s["meas"]) / max(len(sc), 1), 4),
                "unmeasurable_of_delivered": round(sum(1 for s in dl if not s["meas"]) / max(len(dl), 1), 4), "no_reading": sum(1 for s in dl if not s["has"])}

    res = {"item": "EXP-055 readout (spec 5.2-5.4)", "code": "tools/exp055/readout55.py", "n_boot": K.A1.NBOOT, "boot_seed": 0,
           "rulers": {"malt": "m-alt-v2 <RUN_COMMIT> + g0.1", "mind": "m-ind-v1.1 <RUN_COMMIT> (single-event only)", "m014": "m0.1.4 + g0.1 in-loop (report)"}, "sets": {}}
    comp = {s: all(S["malt"][t][arm]["done"] for t in bysplit[s] for arm in C.I.ARMS) for s in SETS}
    ps = []; fullset = {}
    for s in SETS:
        tsel = bysplit[s] if comp[s] else [t for t in bysplit[s] if all(S["malt"][t][arm]["done"] for arm in C.I.ARMS)]   # incomplete: paired complete subset, description only
        r = compare("malt", tsel); fullset[s] = len(bysplit[s]); res["sets"][s] = r
        ps.append(r["mcnemar_p"] if comp[s] else 1.0)                       # the family keeps its three places; an unfinished comparison enters with p = 1
    adj = holm(ps)
    for s, ap_ in zip(SETS, adj):
        r = res["sets"][s]; r["holm_p"] = round(ap_, 6); r["complete"] = bool(comp[s]); r["planned_tasks"] = fullset[s]
        if not comp[s]:
            r["paired_subset_description_only"] = True
        um = {arm: unmeas("malt", bysplit[s], arm) for arm in C.I.ARMS}; r["unmeasurable"] = um
        cm = [t for t in bysplit[s] if t.startswith("C3")]
        r["compound_unmeasurable_of_delivered"] = {arm: unmeas("malt", cm, arm)["unmeasurable_of_delivered"] for arm in C.I.ARMS} if cm else None
        meas_ok = max(um[arm]["unmeasurable_of_delivered"] for arm in C.I.ARMS) <= 0.30 and (not cm or max(r["compound_unmeasurable_of_delivered"].values()) <= 0.30)
        r["measurability_ok"] = bool(meas_ok)
        r["established_favourable"] = bool(r["complete"] and meas_ok and r["diff"]["mean"] > 0 and r["diff"]["ci95"][0] > 0 and r["holm_p"] <= 0.05)
        r["status"] = ("established (favourable)" if r["established_favourable"] else "incomplete" if not r["complete"] else "descriptive only (independent check insufficient)" if not meas_ok
                       else "not detected" if r["diff"]["ci95"][0] <= 0 <= r["diff"]["ci95"][1] else "unfavourable (CI < 0)" if r["diff"]["ci95"][1] < 0 else "not established")
    # pooled description (fixed weights 300:200:150, bootstrap within set)
    dr = []; wsum = sum(WEIGHT.values())
    for s in SETS:
        ts = bysplit[s]; d = np.array([float(S["malt"][t]["alocked055"]["pass"]) - float(S["malt"][t]["s8stop"]["pass"]) for t in ts]); dr.append(WEIGHT[s] / wsum * d[bidx(len(ts))].mean(1))
    tot = np.sum(dr, axis=0); pooled = float(sum(WEIGHT[s] / wsum * np.mean([float(S["malt"][t]["alocked055"]["pass"]) - float(S["malt"][t]["s8stop"]["pass"]) for t in bysplit[s]]) for s in SETS))
    res["pooled_650_description"] = {"diff": round(pooled, 4), "ci95": [round(float(np.percentile(tot, 2.5)), 4), round(float(np.percentile(tot, 97.5)), 4)], "weights": WEIGHT}
    # secondary
    sec = {}
    for s in SETS:
        sec[s] = {"B_minus_C_malt": compare("malt", bysplit[s], "s8stop", None, ypass=lambda t: cpass("malt", t))}
        single = [t for t in bysplit[s] if t.startswith("P")]
        sec[s]["mind_single_event"] = {**compare("mind", single), "unmeasurable": {arm: unmeas("mind", single, arm) for arm in C.I.ARMS}, "compound_N/A": len(bysplit[s]) - len(single)}
        sec[s]["m014_inloop_report"] = compare("m014", bysplit[s])
    res["secondary"] = sec
    strata = collections.defaultdict(list)
    for t in tasks:
        strata[("phenomenon", hidden(t)[0]["phenomenon"])].append(t); strata[("kind", "compound" if t.startswith("C3") else "single")].append(t); strata[("set", t.split("-")[1])].append(t)
    res["strata_malt"] = {f"{k[0]}={k[1]}": {"n": len(v), "A": round(float(np.mean([S['malt'][t]['alocked055']['pass'] for t in v])), 4), "B": round(float(np.mean([S['malt'][t]['s8stop']['pass'] for t in v])), 4)}
                          for k, v in sorted(strata.items())}
    # cost per set and pooled (D-272 add. 1 item 1): ALL planned tasks of the scope enter; pre-repair failed tasks (prefail) and nothing-delivered tasks count as zero generator calls / zero render.
    # Logical generator calls (calls_used) are reported apart from resource cost (arm GPU s = render+assets+measure+gate of the arm's own calls, executed sim counts, planner tokens);
    # the stage both arms share (pre-repair planner tokens / checks, the common first video's GPU s from gpu_ledger) is reported once per scope. Simulator seconds are not recorded by the harness.
    ledger = {}
    for lp in (f"{E}/state/gpu_ledger.jsonl", f"{E}/state_rr1/gpu_ledger.jsonl"):
        for r in jl(lp):
            ledger[r["episode_id"]] = sum((r.get("gpu_s") or {}).values())
    preu = {}
    for up in (f"{E}/state/pre_usage.jsonl", f"{E}/state_rr1/pre_usage.jsonl"):
        for r in jl(up):
            preu[r["task_id"]] = r.get("usage") or {}
    f = lambda x: {"n": len(x), "mean": round(float(np.mean(x)), 3), "median": float(np.median(x)), "p90": float(np.percentile(x, 90)), "max": float(max(x)), "sum": round(float(np.sum(x)), 3)}  # noqa: E731
    cost = {}
    for scope, tl in (("test", bysplit["test"]), ("t30", bysplit["t30"]), ("test2", bysplit["test2"]), ("all650", tasks)):
        cost[scope] = {"planned_tasks": len(tl), "prefail_tasks_as_zero": sum(1 for t in tl if main_c[f"{t}|alocked055"]["status"] == "prefail")}
        common_gpu, common_tok, common_calls, common_checks, seen_cache = 0.0, 0, 0, 0, set()
        for arm in C.I.ARMS:
            calls, sims, gpu, tok, lcalls = [], [], [], [], []
            for t in tl:
                rec = main_c[f"{t}|{arm}"]
                if rec.get("status") in ("ok", "nodeliv") and rec.get("episode_id"):
                    try:
                        st, am = episode_info(rec["run"], rec)
                    except OSError:
                        am = {}; st = {}
                    calls.append(float(am.get("calls_used", st.get("calls_used")) or 0)); sims.append(float(sum((am.get("sim_exec") or {}).values()))); gpu.append(float(sum((am.get("gpu_s") or {}).values())))
                    u = am.get("usage") or {}; tok.append(float(u.get("prompt_tokens", 0) + u.get("completion_tokens", 0))); lcalls.append(float(u.get("calls", 0)))
                    fc = am.get("first_cache_episode")
                    if fc and fc not in seen_cache:
                        seen_cache.add(fc); common_gpu += ledger.get(fc, 0.0)
                else:
                    calls.append(0.0); sims.append(0.0); gpu.append(0.0); tok.append(0.0); lcalls.append(0.0)
            cost[scope][arm] = {"logical_generator_calls": f(calls), "calls_at_cap8_share": round(float(np.mean([c == 8 for c in calls])), 4),
                                "sim_exec_total": f(sims), "arm_gpu_s": f(gpu), "arm_gpu_h_total": round(sum(gpu) / 3600, 2), "planner_tokens": f(tok), "planner_llm_calls": f(lcalls)}
        for t in tl:
            u = preu.get(t) or {}; common_tok += u.get("prompt_tokens", 0) + u.get("completion_tokens", 0); common_calls += u.get("calls", 0)
            pre = os.path.join(E, "state_rr1" if t in rr else "state", "pre", f"{t}.pre.json")
            if os.path.exists(pre):
                common_checks += int(json.load(open(pre)).get("n_checks") or 0)
        cost[scope]["common_stage_both_arms"] = {"first_video_gpu_h": round(common_gpu / 3600, 2), "pre_repair_planner_tokens": common_tok, "pre_repair_planner_llm_calls": common_calls, "pre_repair_sim_checks": common_checks}
    res["cost"] = cost
    # extra seeds (50-task subset; D-272 add. 1 item 2): the main run's failure classification is reused. A pre-repair-failed task and a nothing-delivered episode are ordinary failures (zero) in BOTH arms;
    # only infrastructure gaps (episode missing / not finished / reading missing) are listed apart and left out of that seed's mean. Per-task number of seeds actually available is reported.
    sub = [os.path.basename(l.strip())[:-5] for l in open(f"{E}/seed_subset_50_paths.txt") if l.strip()]
    def pass_run(run, d, t, arm):
        """-> (value, kind) kind in ok|prefail|nodeliv|infra"""
        if main_c[f"{t}|{arm}"]["status"] == "prefail":
            return 0.0, "prefail"                    # the same root pre-repair failure holds for every seed set of this task
        r = d.get(f"{t}|{arm}")
        if not r:
            return None, "infra"
        if r.get("status") == "nodeliv":
            return 0.0, "nodeliv"
        if r.get("status") != "ok":
            return None, "infra"
        row = malt.get(f"{run}::{r['episode_id']}::{r['final_video_id']}")
        if not row:
            return None, "infra"
        st, _ = episode_info(run, r); g = bool((st["videos"][r["final_video_id"]].get("gate") or {}).get("pass")); q = row.get("quantities") or {}
        hid, _ = hidden(t); prim = PRIMARY[hid["phenomenon"]]
        return float(g and all((q.get(n) or {}).get("status") == "ok" for n in prim) and all(within(n, q[n]["value"], hid["key_quantities"][n]) for n in prim)), "ok"
    ex = {}; per_task = collections.defaultdict(list)
    for tag, run, d in (("exp047(main)", None, None), ("exp055-r1", "f1-r1", extra["f1-r1"]), ("exp055-r2", "f1-r2", extra["f1-r2"])):
        diffs, kinds, infra = [], collections.Counter(), []
        for t in sub:
            if run is None:
                a_, b_ = S["malt"][t]["alocked055"], S["malt"][t]["s8stop"]
                if not (a_["done"] and b_["done"]):
                    infra.append(t); continue
                x = (float(a_["pass"]), float(b_["pass"])); kinds["prefail" if main_c[f"{t}|alocked055"]["status"] == "prefail" else "complete"] += 1
            else:
                (xa, ka), (xb, kb) = pass_run(run, d, t, "alocked055"), pass_run(run, d, t, "s8stop")
                if xa is None or xb is None:
                    infra.append(t); continue
                x = (xa, xb); kinds["prefail" if ka == "prefail" else "complete"] += 1
            diffs.append(x[0] - x[1]); per_task[t].append(x[0] - x[1])
        ex[tag] = {"n_tasks_counted": len(diffs), "of_planned": len(sub), "normal_failure_zero_tasks(prefail)": kinds["prefail"], "infra_missing_tasks": sorted(infra), "diff_mean": round(float(np.mean(diffs)), 4) if diffs else None}
    seeds_per_task = {t: len(per_task.get(t, [])) for t in sub}
    agg = np.array([float(np.mean(per_task[t])) for t in sub if per_task.get(t)])
    res["extra_seeds_50_description"] = {"per_seed": ex, "seeds_per_task_distribution": dict(sorted(collections.Counter(seeds_per_task.values()).items())), "tasks_with_fewer_than_3_seeds": sorted(t for t, n in seeds_per_task.items() if n < 3),
                                         "task_aggregate": ({"n_tasks": len(agg), **K.mean_ci(agg, bidx(len(agg)))} if len(agg) else None),
                                         "note": "descriptive; same-task seed sets are not independent samples; a pre-repair-failed task counts zero in all seed sets"}
    # k strata (spec 6; D-272 add. 1 item 4): historical k = EXP-030 groups_k.json (t30 tasks only; P-set / test2 tasks have no historical k -> 'unknown', never filled from this run's outcome)
    gk = {r["task_id"]: r["k"] for r in json.load(open(f"{PV}/exp/results/EXP-030/groups_k.json"))["per_task"]}
    def kcls(t):
        k = gk.get(t); return "unknown" if k is None else ("k<=2" if k <= 2 else "k>=3")
    kstr = {}
    for scope, tl in (("t30", bysplit["t30"]), ("test", bysplit["test"]), ("test2", bysplit["test2"]), ("all650", tasks)):
        for cls in ("k<=2", "k>=3", "unknown"):
            sel_ = [t for t in tl if kcls(t) == cls]
            if sel_:
                kstr[f"{scope}|{cls}"] = {**compare("malt", sel_), "holm_not_applied": True}
    res["strata_k_malt"] = {"source": "exp/results/EXP-030/groups_k.json per_task.k (t30 only: 95 tasks k<=2, 105 k>=3); test / test2 historical k unknown", "strata": kstr}
    pt = json.load(open(f"{PV}/exp/results/EXP-055/power_table.json"))
    def nonan(o):
        return {k: nonan(v) for k, v in o.items()} if isinstance(o, dict) else [nonan(v) for v in o] if isinstance(o, list) else (None if isinstance(o, float) and math.isnan(o) else o)
    res["power_table_5_4"] = {"note": "paired discordance rate d in {0.1,0.2,0.3}; alpha 0.05 and 0.0167 (Holm, three comparisons, conservative); null = delta larger than the discordance rate allows; interpretation of detectability only, sample sizes not adjusted",
                              "table": nonan(pt)}
    res["completeness"] = {s: {"complete": bool(comp[s]), "unfinished_tasks": sorted(t for t in bysplit[s] if not all(S["malt"][t][arm]["done"] for arm in C.I.ARMS))} for s in SETS}
    res["limits"] = ["650 = three differently composed sets, not three independent replications; known-data audit, not a new unseen confirmation.",
                     "m-alt-v2 uses program information (not in the loop, not fully independent of the online measurement); disclosed per spec 5.1.",
                     "extra seeds: fixed root, descriptive, per-task aggregate only."]
    unfinished = [t for s in SETS for t in res["completeness"][s]["unfinished_tasks"]]
    if unfinished and not a.allow_incomplete:
        print("INCOMPLETE:", len(unfinished), "tasks unfinished, e.g.", unfinished[:6], "- rerun with --allow_incomplete for a description"); 
    K.wjson(a.out, res)
    for s in SETS:
        r = res["sets"][s]; print(s, "A", r["A"]["mean"], "B", r["B"]["mean"], "diff", r["diff"]["mean"], r["diff"]["ci95"], "p", r["mcnemar_p"], "holm", r["holm_p"], "|", r["status"], "unmeas", {k: v["unmeasurable_of_delivered"] for k, v in r["unmeasurable"].items()})
    print("pooled", res["pooled_650_description"])


if __name__ == "__main__":
    main()
