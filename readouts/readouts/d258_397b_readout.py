"""D-258 a readout: 27B rows - Qwen3.5-397B on test-low 200 and hard200 (m0.1.4/g0.1, restricted, b8).
Task-paired bootstrap 10,000, seed 0, 95% percentile. Errors count as not passed. Missing tasks: paired exclusion
(main) plus missing=fail (reported). Written by research before reading the 397B numbers into any table."""
import json, os, sys, collections
import numpy as np

CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
SETS = {
    "testlow": {
        "tasks": f"{CK}/EXP-031d/testlow/tasks_testlow.txt",  # d577c4a6
        "397b": f"{CK}/EXP-004/e397-testlow-397b/scores.jsonl",
        "sft27_v0": f"{CK}/EXP-004/e31d-testlow-sft27_v0/scores.jsonl",
        "rft31_meas_hard": f"{CK}/EXP-004/e31d-testlow-rft31_meas_hard/scores.jsonl",
        "meas_E": f"{CK}/EXP-004/e31e-testlow-rft31e_meas_hard_E/scores.jsonl",
        "meas_A": f"{CK}/EXP-004/e31d-testlow-rft31d_meas_hard_A/scores.jsonl",
    },
    "hard200": {
        "tasks": f"{CK}/EXP-019b/tasks_all.txt",  # 6cc425ef
        "397b": f"{CK}/EXP-004/e397-hard200-397b/scores.jsonl",
        "sft27_v0": f"{PV}/exp/results/EXP-031/hard200/eval_sft27_v0.jsonl",
        "rft31_meas_hard": f"{PV}/exp/results/EXP-031/hard200/eval_rft31_meas_hard.jsonl",
        "meas_E": ("merge", f"{CK}/EXP-004/e31e-hard200-rft31e_meas_hard_E/scores.jsonl", f"{CK}/EXP-004/e31e-clean-rft31e_meas_hard_E/scores.jsonl",
                   f"{CK}/EXP-031e/clean/affected_tasks_meas.json"),  # merge: polluted 118 run voided
        "meas_A": f"{CK}/EXP-004/e31d-hard200-rft31d_meas_hard_A/scores.jsonl",
    },
}
ROWS = ["rft31_meas_hard", "meas_E", "meas_A", "sft27_v0"]


def load(p):
    if isinstance(p, tuple):        # EXP-031e hard200 E arm: original run outside the affected tasks, clean rerun inside
        _, o, c, aff = p
        aff = set(json.load(open(aff)))
        ro, d1 = load(o); rc, d2 = load(c)
        rows = {t: r for t, r in ro.items() if t not in aff}
        rows.update({t: r for t, r in rc.items() if t in aff})
        return rows, d1 + d2
    rows, dup = {}, 0
    for l in open(p):
        if not l.strip():
            continue
        r = json.loads(l)
        if r["task_id"] in rows:
            dup += 1
            continue
        rows[r["task_id"]] = r
    return rows, dup


def endr(r):
    for k in ("end_reason", "finished_by", "end"):
        v = r.get(k)
        if isinstance(v, str):
            return v
        if isinstance(v, dict):
            for kk in ("end_reason", "finished_by", "reason"):
                if isinstance(v.get(kk), str):
                    return v[kk]
    return r.get("status") or ("error" if r.get("error") else "?")


def boot(d, seed=0, n=10000):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


out = {}
for s, cfg in SETS.items():
    tasks = [os.path.basename(l.strip()).removesuffix(".json") for l in open(cfg["tasks"]) if l.strip()]
    data, info = {}, {}
    for arm in ["397b"] + ROWS:
        rows, dup = load(cfg[arm])
        data[arm] = rows
        ers = collections.Counter(endr(r) for r in rows.values())
        info[arm] = {"file": cfg[arm] if isinstance(cfg[arm], str) else list(cfg[arm][1:]), "n": len(rows), "dup_dropped": dup,
                     "pass": sum(bool(r.get("pass")) for r in rows.values()),
                     "delivered": sum(bool(r.get("delivered")) for r in rows.values()),
                     "mean_calls": round(float(np.mean([r.get("calls_used") or 0 for r in rows.values()])), 3),
                     "end_reasons": dict(ers.most_common())}
        if tasks is not None:
            info[arm]["missing_vs_list"] = len(set(tasks) - set(rows))
            info[arm]["extra_vs_list"] = len(set(rows) - set(tasks))
    universe = tasks if tasks is not None else sorted(data["397b"])
    cmp = {}
    for arm in ROWS:
        res = {}
        for mode in ("paired_excl", "missing_fail"):
            tl = [t for t in universe if (t in data[arm] and t in data["397b"])] if mode == "paired_excl" else universe
            a = np.array([float(bool(data[arm].get(t, {}).get("pass"))) for t in tl])
            b = np.array([float(bool(data["397b"].get(t, {}).get("pass"))) for t in tl])
            est, ci = boot(a - b)
            sub = {}
            for pre in ("C3", "P5"):
                ii = [i for i, t in enumerate(tl) if t.startswith(pre)]
                if ii:
                    e2, c2 = boot(a[ii] - b[ii])
                    sub[pre] = {"n": len(ii), "diff": round(e2, 4), "ci95": [round(c2[0], 4), round(c2[1], 4)]}
            tab = collections.Counter((int(x), int(y)) for x, y in zip(a, b))
            res[mode] = {"n": len(tl), "rate_27b": round(a.mean(), 4), "rate_397b": round(b.mean(), 4),
                         "diff": round(est, 4), "ci95": [round(ci[0], 4), round(ci[1], 4)], "by_prefix": sub,
                         "both_pass": tab[(1, 1)], "27b_only": tab[(1, 0)], "397b_only": tab[(0, 1)], "both_fail": tab[(0, 0)]}
        cmp[f"{arm}-397b"] = res
    out[s] = {"arms": info, "compare": cmp}

dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d258_397b_readout.json")
tmp = dst + ".tmp"
json.dump(out, open(tmp, "w"), indent=1, ensure_ascii=False)
os.replace(tmp, dst)
for s in out:
    print(s)
    for arm, i in out[s]["arms"].items():
        print(f"  {arm:16s} n={i['n']} dup={i['dup_dropped']} miss={i.get('missing_vs_list')} pass={i['pass']} deliv={i['delivered']} calls={i['mean_calls']} ends={i['end_reasons']}")
    for k, r in out[s]["compare"].items():
        m = r["paired_excl"]; f = r["missing_fail"]
        print(f"  {k:22s} n={m['n']} {m['rate_27b']:.3f} vs {m['rate_397b']:.3f} diff {m['diff']:+.3f} [{m['ci95'][0]:+.3f},{m['ci95'][1]:+.3f}] "
              f"C3 {m['by_prefix'].get('C3',{}).get('diff')} {m['by_prefix'].get('C3',{}).get('ci95')} P5 {m['by_prefix'].get('P5',{}).get('diff')} {m['by_prefix'].get('P5',{}).get('ci95')} "
              f"| 27only {m['27b_only']} 397only {m['397b_only']} | missfail n={f['n']} {f['diff']:+.3f} {f['ci95']}")


# end reasons from bill.json (the confound D-258 add.: 397B has 65536 / no max_context / keep_images 6, the 27B rows 32768 / length_invalid / all images)
def bill_end(row, cands):
    for c in cands:
        b = os.path.join(os.path.dirname(c), "episodes", row["episode_id"], "bill.json")
        if os.path.exists(b):
            j = json.load(open(b))
            return j.get("end_reason") or j.get("finished_by") or "?"
    return row.get("end") or "nobill"


ends = {}
for s, cfg in SETS.items():
    tasks = [os.path.basename(l.strip()).removesuffix(".json") for l in open(cfg["tasks"]) if l.strip()]
    for arm in ["397b"] + ROWS:
        src = cfg[arm]
        cands = [src] if isinstance(src, str) else [src[1], src[2]]
        rows, _ = load(src)
        allc = collections.Counter(bill_end(rows[t], cands) for t in tasks if t in rows)
        failc = collections.Counter(bill_end(rows[t], cands) for t in tasks if t in rows and not rows[t].get("pass"))
        ends[f"{s}/{arm}"] = {"all": dict(allc.most_common()), "failed": dict(failc.most_common())}
        print(f"{s:8s} {arm:16s} failed={sum(failc.values())} {dict(failc.most_common())}")
out["end_reasons"] = ends
json.dump(out, open(tmp, "w"), indent=1, ensure_ascii=False)
os.replace(tmp, dst)
