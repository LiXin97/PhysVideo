# 10-16 12:4xZ (D-140 checks 1-2): rerun-vs-first-attempt pass rates of the reclaimed runs, and S-k2 first-turn / no-render stats. Read-only; prints the numbers quoted in exp/results/EXP-008c/readout.md (notes).
import glob, json, os, collections, statistics
CK=(os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-008c"); R=(os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + "/exp/results/EXP-008c")
def rows(pol, kind):
    f = f"{R}/episodes_{pol}_{'S' if kind.startswith('S-') else kind}.jsonl"
    return [r for r in map(json.loads, open(f)) if r.get("kind", kind) == kind]
def ab_tasks(run):
    t = collections.Counter()
    for d in glob.glob(f"{CK}/{run}/episodes/*"):
        if os.path.exists(f"{d}/abandoned.json"): t[os.path.basename(d).rsplit("-restricted-", 1)[0]] += 1
    return t
print("## (1) rerun (task had an abandoned episode) vs first-attempt, chosen episodes")
for pol, kind, ref in [("rft_sim","S-k0",["S-k3","S-k4","S-k5","S-k7"]),("rft_sim","S-k1",["S-k3","S-k4","S-k5","S-k7"]),("rft_sim","S-k2",["S-k3","S-k4","S-k5","S-k7"]),("rft_sim","S-k6",["S-k3","S-k4","S-k5","S-k7"]),("rft_vlm","E1",None)]:
    run = f"e8c-{pol}-{kind}"; ab = ab_tasks(run); rs = rows(pol, kind)
    g = {"rerun": [r for r in rs if r["task_id"] in ab], "first": [r for r in rs if r["task_id"] not in ab]}
    out = []
    for k, v in g.items():
        n = len(v); p = sum(r["pass"] for r in v); nr = sum(r["n_renders"] == 0 for r in v)
        line = f"{k} n={n} pass={p} ({p/max(n,1):.3f}) no_render={nr}"
        if ref:   # same tasks in the 4 unaffected S runs of the same policy
            refp = [statistics.mean(r["pass"] for r in rows(pol, k2) if r["task_id"] in {x["task_id"] for x in v}) for k2 in ref]
            line += f" | same tasks in {'/'.join(ref)} mean pass {statistics.mean(refp):.3f}"
        out.append(line)
    print(f"{run}: abandoned dirs={sum(ab.values())} tasks={len(ab)} max/task={max(ab.values()) if ab else 0}; " + "; ".join(out))
print("## (2) S-k2 vs other S runs: no-render eps, first assistant turn identical-prefix share")
for pol in ["sft_v0","rft_meas","rft_sim","rft_vlm"]:
    for k in ["S-k1","S-k2","S-k3"]:
        run = f"e8c-{pol}-{k}"; rs = rows(pol, k); pref = collections.Counter(); n = 0
        for r in rs:
            f = f"{CK}/{run}/episodes/{r['episode_id']}/transcript.json"
            try: tr = json.load(open(f))
            except Exception: continue
            msgs = tr if isinstance(tr, list) else tr.get("messages", tr.get("turns", []))
            a = next((m for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"), None)
            if a is None: continue
            c = a.get("content") or ""; c = c if isinstance(c, str) else json.dumps(c)
            tc = json.dumps(a.get("tool_calls", ""))[:200]
            pref[(c[:60] + "|" + tc[:120])] += 1; n += 1
        top = pref.most_common(1)[0][1] if pref else 0
        print(f"{run}: no_render={sum(r['n_renders']==0 for r in rs)} first-turn n={n} distinct={len(pref)} top-share={top/max(n,1):.2f} seed={rs[0].get('request_seed')}")
