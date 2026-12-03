#!/usr/bin/env python3
""" 2026-11-15: zero-GPU replay for RISK-1115 item 1 (D-679 and its addendum 1). Read-only on results; post hoc, NOT for the paper.

Question: under the verified check (e, gated), where is the lead of the reconciliation agent over the simulation-only agent
that keeps its best render by our measurer -- on tasks whose first program is wrong, or on tasks whose renders drift?

Comparisons (per-task outcomes are the registered ones, nothing is re-scored):
  test300 / unseen300: x = Reconciliation e (EXP-083 per_clip_m014), y = S_best_{c_i}_m e (EXP-087 e_selected, role pick_ci):
      the simulation-only pool cut to the reconciliation agent's own call count on that task (equal calls).
  hard76 (bf16): x = Reconciliation e (EXP-083 per_clip_hard76_bf16), y8 = S' + pick of 8 (EXP-098, re-simulation uncapped at 39),
      y_ci = the same pick rule replayed on the first c_i candidates (rule copied from readouts/e098/read98.py).

Strata. Only strata that do not depend on one arm's own luck are read as comparisons:
  A  root_ok: the first program (written by the planner, shared by both arms, first key of state.json sims) meets every target
     in simulation, by the harness tolerance (srm.exp001.within_tol on the visible targets).
  B  test300 only: task-level rates from an independent pool, the 16 controlled renders per task of EXP-083 per_clip_m014
     ('Controlled render (single sample)'): share of clips with category program_wrong, and share 'off' among follows + off.
  C  both arms' own first render: v1 passes the measurer (targets within tolerance, status ok) and the gate. The symmetric cells
     (both pass / both fail) are comparisons; the mixed cells are selected on one arm's draw and are printed for completeness only.
     Reconciliation's verdict is the in-episode measurement; the simulation-only pool's is EXP-087's offline one (stop found at call 1).
Paired task bootstrap inside each stratum, 10,000 resamples, default_rng(0), 95 % percentile. Missing clip = fail."""
import collections, glob, json, math, os, sys
import numpy as np
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
R83 = PV + "/exp/results/EXP-083/"; R87 = PV + "/exp/results/EXP-087/"; R98 = PV + "/exp/results/EXP-098/"
sys.path.insert(0, PV + "")
from srm.exp001 import within_tol
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
OUT = {}


def boot(d):
    d = np.asarray(d, float)
    if len(d) == 0:
        return None
    b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
    return [round(100 * float(d.mean()), 1), round(100 * float(np.percentile(b, 2.5)), 1), round(100 * float(np.percentile(b, 97.5)), 1)]


def cell(name, idx, x, y, extra=None):
    idx = list(idx); n = len(idx)
    r = dict(stratum=name, n=n)
    if n:
        xi, yi = x[idx], y[idx]
        r.update(recon=round(100 * float(xi.mean()), 1), opp=round(100 * float(yi.mean()), 1), diff=boot(xi - yi),
                 only_recon=int(((xi == 1) & (yi == 0)).sum()), only_opp=int(((xi == 0) & (yi == 1)).sum()))
    if extra:
        r.update(extra)
    return r


def show(title, rows):
    print("\n" + title)
    for r in rows:
        if not r["n"]:
            print("  %-46s n=0" % r["stratum"]); continue
        d = r["diff"]
        print("  %-46s n=%3d  recon %5.1f  opp %5.1f  diff %+5.1f [%+5.1f, %+5.1f]  only recon %d / only opp %d%s" % (
            r["stratum"], r["n"], r["recon"], r["opp"], d[0], d[1], d[2], r["only_recon"], r["only_opp"],
            "  " + r["note"] if r.get("note") else ""))


def episode(d):
    """root program ok in simulation, first render ok (measurer + gate), call count -- all by the online predicate."""
    st = json.load(open(d + "/state.json")); tj = json.load(open(d + "/task.json"))
    tg = {t["name"]: t["value"] for t in tj["targets"]}
    sims = st.get("sims") or {}; keys = list(sims)
    vids = sorted((st.get("videos") or {}).items(), key=lambda kv: int(kv[0].rsplit("-v", 1)[1]))

    def sim_ok(s):
        return bool(s.get("ok")) and all(within_tol(n, (s.get("key_quantities") or {}).get(n), v) for n, v in tg.items())

    def vid_ok(v):
        q = (v.get("measure") or {}).get("quantities") or {}
        return all((q.get(n) or {}).get("status") == "ok" and within_tol(n, q[n].get("value"), val) for n, val in tg.items()) \
            and bool((v.get("gate") or {}).get("pass"))
    return dict(root=keys[0] if keys else None, root_ok=sim_ok(sims[keys[0]]) if keys else False, n_sims=len(keys),
                calls=st.get("calls_used"), v1_ok=vid_ok(vids[0][1]) if vids else False, n_vid=len(vids),
                v1_sha=vids[0][1].get("render_sha256") if vids else None, v1_has_measure=bool(vids and vids[0][1].get("measure")),
                v1_on_root=(vids[0][1].get("sim_id") == keys[0]) if vids and keys else None)


# ------------------------------------------------------------------ test300 / unseen300 (equal calls, EXP-087)
m = jl(R83 + "per_clip_m014.jsonl"); sel = json.load(open(R87 + "selection.json"))["tasks"]
E = {(r["split"], r["role"], r["task"]): r for r in jl(R87 + "e_selected.jsonl")}
man_all = jl(R83 + "manifest_all.jsonl"); man3 = jl(R83 + "manifest3.jsonl")
EPDIR = {r["episode"]: r["episode_dir"] for r in man_all + man3 if r.get("episode") and r.get("episode_dir")}
ROW = {"test300": "Reconciliation (locked)", "unseen300": "Reconciliation (Unseen)"}
TASKS = {"test300": sorted({r["task"] for r in m if r["row"] == "Reconciliation (locked)"}),
         "unseen300": sorted({r["task"] for r in m if r["row"] == "27B SFT start (Unseen)"})}
ctl = collections.defaultdict(collections.Counter)
for r in m:
    if r["row"] == "Controlled render (single sample)":
        ctl[r["task"]][r["category"]] += 1
for sp in ("test300", "unseen300"):
    T = TASKS[sp]; assert len(T) == 300
    rec = {r["task"]: r for r in m if r["row"] == ROW[sp] and r.get("video")}
    x = np.array([float(bool(rec[t]["pass_e"])) if t in rec else 0.0 for t in T])
    y = np.array([float(bool(E[(sp, "pick_ci", t)]["pass_e"])) if (sp, "pick_ci", t) in E else 0.0 for t in T])
    info, chk = {}, collections.Counter()
    for t in T:
        if t not in rec or t not in sel[sp]:
            chk["no_recon_clip_or_no_pool"] += 1; continue
        dr, ds = EPDIR.get(rec[t]["episode"]), EPDIR.get(sel[sp][t]["episode"])
        if not (dr and ds and os.path.exists(dr + "/state.json") and os.path.exists(ds + "/state.json")):
            chk["no_state"] += 1; continue
        a, b = episode(dr), episode(ds)
        chk["same_root"] += int(a["root"] == b["root"]); chk["with_state"] += 1
        chk["ci_matches_calls"] += int(sel[sp][t]["c_i"] == min(8, int(a["calls"])))
        # the simulation-only agent does not measure inside its episode, so its first render's verdict comes from the offline
        # measurement of EXP-087: S-stop-m stops at the first pool render that passes, so "stop found at call 1" = v1 passes.
        sv1 = bool(sel[sp][t]["stop_found"]) and sel[sp][t]["stop_calls"] == 1
        chk["opp_v1_measured_in_episode"] += int(b["v1_has_measure"]); chk["opp_v1_episode_verdict_eq_offline"] += int(b["v1_ok"] == sv1)
        chk["same_v1_clip"] += int(a["v1_sha"] is not None and a["v1_sha"] == b["v1_sha"]); chk["recon_v1_pass_eq_ci1"] += int(a["v1_ok"] == (sel[sp][t]["c_i"] == 1))
        info[t] = dict(root_ok=a["root_ok"], rv1=a["v1_ok"], sv1=sv1, c_i=sel[sp][t]["c_i"], same_root=a["root"] == b["root"],
                       recon_cat=rec[t]["category"], opp_cat=E[(sp, "pick_ci", t)]["category"] if (sp, "pick_ci", t) in E else "missing")
    ix = {t: i for i, t in enumerate(T)}
    have = [ix[t] for t in T if t in info]
    rows = [cell("all 300 (registered EXP-087 number)", range(300), x, y), cell("tasks with both episodes on disk", have, x, y)]
    rows += [cell("A first program ok in simulation", [ix[t] for t in info if info[t]["root_ok"]], x, y),
             cell("A first program NOT ok in simulation", [ix[t] for t in info if not info[t]["root_ok"]], x, y)]
    for lab, f in (("C both first renders pass", lambda v: v["rv1"] and v["sv1"]), ("C both first renders fail", lambda v: not v["rv1"] and not v["sv1"]),
                   ("C recon v1 pass, opp v1 fail (selected)", lambda v: v["rv1"] and not v["sv1"]),
                   ("C recon v1 fail, opp v1 pass (selected)", lambda v: not v["rv1"] and v["sv1"])):
        rows.append(cell(lab, [ix[t] for t in info if f(info[t])], x, y))
    rows.append(cell("C both fail, and first program ok", [ix[t] for t in info if info[t]["root_ok"] and not info[t]["rv1"] and not info[t]["sv1"]], x, y))
    # by the agent's own call count: c_i == 1 means its first render passed in the episode. On unseen300 the first render is the
    # same clip in both arms (check same_v1_clip), so this split is shared; on test300 it is selected on the agent's own draw.
    rows.append(cell("D agent's first render passed (c_i = 1)", [ix[t] for t in info if info[t]["c_i"] == 1], x, y))
    rows.append(cell("D agent's first render failed (c_i >= 2)", [ix[t] for t in info if info[t]["c_i"] >= 2], x, y))
    for lab, f in (("both first renders pass", lambda v: v["rv1"] and v["sv1"]), ("both first renders fail", lambda v: not v["rv1"] and not v["sv1"]),
                   ("first program NOT ok", lambda v: not v["root_ok"])):
        S = [t for t in info if f(info[t])]
        print("  categories in '%s' (n=%d): recon %s | opp %s" % (lab, len(S), dict(collections.Counter(info[t]["recon_cat"] for t in S)),
                                                                 dict(collections.Counter(info[t]["opp_cat"] for t in S))))
    if sp == "test300":
        pw = {t: ctl[t]["program_wrong"] / max(1, sum(ctl[t].values())) for t in T}
        dr_ = {t: (ctl[t]["off"] / (ctl[t]["off"] + ctl[t]["follows"])) if (ctl[t]["off"] + ctl[t]["follows"]) else None for t in T}
        chk["ctl_tasks_16"] = sum(sum(ctl[t].values()) == 16 for t in T)
        rows += [cell("B controlled pool: no wrong program (0/16)", [ix[t] for t in T if pw[t] == 0], x, y),
                 cell("B controlled pool: some wrong (1-7 of 16)", [ix[t] for t in T if 0 < pw[t] < 0.5], x, y),
                 cell("B controlled pool: half or more wrong", [ix[t] for t in T if pw[t] >= 0.5], x, y)]
        dv = sorted(v for v in dr_.values() if v is not None); q1, q2 = dv[len(dv) // 3], dv[2 * len(dv) // 3]
        rows += [cell("B drift rate low third (<= %.2f)" % q1, [ix[t] for t in T if dr_[t] is not None and dr_[t] <= q1], x, y),
                 cell("B drift rate middle third", [ix[t] for t in T if dr_[t] is not None and q1 < dr_[t] <= q2], x, y),
                 cell("B drift rate high third (> %.2f)" % q2, [ix[t] for t in T if dr_[t] is not None and dr_[t] > q2], x, y),
                 cell("B drift rate undefined (no right program in pool)", [ix[t] for t in T if dr_[t] is None], x, y)]
    show("== %s: Reconciliation minus S_best_{c_i}_m, verified check, equal calls ==" % sp, rows)
    cats = collections.Counter((info[t]["recon_cat"], info[t]["opp_cat"]) for t in info)
    rc = collections.Counter(info[t]["recon_cat"] for t in info); oc = collections.Counter(info[t]["opp_cat"] for t in info)
    print("  categories recon", dict(rc), "| opp", dict(oc)); print("  checks", dict(chk))
    print("  mean c_i by first-program stratum: ok %.2f, not ok %s" % (
        np.mean([info[t]["c_i"] for t in info if info[t]["root_ok"]]),
        ("%.2f" % np.mean([info[t]["c_i"] for t in info if not info[t]["root_ok"]])) if any(not info[t]["root_ok"] for t in info) else "n/a"))
    OUT[sp] = dict(rows=rows, checks=dict(chk), recon_categories=dict(rc), opp_categories=dict(oc),
                   cross_categories={"%s|%s" % k: v for k, v in cats.items()})

# ------------------------------------------------------------------ hard76 (bf16), EXP-098
T = [os.path.basename(l.strip())[:-5] for l in open(CK + "/EXP-045t0/tasks_76.txt") if l.strip()]; assert len(T) == 76
base = collections.defaultdict(dict)
for r in jl(R83 + "per_clip_hard76_bf16.jsonl"):
    base[r["row"]][r["task"]] = r
R = base["Reconciliation (Hard76, 397B bf16)"]; P = {r["task"]: r for r in jl(R98 + "per_clip_s2pick.jsonl")}
byv = {c["video"]: c for c in jl(R98 + "per_clip_p1_sprime.jsonl")}
cand = collections.defaultdict(list)
for r in jl(R98 + "s2_candidates.jsonl"):
    cand[r["task"]].append(r)


def find(ep):
    for pat in (CK + "/EXP-098/stage1/episodes/" + ep, CK + "/EXP-098/stage1b/episodes/" + ep, CK + "/EXP-061/*/episodes/" + ep,
                CK + "/EXP-093/*/episodes/" + ep):
        g = glob.glob(pat + "/state.json")
        if g:
            return os.path.dirname(g[0])
    return None


def pick(t, k):
    cs = [c for c in sorted(cand[t], key=lambda c: c["k"]) if c["k"] < k and not c.get("n_missing")]
    if not cs:
        return 0.0
    p = min(cs, key=lambda c: (c["sel"] if c["sel"] is not None else math.inf, -c["conf"], c["k"]))
    return float(bool(byv[p["vid"]]["pass_e"]))


x = np.array([float(bool(R[t]["pass_e"])) for t in T]); y8 = np.array([float(bool(P[t]["pass_e"])) for t in T])
info, chk = {}, collections.Counter()
for t in T:
    dr, ds = find(R[t]["episode"]), find(P[t]["episode"])
    if not (dr and ds):
        chk["no_state"] += 1; continue
    a, b = episode(dr), episode(ds)
    chk["with_state"] += 1; chk["same_root"] += int(a["root"] == b["root"]); chk["root_ok_agree"] += int(a["root_ok"] == b["root_ok"])
    info[t] = dict(root_ok=a["root_ok"], root_ok_opp=b["root_ok"], c_i=min(8, int(a["calls"] or 8)), rv1=a["v1_ok"],
                   recon_prog_ok=bool(R[t].get("program_ok")), opp_prog_ok=bool(P[t].get("program_ok")), n_sims=a["n_sims"], opp_sims=b["n_sims"])
yci = np.array([pick(t, info[t]["c_i"]) if t in info else pick(t, 8) for t in T])
assert all(pick(t, 8) == float(bool(P[t]["pass_e"])) for t in T), "pick rule replay does not reproduce the delivered pick"
ix = {t: i for i, t in enumerate(T)}
for nm, y in (("S' + pick of 8 (registered EXP-098 number; opp re-simulates up to 39 times, 8 renders)", y8),
              ("S' + pick among the first c_i renders (equal renders; opp still re-simulates up to 39 times)", yci)):
    rows = [cell("all 76", range(76), x, y),
            cell("A first program ok in simulation", [ix[t] for t in info if info[t]["root_ok"]], x, y),
            cell("A first program NOT ok in simulation", [ix[t] for t in info if not info[t]["root_ok"]], x, y),
            cell("t43hs 40", [ix[t] for t in T if "t43hs" in t], x, y), cell("C2-sel 36", [ix[t] for t in T if "t43hs" not in t], x, y)]
    show("== hard76 (bf16): Reconciliation minus " + nm + ", verified check ==", rows)
    OUT["hard76|" + nm[:22]] = rows
no = [t for t in info if not info[t]["root_ok"]]; ok = [t for t in info if info[t]["root_ok"]]
print("  checks", dict(chk))
for lab, S in (("first program ok", ok), ("first program NOT ok", no)):
    if S:
        print("  %-22s n=%2d  final program right: recon %d, opp %d | mean sims recon %.1f, opp %.1f | mean c_i %.2f" % (
            lab, len(S), sum(info[t]["recon_prog_ok"] for t in S), sum(info[t]["opp_prog_ok"] for t in S),
            np.mean([info[t]["n_sims"] for t in S]), np.mean([info[t]["opp_sims"] for t in S]), np.mean([info[t]["c_i"] for t in S])))
OUT["hard76_checks"] = dict(chk)
here = os.path.dirname(os.path.abspath(__file__)); tmp = here + "/replay_out.json.tmp"
json.dump(OUT, open(tmp, "w"), indent=1, ensure_ascii=False); os.replace(tmp, here + "/replay_out.json")
