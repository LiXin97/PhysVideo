"""EXP-007d report-only add-on: GEOPHYS (the formal G) on the EXP-003c H300 clips, for one "report only" row in the
human-ratings block of tab:checks, next to "same for VLM judge / WMReward". Not part of an approved spec's reading rules
(research request 10-16); computes only, interprets nothing.

Metric = the one the VLM judge / WMReward comparison uses (EXP-003 "control scores": "compute their partial correlations the same way"; EXP-003c
reading rules; tools/exp003c/summary.py rule2 `control_scores` = triple_block(rows, H, mkey=vlm|wmr)):
  Spearman partial rho(score, H | F_peak) on the 280 H300 analysis clips (role "analysis"): rank-transform, partial
  correlation of the rank correlations, ranks recomputed inside every resample; task-clustered bootstrap, 10,000
  resamples of the sorted distinct task ids (A1.boot_idx, seed 0), 95 % percentile interval. Computed by summary.py's own
  triple_block / cluster_boot (imported, not re-implemented), so the row is on the identical basis.
  v3 (D-158, docs/PROTOCOL_v3.md): next to the partial rho, every score row also carries spline5 = Pearson correlation of
  the residuals of rank(score) and rank(label), each regressed on a natural cubic spline of log F_peak (5 df + intercept,
  knots at the resample's quantiles, refit in every resample), same task-clustered bootstrap (10,000, A1.boot_idx seed
  0, 95% percentile CI); computed by summary.py's own spline_block / st_spline (imported, not re-implemented). spline5 is
  listed first (PROTOCOL v3: the A5 "report only" part also leads with spline5), partial rho alongside; both are
  descriptive only ("report only") here. Pre-v3 keys keep their meaning: <score> = the partial-rho triple, row "point" /
  "ci95" / "n_nan_boot" = partial rho; new keys <score>_spline5, G_by_condition_spline5, row spline5_point /
  spline5_ci95 / spline5_n_nan_boot.
Labels:
  H    human physics rating = mean q1 over annotators (exp/results/EXP-003c/labels.jsonl, summary.load_labels, exactly as
       summary.human_robustness builds it): the tab:checks row. Until labels.jsonl exists this part is "skipped".
  H_m  model proxy, report only (EXP-003c rule 2): mean q1 of the valid judges (QC >= 30 of 40; summary.readout's rule,
       mirrored in hm_map and checked against summary.readout in --selftest) on the same 280 clips.
Score:
  G = -(formal G score). Formal G = what EXP-007d's test readout used (selector_test.json main_readout: config,
  seed_version; avg8 = the file `score` = per clip the mean over VOneNet seeds 0-7 of the fused score, seed0 =
  seed_scores["0"]). Minus so that higher = more plausible, the orientation of M and the VLM score. WMReward is NOT oriented this way in the pack:
  the pack's `wmr` (EXP-003/pack_v1/clips.jsonl, 0.36-0.50) is the RAW surprise, lower = more plausible (this comment said 'surprise negated' until 2026-11-03,
  WMR-FIX; the A5 rows computed on the raw field carry the sign of surprise, flip it to read 'higher = more plausible'). GEOPHYS has no single-clip score: a clip's score is its rank fusion within its own task's
  16 candidates, so every H300 clip keeps the score of the pool it was generated in (ctl -> scores_sel_<C>, t2v / picked
  -> scores_t2vsel_<C>), joined by geophys_score.py h300 into CK/EXP-007d/scores_h300_<C>.jsonl. QC clips: no pool.
Also on the same clips with the same function: M, vlm, wmr (reference only -- the paper's VLM / WMReward rows come from
the EXP-003c readout, not from here), the full st_triple set for G (rho_G_F, rho_G_H, partial_H_F_given_G), and G by
condition (EXP-003 rule 4, report only).
Outputs: exp/results/EXP-007d/<name>.json + <name>.md (atomic writes), --name default h300_readout_v3 (the pre-v3 files
  h300_readout.json / .md of 2026-10-16 are left untouched).
usage: python tools/exp007d/h300_readout.py            (real files, defaults below)
       python tools/exp007d/h300_readout.py --selftest (synthetic data only)
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
R = PV + "/exp/results"
QC = ("qc_right", "qc_wrong")
SCORES = ("G", "M", "vlm", "wmr")
METRIC = ("Spearman partial rho(score, H | F_peak), 280 H300 analysis clips, task-clustered bootstrap 10,000 "
          "(A1.boot_idx, seed 0), 95% percentile CI; tools/exp003c/summary.py triple_block (= EXP-003c control_scores)")
METRIC_SPLINE5 = ("spline5 = correlation of rank(score), rank(H) residuals after ns(log F_peak, 5 df) + intercept, knots at "
                  "the resample's quantiles, refit in every resample; same clips and task-clustered bootstrap 10,000 "
                  "(A1.boot_idx, seed 0), 95% percentile CI; tools/exp003c/summary.py spline_block (PROTOCOL v3 / D-158: "
                  "listed first, partial rho alongside; report only here)")


def load_summary():
    sp = importlib.util.spec_from_file_location("exp003c_summary", os.path.join(PV, "tools", "exp003c", "summary.py"))
    S = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(S)
    return S


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rd(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def atomic_write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if open(path).read() != text:
        raise OSError("read-back mismatch after write: " + path)


# ---------------------------------------------------------------------------------------------------- inputs --
def formal_g(selector_test):
    """(config, seed_version, selector) the EXP-007d test readout used as the formal G (main_readout)."""
    m = json.load(open(selector_test))["main_readout"]
    return {"config": m["config"], "seed_version": m["seed_version"], "selector": m["selector"],
            "main_version": m.get("main_version"), "source": selector_test + " main_readout"}


def g_value(row, seed_version):
    if row.get("score") is None:
        return None
    if seed_version == "seed0" and row.get("seed_scores"):
        v = row["seed_scores"].get("0")
        return None if v is None else float(v)
    return float(row["score"])


def load_g(path, fg):
    """{video_id: -score} for rows with a score; refuses a file of another config or with a sha256 mismatch."""
    rows = rd(path)
    cfgs = {r.get("config") for r in rows}
    if cfgs != {fg["config"]}:
        raise SystemExit(f"{path}: config {sorted(map(str, cfgs))} != formal G config {fg['config']}")
    bad = [r["video_id"] for r in rows if r.get("staged_sha256_ok") is False]
    if bad:
        raise SystemExit(f"{path}: staged clip sha256 differs from the H300 list for {bad[:3]}")
    out = {}
    for r in rows:
        v = g_value(r, fg["seed_version"])
        if v is not None and np.isfinite(v):
            out[r["video_id"]] = -v
    return out, rows


def hm_map(S, a):
    """item_code -> H_m: summary.readout's rule (QC on the 40 pack QC clips, valid iff >= QC_MIN, incomplete judges
    skipped unless --allow_incomplete, H_m = mean q1 of the valid judges that parsed the clip)."""
    checks = S.structure(a)
    C = S.load_calls(a.calls, keep_values=True)
    lab = {k: r.get("labels") for k, r in C["formal"].items()}
    pack = S.rd(a.pack)
    qcrows = [r for r in pack if r["condition"] in S.QC]
    ok_j, qc = [], {}
    for j in checks["judges_present"]:
        if checks["judge_coverage"][j] == "incomplete" and not a.allow_incomplete:
            qc[j] = "incomplete (not used)"
            continue
        n_ok = 0
        for r in qcrows:
            l = lab.get(("pack", r["item_code"], j))
            n_ok += bool(l is not None and (l["q1"] >= 4 if r["condition"] == "qc_right" else l["q3"] == "N"))
        qc[j] = {"n_correct": n_ok, "n_clips": len(qcrows), "valid": n_ok >= S.QC_MIN}
        if n_ok >= S.QC_MIN:
            ok_j.append(j)
    valid = [j for j in S.JUDGES if j in ok_j]
    hm = {}
    for r in pack:
        ls = [lab.get(("pack", r["item_code"], j)) for j in valid]
        hm[r["item_code"]] = S.mean_or_none([l["q1"] for l in ls if l is not None])
    return hm, valid, qc


def human_map(S, labels):
    H = collections.defaultdict(list)
    for r in S.load_labels(labels):
        if r["q1"] is not None:
            H[r["item_code"]].append(r["q1"])
    return {k: S.mean_or_none(v) for k, v in H.items()}


# --------------------------------------------------------------------------------------------------- readout --
def blocks(S, rows, hkey):
    """rows already restricted to clips with G and the label: G / M / vlm / wmr spline5 blocks (<score>_spline5) and
    partial-rho triples (<score>) + G by condition (both)."""
    out = {"n_clips": len(rows), "n_tasks": len({r["task_id"] for r in rows}), "primary": "spline5",
           "spline5_note": "<score>_spline5 = spline5 (listed first, PROTOCOL v3 / D-158), <score> = partial-rho triple; "
                           "both report only"}
    for m in SCORES:
        out[m + "_spline5"] = S.spline_block(rows, hkey, mkey=m)
        out[m] = S.triple_block(rows, hkey, mkey=m)
    g = collections.defaultdict(list)
    for r in rows:
        g[r["condition"]].append(r)
    out["G_by_condition_spline5"] = {c: S.spline_block(v, hkey, mkey="G") for c, v in sorted(g.items())}
    out["G_by_condition"] = {c: S.triple_block(v, hkey, mkey="G") for c, v in sorted(g.items())}
    return out


def row_of(b):
    t = b.get("G", {})
    if "skipped" in t or "partial_M_H_given_F" not in t:
        return {"status": "skipped", "why": t.get("skipped")}
    p = t["partial_M_H_given_F"]
    sp = b.get("G_spline5", {}).get("spline5_rho") or {}
    return {"status": "ok", "point": p["point"], "ci95": p["ci95"], "n_clips": t["n_clips"], "n_tasks": t["n_tasks"],
            "n_nan_boot": p["n_nan_boot"], "point_is": "partial rho (pre-v3 field); spline5 in spline5_*",
            "spline5_point": sp.get("point"), "spline5_ci95": sp.get("ci95"), "spline5_n_nan_boot": sp.get("n_nan_boot")}


def readout(a):
    S = load_summary()
    fg = formal_g(a.selector_test)
    G, grows = load_g(a.scores, fg)
    h300, pack = rd(a.h300), {r["item_code"]: r for r in rd(a.pack)}
    ana = []
    for h in h300:
        if h["role"] != "analysis":
            continue
        r = dict(pack[h["item_code"]])
        r["G"] = G.get(r["video_id"])
        ana.append(r)
    miss_g = [r["video_id"] for r in ana if r["G"] is None]
    withg = [r for r in ana if r["G"] is not None]
    res = {"what": "GEOPHYS (formal G) on the EXP-003c H300 clips, report-only row for tab:checks' human block",
           "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "metric": METRIC, "metric_spline5": METRIC_SPLINE5,
           "protocol": "docs/PROTOCOL_v3.md (D-158): spline5 listed first, partial rho alongside; both report only here",
           "formal_G": dict(fg, sign="G = -score (GEOPHYS: lower = more plausible), so higher = more plausible like M / vlm / wmr"),
           "pool_rule": "GEOPHYS scores a clip only within its task's 16-candidate batch: ctl clips from scores_sel_<C> "
                        "(EXP-002 sel controlled pool), t2v / picked from scores_t2vsel_<C> (EXP-002 sel T2V pool); the "
                        "partial rho therefore pools within-task ranks across tasks and conditions (VLM / WMReward / M "
                        "are absolute per-clip scores)",
           "inputs": {"scores": a.scores, "scores_md5": md5(a.scores), "h300": a.h300, "h300_md5": md5(a.h300),
                      "pack": a.pack, "pack_md5": md5(a.pack), "labels": a.labels, "labels_present": os.path.exists(a.labels),
                      "calls": a.calls, "selector_test": a.selector_test,
                      "pool_files": sorted({(r.get("pool"), r.get("pool_md5")) for r in grows if r.get("pool")})},
           "clips": {"h300_rows": len(h300), "analysis": len(ana), "with_G": len(withg), "missing_G": miss_g,
                     "qc_no_pool": sum(1 for r in grows if r.get("no_pool")),
                     "analysis_by_condition": dict(collections.Counter(r["condition"] for r in ana))}}
    # human H (the tab:checks row)
    if os.path.exists(a.labels):
        H = human_map(S, a.labels)
        rows = [dict(r, H=H.get(r["item_code"])) for r in withg]
        rows = [r for r in rows if r["H"] is not None]
        res["human_H"] = blocks(S, rows, "H")
        res["human_H"]["n_analysis_without_H"] = len(withg) - len(rows)
    else:
        res["human_H"] = {"skipped": "labels.jsonl not present (%s)" % a.labels}
    res["tab_checks_row"] = dict({"label": "H = mean human q1 (physical plausibility), H300 analysis clips",
                                  "row": "same for GEOPHYS (report only)"},
                                 **(row_of(res["human_H"]) if "skipped" not in res["human_H"]
                                    else {"status": "skipped", "why": res["human_H"]["skipped"]}))
    # model proxy H_m (report only)
    if os.path.exists(a.calls):
        hm, valid, qc = hm_map(S, a)
        rows = [dict(r, H_m=hm.get(r["item_code"])) for r in withg]
        rows = [r for r in rows if r["H_m"] is not None]
        res["proxy_H_m"] = {"valid_judges": valid, "judge_qc": qc, "note": "model proxy (EXP-003c part B), report only"}
        if valid:
            res["proxy_H_m"].update(blocks(S, rows, "H_m"))
            res["proxy_H_m"]["row"] = row_of(res["proxy_H_m"])
        else:
            res["proxy_H_m"]["skipped"] = "no valid judge"
    else:
        res["proxy_H_m"] = {"skipped": "model_calls.jsonl not present (%s)" % a.calls}
    return res


def fmt(d):
    if not d or "point" not in d:
        return "n/a"
    ci = d.get("ci95")
    return "%+.3f [%s]" % (d["point"], ", ".join("%+.3f" % x for x in ci)) if ci else "%+.3f" % d["point"]


def md(res):
    fg = res["formal_G"]
    L = ["# EXP-007d add-on: GEOPHYS on the H300 clips (report only)", "",
         "Written by tools/exp007d/h300_readout.py at %s. Computes only; no interpretation." % res["when"], "",
         "- Formal G: config `%s`, seed version `%s` (selector `%s`), from %s. %s." % (
             fg["config"], fg["seed_version"], fg["selector"], os.path.basename(fg["source"].split()[0]), fg["sign"]),
         "- spline5 (listed first): " + res["metric_spline5"] + ".",
         "- Partial rho (alongside): " + res["metric"] + ".",
         "- Pool rule: " + res["pool_rule"] + ".",
         "- Clips: %d H300 rows, %d analysis, %d with G (missing: %s), %d QC clips without a pool (not analysis clips)." % (
             res["clips"]["h300_rows"], res["clips"]["analysis"], res["clips"]["with_G"],
             ", ".join(res["clips"]["missing_G"]) or "none", res["clips"]["qc_no_pool"]), ""]
    for key, title in (("human_H", "Human H (tab:checks row)"), ("proxy_H_m", "Model proxy H_m (report only)")):
        b = res[key]
        L.append("## " + title)
        if "skipped" in b:
            L += ["", "Skipped: " + b["skipped"], ""]
            continue
        if key == "proxy_H_m":
            L.append("Valid judges: " + ", ".join(b["valid_judges"]))
        L += ["", "| score | n clips / tasks | spline5 rho(score, label given ns(log F_peak, 5 df)) [95% CI] | n_nan_boot "
                  "| partial rho(score, label given F_peak) [95% CI] | n_nan_boot | rho(score, F_peak) |",
              "|---|---|---|---|---|---|---|"]
        for m in SCORES:
            t, sp = b[m], b[m + "_spline5"]
            if "skipped" in t or "skipped" in sp:
                L.append("| %s | - | skipped: %s | - | skipped: %s | - | - |" % (m, sp.get("skipped", "-"), t.get("skipped", "-")))
                continue
            L.append("| %s%s | %d / %d | %s | %d | %s | %d | %s |" % (
                m, " (GEOPHYS, -score)" if m == "G" else " (reference)", t["n_clips"], t["n_tasks"],
                fmt(sp["spline5_rho"]), sp["spline5_rho"]["n_nan_boot"], fmt(t["partial_M_H_given_F"]),
                t["partial_M_H_given_F"]["n_nan_boot"], fmt(t["rho_M_F"])))
        L += ["", "G by condition (report only), spline5 / partial rho: " + "; ".join(
            "%s %s / %s" % (c, fmt(b["G_by_condition_spline5"][c].get("spline5_rho")), fmt(t.get("partial_M_H_given_F")))
            for c, t in b["G_by_condition"].items()), ""]
    return "\n".join(L) + "\n"


def run(a):
    res = readout(a)
    atomic_write(os.path.join(a.out, a.name + ".json"), json.dumps(res, indent=1, ensure_ascii=False))
    atomic_write(os.path.join(a.out, a.name + ".md"), md(res))
    print(json.dumps({"written": [os.path.join(a.out, a.name + e) for e in (".json", ".md")],
                      "tab_checks_row": res["tab_checks_row"], "with_G": res["clips"]["with_G"]}))
    return res


# -------------------------------------------------------------------------------- selftest (synthetic only) --
def selftest():
    S = load_summary()
    J6, GM = "gpt-6.1-sol", "gemini-3.8-flash"
    root = tempfile.mkdtemp(prefix="h300_readout_selftest_")
    n_ok = [0]

    def ok(name, cond, extra=""):
        print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(extra)))
        if not cond:
            raise SystemExit("selftest failed: " + name)
        n_ok[0] += 1

    def args(fa, scores, st, out):
        return argparse.Namespace(scores=scores, h300=fa.h300, pack=fa.pack, labels=fa.labels, calls=fa.calls, b=fa.b,
                                  selector_test=st, out=out, allow_incomplete=False, name="h300_readout_v3")
    try:
        fa, plan, _, ana, _ = S._fake(os.path.join(root, "in"), 41, [GM, J6], qc_bad={GM: 0, J6: 0})
        pack = {r["item_code"]: r for r in rd(fa.pack)}
        h300 = rd(fa.h300)
        Hh = human_map(S, fa.labels)
        rng = np.random.default_rng(7)
        st = os.path.join(root, "selector_test.json")
        json.dump({"main_readout": {"config": "gens", "seed_version": "avg8", "selector": "gens", "main_version": "orig"}},
                  open(st, "w"))

        def write_scores(path, fn, drop=(), config="gens", sha_bad=None):
            rows = []
            for h in h300:
                p = pack[h["item_code"]]
                if h["role"] != "analysis":
                    rows.append(dict(video_id=p["video_id"], item_code=h["item_code"], config=config, pool=None, no_pool=True,
                                     score=None))
                    continue
                s = None if p["video_id"] in drop else fn(h["item_code"])
                rows.append(dict(video_id=p["video_id"], item_code=h["item_code"], config=config, pool="sel", no_pool=False,
                                 pool_md5="x", score=s, seed_scores={str(i): (None if s is None else s + 10.0 * (i == 0))
                                                                   for i in range(8)},
                                 staged_sha256_ok=(False if p["video_id"] == sha_bad else None)))
            with open(path, "w") as f:
                f.write("".join(json.dumps(r) + "\n" for r in rows))
        # planted: GEOPHYS score low when the human rating is high (lower = more plausible)
        sc = os.path.join(root, "scores_h300_gens.jsonl")
        write_scores(sc, lambda c: -Hh[c] + rng.normal(0, 0.5))
        out = os.path.join(root, "out")
        res = run(args(fa, sc, st, out))
        tr = res["tab_checks_row"]
        ok("planted G effect: tab row ok, point > 0.3 and CI above 0 (sign: G = -score)",
           tr["status"] == "ok" and tr["point"] > 0.3 and tr["ci95"][0] > 0, tr)
        ok("280 analysis clips with G, 20 QC without a pool", res["clips"]["with_G"] == 280 and res["clips"]["qc_no_pool"] == 20
           and tr["n_clips"] == 280, res["clips"])
        hr = S.human_robustness(fa, pack, h300)
        ok("M reference block == summary.human_robustness triple_M_H_F (same clips, same H, same function)",
           res["human_H"]["M"] == hr["triple_M_H_F"], (res["human_H"]["M"].get("partial_M_H_given_F"),
                                                       hr["triple_M_H_F"].get("partial_M_H_given_F")))
        rows_h = [dict(pack[h["item_code"]], H=Hh.get(h["item_code"])) for h in h300 if h["role"] == "analysis"]
        ok("vlm / wmr reference blocks == summary.triple_block(mkey=vlm / wmr) on the human rows",
           res["human_H"]["vlm"] == S.triple_block(rows_h, "H", mkey="vlm")
           and res["human_H"]["wmr"] == S.triple_block(rows_h, "H", mkey="wmr"))
        ok("G block's partial == triple_block(mkey='G') on rows with G = -score",
           res["human_H"]["G"]["partial_M_H_given_F"]["point"] == tr["point"])
        ok("v3: M spline5 block == summary.human_robustness spline5_rho_M_H_given_logF (same clips, same function)",
           res["human_H"]["M_spline5"] == hr["spline5_rho_M_H_given_logF"],
           (res["human_H"]["M_spline5"].get("spline5_rho"), hr["spline5_rho_M_H_given_logF"].get("spline5_rho")))
        ok("v3: vlm / wmr spline5 blocks == summary.spline_block(mkey=vlm / wmr) on the human rows",
           res["human_H"]["vlm_spline5"] == S.spline_block(rows_h, "H", mkey="vlm")
           and res["human_H"]["wmr_spline5"] == S.spline_block(rows_h, "H", mkey="wmr"))
        rows_g = [dict(pack[h["item_code"]], H=Hh.get(h["item_code"]),
                       G=-[json.loads(l) for l in open(sc) if json.loads(l)["item_code"] == h["item_code"]][0]["score"])
                  for h in h300 if h["role"] == "analysis"]
        ok("v3: G spline5 == spline_block(mkey='G') on rows with G = -score; tab row carries it, partial unchanged",
           res["human_H"]["G_spline5"] == S.spline_block(rows_g, "H", mkey="G")
           and tr["spline5_point"] == res["human_H"]["G_spline5"]["spline5_rho"]["point"] and tr["spline5_point"] > 0.3
           and tr["spline5_ci95"][0] > 0 and tr["spline5_n_nan_boot"] == 0
           and (tr["point"], tr["ci95"]) == (res["human_H"]["G"]["partial_M_H_given_F"]["point"],
                                             res["human_H"]["G"]["partial_M_H_given_F"]["ci95"]), tr)
        ok("v3: spline5 listed first; G_by_condition_spline5 has the same conditions",
           res["human_H"]["primary"] == "spline5" and list(res["human_H"]).index("G_spline5") < list(res["human_H"]).index("G")
           and set(res["human_H"]["G_by_condition_spline5"]) == set(res["human_H"]["G_by_condition"]))
        _, _, internals = S.readout(fa, S.structure(fa))
        hm, valid, _ = hm_map(S, fa)
        ok("H_m == summary.readout's H_m for every pack clip, valid judges equal",
           all(hm[c] == internals["pack"][c]["H_m"] for c in pack) and valid == [J6, GM] == list(S.JUDGES),
           [(c, hm[c], internals["pack"][c]["H_m"]) for c in pack if hm[c] != internals["pack"][c]["H_m"]][:3] + [valid])
        ok("proxy block present, both judges valid", res["proxy_H_m"]["valid_judges"] == [J6, GM]
           and res["proxy_H_m"]["row"]["status"] == "ok", res["proxy_H_m"].get("row"))
        ok("v3: pre-v3 proxy fields kept (note not overwritten by blocks()), spline5 row fields present",
           res["proxy_H_m"]["note"] == "model proxy (EXP-003c part B), report only" and "spline5_note" in res["proxy_H_m"]
           and res["proxy_H_m"]["row"]["spline5_ci95"] is not None, res["proxy_H_m"].get("note"))
        mdt = open(os.path.join(out, "h300_readout_v3.md")).read()
        ok("md written (v3 name only) with the G row and the spline5 column first",
           "GEOPHYS, -score" in mdt and mdt.index("| spline5 rho") < mdt.index("| partial rho")
           and not os.path.exists(os.path.join(out, "h300_readout.md")))
        # sign flip: score high when H high -> negative partial
        sc2 = os.path.join(root, "scores_flip.jsonl")
        write_scores(sc2, lambda c: Hh[c] + rng.normal(0, 0.5))
        r2 = readout(args(fa, sc2, st, out))
        ok("sign: score rising with H gives a negative row", r2["tab_checks_row"]["point"] < -0.3, r2["tab_checks_row"])
        # seed0 version reads seed_scores['0'] (= score + 10 here: same ranks, so same partial; check the values used)
        json.dump({"main_readout": {"config": "gens", "seed_version": "seed0", "selector": "gens@s0"}}, open(st + "0", "w"))
        G0, _ = load_g(sc, formal_g(st + "0"))
        Ga, _ = load_g(sc, formal_g(st))
        ok("seed0 reads seed_scores['0'], avg8 reads score", all(abs(G0[v] - (Ga[v] - 10.0)) < 1e-9 for v in Ga))
        # one analysis clip without a G score: listed, 279 used
        drop = pack[[h for h in h300 if h["role"] == "analysis"][3]["item_code"]]["video_id"]
        sc3 = os.path.join(root, "scores_drop.jsonl")
        write_scores(sc3, lambda c: -Hh[c] + rng.normal(0, 0.5), drop=(drop,))
        r3 = readout(args(fa, sc3, st, out))
        ok("missing G listed, 279 clips used", r3["clips"]["missing_G"] == [drop] and r3["tab_checks_row"]["n_clips"] == 279)
        # refusals: other config; sha256 mismatch
        sc4 = os.path.join(root, "scores_cfg.jsonl")
        write_scores(sc4, lambda c: 0.0, config="gdef")
        try:
            readout(args(fa, sc4, st, out))
            ok("config mismatch refused", False)
        except SystemExit as e:
            ok("config mismatch refused", "formal G config" in str(e), e)
        sc5 = os.path.join(root, "scores_sha.jsonl")
        write_scores(sc5, lambda c: 0.0, sha_bad=drop)
        try:
            readout(args(fa, sc5, st, out))
            ok("sha256 mismatch refused", False)
        except SystemExit as e:
            ok("sha256 mismatch refused", "sha256" in str(e), e)
        # labels absent: human part skipped, proxy still computed
        fb, _, _, _, _ = S._fake(os.path.join(root, "in_nolab"), 42, [GM, J6], qc_bad={GM: 0, J6: 0}, labels=False)
        pack_b = {r["item_code"]: r for r in rd(fb.pack)}
        hm_b, _, _ = hm_map(S, fb)
        h300_b = rd(fb.h300)
        with open(os.path.join(root, "scores_nolab.jsonl"), "w") as f:
            for h in h300_b:
                p = pack_b[h["item_code"]]
                an = h["role"] == "analysis"
                f.write(json.dumps(dict(video_id=p["video_id"], config="gens", no_pool=not an, pool="sel" if an else None,
                                        score=(-(hm_b[h["item_code"]] or 3.0) + rng.normal(0, 0.5)) if an else None)) + "\n")
        r6 = readout(args(fb, os.path.join(root, "scores_nolab.jsonl"), st, out))
        ok("labels absent: tab row skipped, proxy row computed",
           r6["tab_checks_row"]["status"] == "skipped" and r6["proxy_H_m"]["row"]["status"] == "ok"
           and r6["proxy_H_m"]["row"]["point"] > 0.3, (r6["tab_checks_row"], r6["proxy_H_m"].get("row")))
        print("selftest: %d checks passed" % n_ok[0])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--scores", default=None,
                    help="geophys_score.py h300 output (default CK/EXP-007d/scores_h300_<formal G config>.jsonl)")
    ap.add_argument("--h300", default=R + "/EXP-003c/h300_list.jsonl")
    ap.add_argument("--pack", default=R + "/EXP-003/pack_v1/clips.jsonl")
    ap.add_argument("--labels", default=R + "/EXP-003c/labels.jsonl")
    ap.add_argument("--calls", default=R + "/EXP-003c/model_calls.jsonl")
    ap.add_argument("--b", default=R + "/EXP-003b/pack_v1/clips.jsonl", help="EXP-003b clips (summary.structure needs it)")
    ap.add_argument("--selector_test", default=R + "/EXP-007d/selector_test.json")
    ap.add_argument("--allow_incomplete", action="store_true")
    ap.add_argument("--out", default=R + "/EXP-007d")
    ap.add_argument("--name", default="h300_readout_v3", help="output basename (<out>/<name>.json, .md); the pre-v3 "
                    "h300_readout.json / .md are not overwritten by default")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    a.scores = a.scores or CK + "/EXP-007d/scores_h300_%s.jsonl" % formal_g(a.selector_test)["config"]
    run(a)


if __name__ == "__main__":
    main()
