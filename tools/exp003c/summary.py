"""EXP-003c part B readout (model proxy; spec exp/queue/EXP-003c.md "readout rules"2, 3, 4, 5, with EXP-003 rules 1/4 and
EXP-003b rules 1/2 as referenced; D-081, D-082 + add. 2). Writes files only; prints structural checks, never a readout or
a QC outcome.

Modes (default = --dry_schema, so an accidental run on the real files is harmless):
  --dry_schema  counts formal / trial / error rows per judge and set, prompt_sha, duplicate and unresolved-error keys, judge
                coverage, and join coverage (every formal item_code in its clips file, set field consistent, H300 list in
                pack_v1, labels.jsonl item codes in H300). `labels` / `attempts` of the calls and every score field of the
                clips files (M, F, pass, ...) are dropped at parse time and never held in memory.
  --run         the readout below on the real files -> <out>/summary_model.json, model_qc.json, and the model-proxy
                section of summary.md (between markers; other sections of the file are kept).
  --selftest    fabricates inputs in the exact schemas in a temp dir (edge cases: q2 NA from one / all valid judges,
                parse_failed rows, error rows, trial rows that must be ignored, invalid / absent / incomplete judge,
                planted M effect, F-only confound) and runs the --run path end to end with assertions.
Only kind="formal" rows are used (first formal row of a (set, item_code, judge) key is the sample; duplicates counted).
Judges gpt-6.1-sol, gemini-3.8-flash; status: absent (no formal row: no key under "judges") / incomplete (an expected item
has no formal row: no readout unless --allow_incomplete) / valid / invalid (QC). A parse failure (labels null) is a
missing value for that judge and that clip.
Definitions:
  QC (spec "QC"): 40 pack clips; qc_right correct iff q1 >= 4, qc_wrong correct iff q3 == "N"; unparsed = incorrect;
     valid iff >= 30/40.
  H_m = mean q1 of the valid judges that parsed the clip (missing if none). M, F_peak, F_mean, M_capped, M_newgate are
     used as given in exp/results/EXP-003/pack_v1/clips.jsonl.
  Spearman rho = Pearson correlation of average ranks (ties -> mean rank). Partial Spearman rho(X, Y | Z): rank-transform
     X, Y, Z, then (r_XY - r_XZ r_YZ) / sqrt((1 - r_XZ^2)(1 - r_YZ^2)) on the rank correlations (textbook definition;
     EXP-003 says only "Spearman partial correlation"). Ranks are recomputed inside every resample.
  Task-clustered bootstrap: A1.boot_idx(n_tasks) = numpy default_rng(0).integers(0, T, (10000, T)) over the sorted distinct
     task ids of the clips used; each resampled task brings all its clips (with multiplicity); 95% percentile interval.
     Resamples where a statistic is undefined (constant ranks) are dropped and counted (n_nan_boot).
Primary validity statistic (D-158, docs/PROTOCOL_v3.md, approved 2026-10-17T07:48Z; replaces v1 §0 item 6.1): spline5
  (defined below) for rule 2 (a) with the model proxy H_m and for the human blocks on H300 (human robustness, rule 3)
  when labels.jsonl exists. Supplementary checks in the same table, NOT used for the decision: the original partial rho
  and strat20 (20-stratum stratified Spearman). strat5 is kept, labelled "known not conservative (D-082 add. 5), appendix
  only". The same order (spline5 first, partial rho alongside) holds for the control scores, the decomposition blocks,
  the sensitivity blocks (D-158 add. 1) and the per-judge appendix. Each such block carries "primary": "spline5" (and,
  where several statistics sit side by side, the keys of the primary / supplementary / appendix-only ones); every pre-v3
  output key is kept with its old meaning
  (only the text of the strat5 note and of the spline5 "method" string changed). This file computes and reports; it does
  not print or apply a pass / fail decision.
Readouts:
  rule 2, 788 analysis clips (pack conditions t2v / ctl / picked), clips without H_m dropped and counted:
    (a) PRIMARY (PROTOCOL v3): spline5 rho(M, H_m | log F_peak) with CI (a_spline5_rho_M_Hm_given_logF, = the
        spline5_rho of spline5_rho_M_Hm_given_logF); supplementary: partial rho(M, H_m | F_peak) with CI
        (a_partial_rho_M_Hm_given_F, the pre-v3 (a)) and strat20 (strat20_rho_M_Hm_F_20strata);
    (b) |rho(M, F_peak)| on all 788 clips (point; rho's CI also given);
    (c) rho(H_m, F_peak) with CI, and "does controlling F absorb M's effect" read as: rho(M, H_m) raw vs (a), their
        difference raw - partial with CI, and partial rho(H_m, F | M) (the judge's own dependence on motion beyond M);
    decompositions (EXP-003 rule 4): by phenomenon, by condition, single vs composite by task_id prefix (P* single,
 C* composite, research review of; the pack `composite` field is not used), each with its
        own clustered bootstrap (spline5 block "spline5" next to the partial "triple"); sensitivity (EXP-003 F
        definition / D-027 b / D-034): F_mean, M_capped, M_newgate for (a)/(c) on the full set, each swapping the same
        variable for spline5 as for the partial triple (D-158 add. 1): <name>_spline5 = spline5 with log F_mean as the
        confounder (F_mean) or with M_capped / M_newgate in place of M and log F_peak kept, listed first, the partial
        triple <name> alongside; per-judge appendix: the same with one judge's q1 in place of H_m (spline5 next to the
        partial triple).
    control scores (EXP-003 "control scores", report only): the same partial rho(score, H_m | F_peak) and (c) set with the pack
        fields `vlm` (VLM selection score) and `wmr` (WMReward score; the pack stores the RAW surprise, lower = more plausible, so rho(wmr, H_m) is negative when WMReward works; comment corrected 2026-11-03, WMR-FIX; A1's selector now also takes the smallest) in place of M;
        spline5 blocks vlm_spline5 / wmr_spline5 listed first, the partial triples vlm / wmr alongside.
    stratified Spearman with K strata (D-082 add. 4; K = 5 and K = 20): F_peak K-quantile strata (np.quantile
        linear-interpolated cut points at k/K, k = 1..K-1; a clip whose F equals a cut point goes to the lower stratum,
        so identical F values always share a stratum), Spearman rho(M, H_m) within each stratum (needs >= 3 clips and
        non-constant ranks, else the stratum is left out of the mean and counted), mean weighted by stratum size;
        task-clustered bootstrap with the cut points recomputed on every resample; per-stratum n / rho / cut points for
        the point estimate. strat20 (strat20_rho_M_Hm_F_20strata): supplementary check, not used for the decision
        (PROTOCOL v3; same rule as method_calibration.py strat20, checked in --selftest). strat5
        (stratified_rho_M_Hm_F_quintiles): labelled "known not conservative (D-082 add. 5), appendix only": in
        tools/exp003c/method_calibration.py it excluded 0 in up to 60% of pure-confound seeds.
    spline5 (D-082 add. 6; PRIMARY validity statistic since PROTOCOL v3 / D-158): ranks of M and H each
        regressed on a natural cubic spline of log F_peak, 5 df + intercept (R ns(df=5) convention: boundary knots =
        min / max, interior knots at the 0.2/0.4/0.6/0.8 quantiles, np.quantile linear; ESL truncated-power basis on log F
        scaled to [0, 1]), Pearson correlation of the residuals; knots and fit recomputed in every resample of the
        task-clustered bootstrap. Same implementation as method_calibration.py's spline5 (checked in --selftest).
  human robustness (D-082 add. 4 / 6, PROTOCOL v3; only if labels.jsonl exists, independent of the judges): on the H300
    analysis clips with H: PRIMARY spline5 rho(M, H | log F) (primary_spline5_rho_M_H_given_logF); supplementary raw
    rho(M, H), partial rho(M, H | F), their difference, strat20; appendix only strat5.
  EXP-003 rule 3, proxy version (report only), on the 788 analysis clips: judge "meets" = valid-judge q2 rule above
    (mean numeric q2 >= 4), measurer "meets" = pack `pass` (m0.1.4 scorer pass); agreement rate, Cohen kappa, 2x2 counts;
    clips where every valid judge gave q2 = NA are listed separately and excluded, unparsed clips likewise.
  human Krippendorff alpha (EXP-003 rule 5 / EXP-003b rule 3; only if labels.jsonl exists, independent of the judges):
    ordinal alpha for q1_plausibility and q2_spec (NA = missing value), nominal alpha for q3_consistent; on the H300
    analysis clips (primary) and on every labelled item; flags alpha < 0.4 for q1 (EXP-003 rule 5) and q2 (EXP-003b rule
    3). One row per (item_code, annotator_id); later duplicates are counted and ignored.
  rule 3 (only if labels.jsonl exists; H = mean q1 over annotators, assumed schema = the task A table columns:
    item_code, annotator_id, q1_plausibility (or q1), q2_spec, q3_consistent): on the H300 analysis clips (role
    "analysis"): rho(H_m, H), each judge's rho(q1_j, H), and rule 2(a)/(c) computed with H_m and with H on the same clips
    (spline5 primary; partial triple and strat20 supplementary; strat5 appendix only; see rule2a_side_by_side_primary).
  rule 4 (EXP-003b rules 1, 2 with the model proxy), the 298 in_annotation clips:
    meets = mean numeric q2 of the valid judges that parsed the clip, NA answers dropped, >= 4; all those judges NA ->
    meets = False (main) and flagged all_NA (D-082 add. 2); no valid judge parsed -> missing. Paired by task over the
    tasks where both arms have a non-missing value (per comparison; dropped tasks listed). Task bootstrap 10,000
    (A1.boot_idx(n), seed 0), 95% CI (A1.ci).
    - main: meets rate measure_seq - sim_only; also measure_seq - vlm_video, sim_only - vlm_video;
    - sensitivity: the same with the tasks removed where either of the two compared clips is all_NA;
    - H_m paired differences (same three);
    - per-arm over-pass rate = (scorer_pass and not meets) / scorer_pass (all clips of the arm with a value) and the
      measure_seq - sim_only difference on the paired tasks (ratio of sums per resample, A1-recovery style);
    - Cohen kappa scorer_pass vs meets per arm; by phenomenon: per-arm meets rate and the main paired difference;
    - q2 NA share per judge per arm (all judges with readouts), all_NA clip counts per arm;
    - per-judge appendix: main paired difference using one judge's q2 alone.
  rule 5: inter-judge on the 788 analysis clips (primary; Spearman rho of q1 with clustered CI) and, point estimates only,
    on the 40 QC clips, the 298 EXP-003b clips and all 1,126: q1 Spearman rho, q1 linear-weighted Cohen kappa (levels
    1-5), q1 exact agreement, q3 agreement rate; clips parsed by both judges.
usage: python3 tools/exp003c/summary.py [--dry_schema | --run | --selftest] [--calls ...] [--out exp/results/EXP-003c]
"""
import argparse
import collections
import functools
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
R = PV + "/exp/results"
sp = importlib.util.spec_from_file_location("a1", os.path.join(PV, "tools/exp002/sel/a1_pool_readout.py"))
A1 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(A1)

JUDGES = ("gpt-6.1-sol", "gemini-3.8-flash")
PROMPT_SHA = "72a8d076673c"
QC = ("qc_right", "qc_wrong")
N_QC, QC_MIN = 40, 30
ARMS = ("measure_seq", "sim_only", "vlm_video")
COMPS = (("measure_seq", "sim_only"), ("measure_seq", "vlm_video"), ("sim_only", "vlm_video"))
KEEP_DRY = ("item_code", "condition", "task_id", "phenomenon", "composite", "in_annotation", "arm", "role")
MD_BEGIN, MD_END = "<!-- model-proxy:begin (tools/exp003c/summary.py) -->", "<!-- model-proxy:end -->"


def rd(p, keep=None):
    out = []
    for l in open(p):
        if l.strip():
            r = json.loads(l)
            out.append({k: r[k] for k in keep if k in r} if keep else r)
    return out


def atomic_write(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if open(path).read() != text:
        raise OSError("read-back mismatch after write: " + path)


def r4(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)


# ---------------------------------------------------------------- statistics
def rankavg(x):
    _, inv, cnt = np.unique(np.asarray(x, float), return_inverse=True, return_counts=True)
    return ((np.cumsum(cnt) - cnt) + (cnt + 1) / 2.0)[inv]


def _pear(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / d if d > 0 else math.nan


def _partial(rxy, rxz, ryz):
    d = (1 - rxz * rxz) * (1 - ryz * ryz)
    return (rxy - rxz * ryz) / math.sqrt(d) if d > 0 else math.nan


def spearman(x, y):
    return _pear(rankavg(x), rankavg(y))


def st_triple(M, H, F):
    rM, rH, rF = rankavg(M), rankavg(H), rankavg(F)
    mh, mf, hf = _pear(rM, rH), _pear(rM, rF), _pear(rH, rF)
    p = _partial(mh, mf, hf)
    return {"rho_M_H": mh, "rho_M_F": mf, "rho_H_F": hf, "partial_M_H_given_F": p,
            "drop_rho_M_H_minus_partial": mh - p, "partial_H_F_given_M": _partial(hf, mh, mf)}


def f_strata(F, K=5):
    cuts = np.quantile(F, [k / K for k in range(1, K)])   # K=5: exactly [0.2, 0.4, 0.6, 0.8] (k/5 is correctly rounded)
    return np.searchsorted(cuts, F, side="left"), cuts   # F == cut -> lower stratum


def st_strat(M, H, F, detail=False, K=5):
    s, cuts = f_strata(F, K)
    num = den = 0.0
    per = []
    for k in range(K):
        m = s == k
        n = int(m.sum())
        r = spearman(M[m], H[m]) if n >= 3 else math.nan
        per.append((n, r))
        if not math.isnan(r):
            num += n * r
            den += n
    out = {"stratified_rho": num / den if den else math.nan}
    return (out, per, cuts) if detail else out


STRAT5_NOTE = "known not conservative (D-082 补记 5), appendix only"
STRAT20_NOTE = "supplementary check, not used for the decision (PROTOCOL v3 / D-158)"
PRIMARY = "spline5"   # primary validity statistic, PROTOCOL v3 / D-158


def ns_basis(u, kn):
    """ESL natural cubic spline basis on u (n,) with knots kn (K,) incl. boundary -> (n, K)."""
    K = len(kn)
    with np.errstate(invalid="ignore", divide="ignore"):
        def d(k):
            return (np.maximum(u - kn[k], 0) ** 3 - np.maximum(u - kn[K - 1], 0) ** 3) / (kn[K - 1] - kn[k])
        dl = d(K - 2)
        return np.stack([np.ones_like(u), u] + [d(k) - dl for k in range(K - 2)], 1)


def st_spline(M, H, F):
    if not (F > 0).all():
        return {"spline5_rho": math.nan}
    lx = np.log(F)
    kn = np.quantile(lx, [0, .2, .4, .6, .8, 1])
    span = kn[-1] - kn[0]
    if not span > 0:
        return {"spline5_rho": math.nan}
    X = ns_basis((lx - kn[0]) / span, (kn - kn[0]) / span)
    if not np.isfinite(X).all():
        return {"spline5_rho": math.nan}
    res = [y - X @ np.linalg.lstsq(X, y, rcond=None)[0] for y in (rankavg(M), rankavg(H))]
    return {"spline5_rho": _pear(res[0], res[1])}


def st_pair(X, Y):
    return {"rho": spearman(X, Y)}


def cluster_boot(tids, fn, *cols, min_clips=5, min_tasks=3):
    tids = list(tids)
    tasks = sorted(set(tids))
    n, T = len(tids), len(tasks)
    if n < min_clips or T < min_tasks:
        return {"skipped": "n_clips=%d n_tasks=%d below minimum (%d, %d)" % (n, T, min_clips, min_tasks),
                "n_clips": n, "n_tasks": T}
    pos = {t: i for i, t in enumerate(tasks)}
    ti = np.array([pos[t] for t in tids])
    cols = [np.asarray(c, float) for c in cols]
    point = fn(*cols)
    keys = list(point)
    idx = A1.boot_idx(T)
    B = np.full((len(idx), len(keys)), np.nan)
    ar = np.arange(n)
    for b in range(len(idx)):
        sel = np.repeat(ar, np.bincount(idx[b], minlength=T)[ti])
        r = fn(*(c[sel] for c in cols))
        B[b] = [r[k] for k in keys]
    out = {"n_clips": n, "n_tasks": T}
    for i, k in enumerate(keys):
        v = B[:, i][~np.isnan(B[:, i])]
        out[k] = {"point": r4(point[k]), "ci95": [r4(np.percentile(v, 2.5)), r4(np.percentile(v, 97.5))] if len(v) else None,
                  "n_nan_boot": int(len(B) - len(v))}
    return out


def kappa_linear(x, y, levels):
    pos = {v: i for i, v in enumerate(levels)}
    k = len(levels)
    if not len(x):
        return None
    O = np.zeros((k, k))
    for a, b in zip(x, y):
        O[pos[a], pos[b]] += 1
    O /= O.sum()
    E = np.outer(O.sum(1), O.sum(0))
    W = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
    de = float((W * E).sum())
    return r4(1 - float((W * O).sum()) / de) if de > 0 else None


def prefix_kind(task_id):
    c = task_id[:1]
    return "single" if c == "P" else "composite" if c == "C" else "other_" + c


def kripp_alpha(units, metric):
    """Krippendorff alpha; units = list of value lists (missing already removed); metric 'ordinal' or 'nominal'."""
    units = [u for u in units if len(u) >= 2]
    vals = sorted({v for u in units for v in u})
    if len(vals) < 2:
        return None
    pos = {v: i for i, v in enumerate(vals)}
    k = len(vals)
    o = np.zeros((k, k))
    for u in units:
        c = collections.Counter(u)
        for x in c:
            for y in c:
                o[pos[x], pos[y]] += c[x] * (c[y] - (x == y)) / (len(u) - 1)
    nc = o.sum(1)
    n = nc.sum()
    if metric == "nominal":
        d2 = 1.0 - np.eye(k)
    else:
        d2 = np.zeros((k, k))
        for i in range(k):
            for j in range(k):
                lo, hi = min(i, j), max(i, j)
                d2[i, j] = (nc[lo:hi + 1].sum() - (nc[i] + nc[j]) / 2.0) ** 2
    de = float((np.outer(nc, nc) * d2).sum())
    return 1.0 - (n - 1) * float((o * d2).sum()) / de if de > 0 else None


NA_STR = {"na", "n/a", "无法判断", "无法判定"}
YN = {"y": "Y", "yes": "Y", "是": "Y", "n": "N", "no": "N", "否": "N"}


def _int15(v):
    try:
        v = int(float(v))
    except (TypeError, ValueError):
        return None
    return v if 1 <= v <= 5 else None


def load_labels(path):
    """task A table rows -> dict(item_code, annotator_id, q1 (1-5|None), q2 (1-5|'NA'|None), q3 ('Y'|'N'|None))."""
    out = []
    for r in rd(path):
        q2 = r.get("q2_spec", r.get("q2"))
        out.append(dict(item_code=r["item_code"], annotator_id=r.get("annotator_id"), q1=_int15(r.get("q1_plausibility", r.get("q1"))),
                        q2="NA" if str(q2).strip().lower() in NA_STR else _int15(q2),
                        q3=YN.get(str(r.get("q3_consistent", r.get("q3"))).strip().lower())))
    return out


def kappa_bin(x, y):   # as tools/exp006c/summary.py
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not len(x):
        return None
    po = float(np.mean(x == y))
    pe = float(np.mean(x) * np.mean(y) + (1 - np.mean(x)) * (1 - np.mean(y)))
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def q2_rule(labs):
    """labs: labels dicts (None = unparsed) of the valid judges for one clip -> meets / all_na / q2_mean (D-082 add. 2)."""
    parsed = [l for l in labs if l is not None]
    if not parsed:
        return dict(meets=None, all_na=None, q2_mean=None)
    num = [l["q2"] for l in parsed if l["q2"] != "NA"]
    if not num:
        return dict(meets=False, all_na=True, q2_mean=None)
    m = float(np.mean(num))
    return dict(meets=bool(m >= 4), all_na=False, q2_mean=m)


def mean_or_none(v):
    return float(np.mean(v)) if len(v) else None


# ---------------------------------------------------------------- loading / structure
def load_calls(path, keep_values):
    out = dict(formal={}, kinds=collections.Counter(), shas=collections.Counter(), dups=0, errors=set())
    for r in rd(path):
        if not keep_values:
            r.pop("labels", None)
            r.pop("attempts", None)
        k = r.get("kind")
        out["kinds"]["%s|%s|%s" % (k, r.get("judge"), r.get("set"))] += 1
        if k == "error":
            out["errors"].add((r.get("set"), r.get("item_code"), r.get("judge")))
            continue
        if k != "formal":
            continue
        out["shas"]["%s|%s" % (r["judge"], r.get("prompt_sha"))] += 1
        key = (r["set"], r["item_code"], r["judge"])
        if key in out["formal"]:
            out["dups"] += 1
            continue
        out["formal"][key] = r
    out["errors"] = {e for e in out["errors"] if e not in out["formal"]}
    return out


def _phen_by_prefix(pack):
    d = collections.defaultdict(collections.Counter)
    for r in pack:
        if r["condition"] not in QC:
            d[r["task_id"].split("-")[0]][r["phenomenon"]] += 1
    return d


def structure(a):
    C = load_calls(a.calls, keep_values=False)
    pack, b3 = rd(a.pack, KEEP_DRY), rd(a.b, KEEP_DRY)
    n_f_nonpos = sum(not (json.loads(l).get("F_peak") or 0) > 0 for l in open(a.pack) if l.strip())   # count only
    h300 = rd(a.h300, KEEP_DRY)
    exp = {"pack": sorted(r["item_code"] for r in pack), "003b": sorted(r["item_code"] for r in b3 if r["in_annotation"])}
    present = sorted({j for (_, _, j) in C["formal"]})
    other = {"pack": set(exp["003b"]), "003b": set(exp["pack"])}
    cov, status = {}, {}
    for j in present:
        c = {}
        for s, codes in exp.items():
            have = {code for (ss, code, jj) in C["formal"] if ss == s and jj == j}
            c[s] = dict(expected=len(codes), present=len(have & set(codes)), missing=len(set(codes) - have),
                        not_in_clips=len(have - set(codes)), in_other_set=len(have & other[s]),
                        parse_failed=sum(bool(r.get("parse_failed")) for (ss, _, jj), r in C["formal"].items()
                                         if ss == s and jj == j))
        cov[j] = c
        status[j] = "complete" if all(c[s]["missing"] == 0 for s in exp) else "incomplete"
    pc = {r["item_code"]: r for r in pack}
    lab_info = None
    if os.path.exists(a.labels):
        L = rd(a.labels, ("item_code", "annotator_id"))
        hcodes = {r["item_code"] for r in h300}
        lab_info = dict(rows=len(L), items=len({r["item_code"] for r in L}),
                        items_not_in_h300=len({r["item_code"] for r in L} - hcodes),
                        annotators=len({r.get("annotator_id") for r in L}))
    checks = dict(
        kinds=dict(sorted(C["kinds"].items())), prompt_sha=dict(sorted(C["shas"].items())), prompt_sha_expected=PROMPT_SHA,
        prompt_sha_mismatch=sum(v for k, v in C["shas"].items() if not k.endswith("|" + PROMPT_SHA)),
        duplicate_formal_keys=C["dups"], unresolved_error_keys=sorted(map(list, C["errors"])),
        pack=dict(rows=len(pack), conditions=dict(collections.Counter(r["condition"] for r in pack)),
                  n_analysis=sum(r["condition"] not in QC for r in pack),
                  n_tasks_analysis=len({r["task_id"] for r in pack if r["condition"] not in QC}),
                  item_codes_unique=len(set(exp["pack"])) == len(pack)),
        exp003b=dict(rows=len(b3), in_annotation=len(exp["003b"]),
                     arms_in_annotation=dict(collections.Counter(r["arm"] for r in b3 if r["in_annotation"])),
                     n_tasks=len({r["task_id"] for r in b3})),
        pack_003b_item_overlap=len(set(exp["pack"]) & set(exp["003b"])), pack_F_peak_nonpositive_or_missing=n_f_nonpos,
        h300=dict(rows=len(h300), roles=dict(collections.Counter(r["role"] for r in h300)),
                  not_in_pack=sum(r["item_code"] not in pc for r in h300),
                  role_condition_mismatch=sum(r["item_code"] in pc and (r["role"] == "analysis") == (pc[r["item_code"]]["condition"] in QC)
                                              for r in h300)),
        task_prefix=dict(
            analysis_clips_per_prefix=dict(sorted(collections.Counter(r["task_id"].split("-")[0] for r in pack if r["condition"] not in QC).items())),
            analysis_clips_per_kind=dict(sorted(collections.Counter(prefix_kind(r["task_id"]) for r in pack if r["condition"] not in QC).items())),
            projectile_bounce_prefixes=dict(collections.Counter(r["task_id"].split("-")[0] for r in pack if r["phenomenon"] == "projectile_bounce")),
            phenomena_per_prefix={k: dict(v) for k, v in sorted(_phen_by_prefix(pack).items())},
            composite_field_vs_prefix_mismatch=sum(bool(r["composite"]) != (prefix_kind(r["task_id"]) == "composite")
                                                   for r in pack if r["condition"] not in QC),
            exp003b_clips_per_prefix=dict(sorted(collections.Counter(r["task_id"].split("-")[0] for r in b3 if r["in_annotation"]).items()))),
        labels=lab_info, judges_present=present, judges_absent=[j for j in JUDGES if j not in present],
        unknown_judges=[j for j in present if j not in JUDGES], judge_coverage=status, coverage=cov)
    return checks


# ---------------------------------------------------------------- readout
def triple_block(rows, hkey, mkey="M", fkey="F_peak"):
    rows = [r for r in rows if r.get(hkey) is not None and r.get(mkey) is not None and r.get(fkey) is not None]
    return cluster_boot([r["task_id"] for r in rows], st_triple, [r[mkey] for r in rows], [r[hkey] for r in rows],
                        [r[fkey] for r in rows])


def strat_block(rows, hkey, mkey="M", fkey="F_peak", K=5):
    rows = [r for r in rows if r.get(hkey) is not None and r.get(mkey) is not None and r.get(fkey) is not None]
    cols = [np.asarray([r[k] for r in rows], float) for k in (mkey, hkey, fkey)]
    b = cluster_boot([r["task_id"] for r in rows], st_strat if K == 5 else functools.partial(st_strat, K=K), *cols,
                     min_clips=15)
    if "skipped" not in b:
        _, per, cuts = st_strat(*cols, detail=True, K=K)
        b["per_stratum"] = [dict(stratum=k + 1, n=n, rho=r4(r)) for k, (n, r) in enumerate(per)]
        b["n_strata_undefined"] = sum(math.isnan(r) for _, r in per)
        b["cut_points_F"] = [r4(c) for c in cuts]
    b["note"] = STRAT5_NOTE if K == 5 else STRAT20_NOTE if K == 20 else "%d strata" % K
    if K != 5:
        b["n_strata"] = K
    return b


def spline_block(rows, hkey, mkey="M", fkey="F_peak"):
    rows = [r for r in rows if r.get(hkey) is not None and r.get(mkey) is not None and r.get(fkey) is not None]
    cols = [np.asarray([r[k] for r in rows], float) for k in (mkey, hkey, fkey)]
    b = cluster_boot([r["task_id"] for r in rows], st_spline, *cols, min_clips=15)
    b["method"] = "spline5: correlation of rank residuals after ns(log %s, df=5) + intercept (D-082 补记 6; primary " \
                  "validity statistic per PROTOCOL v3 / D-158)" % fkey
    return b


def primary_manifest(primary_key, supplementary, appendix_only=()):
    """marks which statistic is primary (PROTOCOL v3 / D-158); the values are keys of the enclosing dict."""
    return {"primary": PRIMARY, "primary_key": primary_key, "supplementary_not_for_decision": list(supplementary),
            "appendix_only": list(appendix_only), "protocol": "docs/PROTOCOL_v3.md (D-158)"}


def pair_block(rows, xkey, ykey):
    rows = [r for r in rows if r.get(xkey) is not None and r.get(ykey) is not None]
    return cluster_boot([r["task_id"] for r in rows], st_pair, [r[xkey] for r in rows], [r[ykey] for r in rows])


def rule2(ana, judges_ro):
    full = triple_block(ana, "H_m")
    b = pair_block(ana, "M", "F_peak")
    out = {"n_analysis_clips": len(ana), "n_with_H_m": sum(r["H_m"] is not None for r in ana),
           "missing_H_m_item_codes": sorted(r["item_code"] for r in ana if r["H_m"] is None), "full": full}
    if "skipped" not in full:
        out["a_partial_rho_M_Hm_given_F"] = full["partial_M_H_given_F"]
        out["c"] = {k: full[k] for k in ("rho_H_F", "rho_M_H", "drop_rho_M_H_minus_partial", "partial_H_F_given_M")}
    out["stratified_rho_M_Hm_F_quintiles"] = strat_block(ana, "H_m")
    out["spline5_rho_M_Hm_given_logF"] = spline_block(ana, "H_m")
    # PROTOCOL v3 (D-158): spline5 is the primary rule 2 (a) statistic; partial rho and strat20 supplementary
    if "skipped" not in out["spline5_rho_M_Hm_given_logF"]:
        out["a_spline5_rho_M_Hm_given_logF"] = out["spline5_rho_M_Hm_given_logF"]["spline5_rho"]
    out["strat20_rho_M_Hm_F_20strata"] = strat_block(ana, "H_m", K=20)
    out.update(primary_manifest("a_spline5_rho_M_Hm_given_logF",
                                ("a_partial_rho_M_Hm_given_F", "strat20_rho_M_Hm_F_20strata"),
                                ("stratified_rho_M_Hm_F_quintiles",)))
    out["b_abs_rho_M_F_all_788"] = {"abs_point": None if "skipped" in b else r4(abs(b["rho"]["point"])), "rho": b}
    dec = {}
    for name, key in (("phenomenon", lambda r: r["phenomenon"]), ("condition", lambda r: r["condition"]),
                      ("single_vs_composite", lambda r: prefix_kind(r["task_id"]))):
        g = collections.defaultdict(list)
        for r in ana:
            g[key(r)].append(r)
        dec[name] = {k: {"primary": PRIMARY, "spline5": spline_block(v, "H_m"), "triple": triple_block(v, "H_m"),
                         "rho_M_F_all_clips": pair_block(v, "M", "F_peak")} for k, v in sorted(g.items())}
    out["decomposition"] = dec
    out["control_scores"] = {"note": "M in these blocks = the control score (vlm / wmr), partial on F_peak as for M; "
                                     "<score>_spline5 = spline5 with the control score in place of M (primary, PROTOCOL "
                                     "v3 / D-158), <score> = the partial-rho triple (supplementary)",
                             "primary": PRIMARY,
                             "vlm_spline5": spline_block(ana, "H_m", mkey="vlm"), "wmr_spline5": spline_block(ana, "H_m", mkey="wmr"),
                             "vlm": triple_block(ana, "H_m", mkey="vlm"), "wmr": triple_block(ana, "H_m", mkey="wmr")}
    # D-158 add. 1: spline5 next to each sensitivity triple, swapping the same variable (F_mean -> log F_mean confounder)
    out["sensitivity"] = {"primary": PRIMARY,
                          "note": "<name>_spline5 = spline5 (primary, PROTOCOL v3 / D-158 补记 1), <name> = the partial-rho "
                                  "triple (supplementary); F_mean: confounder log F_mean / F_mean; M_capped, M_newgate: "
                                  "that M in place of M, confounder log F_peak / F_peak",
                          "F_mean_spline5": spline_block(ana, "H_m", fkey="F_mean"),
                          "M_capped_spline5": spline_block(ana, "H_m", mkey="M_capped"),
                          "M_newgate_spline5": spline_block(ana, "H_m", mkey="M_newgate"),
                          "F_mean": triple_block(ana, "H_m", fkey="F_mean"),
                          "M_capped": triple_block(ana, "H_m", mkey="M_capped"),
                          "M_newgate": triple_block(ana, "H_m", mkey="M_newgate")}
    out["per_judge_appendix"] = {j: dict(valid=v["valid"], primary=PRIMARY, spline5=spline_block(ana, "q1|" + j),
                                         triple=triple_block(ana, "q1|" + j)) for j, v in judges_ro.items()}
    return out


def rule5(clips_by_domain, lab, ja, jb, ana):
    out = {"judges": [ja, jb]}
    for dom, items in clips_by_domain.items():
        x1, x2, y1, y2 = [], [], [], []
        for (s, code) in items:
            la, lb = lab.get((s, code, ja)), lab.get((s, code, jb))
            if la is None or lb is None:
                continue
            x1.append(la["q1"])
            x2.append(lb["q1"])
            y1.append(la["q3"])
            y2.append(lb["q3"])
        out[dom] = dict(n_both_parsed=len(x1), q1_spearman=r4(spearman(x1, x2)) if len(x1) > 2 else None,
                        q1_kappa_linear=kappa_linear(x1, x2, [1, 2, 3, 4, 5]),
                        q1_exact_agreement=r4(np.mean(np.equal(x1, x2))) if x1 else None,
                        q3_agreement=r4(np.mean([u == v for u, v in zip(y1, y2)])) if y1 else None)
    out["analysis_788"]["q1_spearman_clustered_ci"] = pair_block(ana, "q1|" + ja, "q1|" + jb)
    return out


def rule4(b3, lab, valid, judges_ro):
    clips = [r for r in b3 if r["in_annotation"]]
    by = collections.defaultdict(dict)
    for r in clips:
        q = q2_rule([lab.get(("003b", r["item_code"], j)) for j in valid])
        hm = [lab[("003b", r["item_code"], j)]["q1"] for j in valid if lab.get(("003b", r["item_code"], j))]
        by[r["task_id"]][r["arm"]] = dict(q, H_m=mean_or_none(hm), scorer_pass=bool(r["scorer_pass"]),
                                          phenomenon=r["phenomenon"], item_code=r["item_code"])
    tasks = sorted(by)

    def paired(a, b, key, drop=(), ts=None):
        ts = tasks if ts is None else ts
        cand = [t for t in ts if t not in drop]
        use = [t for t in cand if a in by[t] and b in by[t] and by[t][a][key] is not None and by[t][b][key] is not None]
        d = np.array([float(by[t][a][key]) - float(by[t][b][key]) for t in use])
        res = dict(n_tasks=len(use), dropped_tasks_missing=sorted(set(cand) - set(use)), mean=None, ci95=None)
        if len(use):
            res.update(mean=r4(d.mean()), ci95=A1.ci(d, A1.boot_idx(len(use))))
        return res

    out = {"n_clips": len(clips), "valid_judges": list(valid),
           "excluded_not_in_annotation": sorted(r["item_code"] for r in b3 if not r["in_annotation"])}
    allna = {t for t in tasks for v in by[t].values() if v["all_na"]}
    out["main_meets_rate_paired"] = {"%s-%s" % c: paired(c[0], c[1], "meets") for c in COMPS}
    out["sensitivity_without_all_NA_tasks"] = {}
    for c in COMPS:
        drop = {t for t in tasks if any(by[t].get(arm, {}).get("all_na") for arm in c)}
        out["sensitivity_without_all_NA_tasks"]["%s-%s" % c] = dict(paired(c[0], c[1], "meets", drop=drop),
                                                                     n_tasks_removed_all_NA=len(drop))
    out["H_m_paired"] = {"%s-%s" % c: paired(c[0], c[1], "H_m") for c in COMPS}
    arms = {}
    for arm in ARMS:
        v = [by[t][arm] for t in tasks if arm in by[t] and by[t][arm]["meets"] is not None]
        n_pass = sum(x["scorer_pass"] for x in v)
        n_over = sum(x["scorer_pass"] and not x["meets"] for x in v)
        arms[arm] = dict(n_clips=sum(arm in by[t] for t in tasks), n_with_value=len(v),
                         meets_rate=r4(np.mean([x["meets"] for x in v])) if v else None,
                         n_all_NA=sum(bool(by[t][arm]["all_na"]) for t in tasks if arm in by[t]),
                         n_missing=sum(by[t][arm]["meets"] is None for t in tasks if arm in by[t]),
                         H_m_mean=r4(mean_or_none([x["H_m"] for x in v if x["H_m"] is not None])),
                         n_scorer_pass=n_pass, n_overpass=n_over, overpass_rate=r4(n_over / n_pass) if n_pass else None,
                         kappa_scorer_pass_vs_meets=kappa_bin([x["scorer_pass"] for x in v], [x["meets"] for x in v]),
                         agreement_scorer_pass_vs_meets=r4(np.mean([x["scorer_pass"] == x["meets"] for x in v])) if v else None)
    out["per_arm"] = arms
    # over-pass difference measure_seq - sim_only on the paired tasks, ratio of sums per resample
    use = [t for t in tasks if all(a in by[t] and by[t][a]["meets"] is not None for a in ("measure_seq", "sim_only"))]
    od = dict(n_tasks=len(use), point=None, ci95=None, n_nan_boot=None)
    if use:
        P = {a: np.array([by[t][a]["scorer_pass"] for t in use], float) for a in ("measure_seq", "sim_only")}
        O = {a: np.array([by[t][a]["scorer_pass"] and not by[t][a]["meets"] for t in use], float) for a in P}
        idx = A1.boot_idx(len(use))
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = {a: O[a][idx].sum(1) / P[a][idx].sum(1) for a in P}
            pt = {a: O[a].sum() / P[a].sum() if P[a].sum() else math.nan for a in P}
        d = rate["measure_seq"] - rate["sim_only"]
        v = d[~np.isnan(d)]
        od.update(point=r4(pt["measure_seq"] - pt["sim_only"]), n_nan_boot=int(len(d) - len(v)),
                  ci95=[r4(np.percentile(v, 2.5)), r4(np.percentile(v, 97.5))] if len(v) else None)
    out["overpass_diff_measure_seq_minus_sim_only"] = od
    ph = collections.defaultdict(list)
    for t in tasks:
        ph[next(iter(by[t].values()))["phenomenon"]].append(t)
    out["by_phenomenon"] = {}
    for p, ts in sorted(ph.items()):
        out["by_phenomenon"][p] = dict(
            n_tasks=len(ts), meets_rate={arm: r4(mean_or_none([by[t][arm]["meets"] for t in ts if arm in by[t] and by[t][arm]["meets"] is not None]))
                                         for arm in ARMS},
            measure_seq_minus_sim_only=paired("measure_seq", "sim_only", "meets", ts=ts))
    # NA share per judge per arm (every judge with a readout, valid or not)
    arm_of = {r["item_code"]: r["arm"] for r in clips}
    na = {}
    for j in judges_ro:
        cnt = {arm: collections.Counter() for arm in ARMS}
        for r in clips:
            l = lab.get(("003b", r["item_code"], j))
            c = cnt[arm_of[r["item_code"]]]
            c["clips"] += 1
            if l is None:
                c["unparsed"] += 1
            else:
                c["parsed"] += 1
                c["NA"] += l["q2"] == "NA"
        na[j] = {arm: dict(c, NA_share_of_parsed=r4(c["NA"] / c["parsed"]) if c["parsed"] else None) for arm, c in cnt.items()}
    out["q2_NA_share_per_judge_arm"] = na
    out["all_NA_clips"] = sorted([dict(task_id=t, arm=arm) for t in tasks for arm, v in by[t].items() if v["all_na"]],
                                 key=lambda d: (d["task_id"], d["arm"]))
    # per-judge appendix: one judge's q2 alone
    out["per_judge_appendix"] = {}
    for j, ro in judges_ro.items():
        by1 = collections.defaultdict(dict)
        for r in clips:
            by1[r["task_id"]][r["arm"]] = q2_rule([lab.get(("003b", r["item_code"], j))])
        use = [t for t in tasks if all(a in by1[t] and by1[t][a]["meets"] is not None for a in ("measure_seq", "sim_only"))]
        d = np.array([float(by1[t]["measure_seq"]["meets"]) - float(by1[t]["sim_only"]["meets"]) for t in use])
        out["per_judge_appendix"][j] = dict(valid=ro["valid"], n_tasks=len(use), mean=r4(d.mean()) if len(use) else None,
                                            ci95=A1.ci(d, A1.boot_idx(len(use))) if len(use) else None)
    return out, by


def exp003_rule3_proxy(ana, lab, valid):
    used, all_na, missing = [], [], []
    for r in ana:
        q = q2_rule([lab.get(("pack", r["item_code"], j)) for j in valid])
        if q["meets"] is None or r.get("pass") is None:
            missing.append(r["item_code"])
        elif q["all_na"]:
            all_na.append(r["item_code"])
        else:
            used.append((bool(r["pass"]), q["meets"]))
    x, y = [u[0] for u in used], [u[1] for u in used]
    tab = collections.Counter(("pass" if u else "fail") + "|" + ("meets" if v else "not_meets") for u, v in used)
    return dict(n_clips=len(ana), n_used=len(used), n_all_NA=len(all_na), all_NA_item_codes=sorted(all_na),
                n_missing=len(missing), missing_item_codes=sorted(missing), table_measurer_judge=dict(sorted(tab.items())),
                agreement=r4(np.mean(np.equal(x, y))) if used else None, kappa=kappa_bin(x, y))


def human_alpha(a, h300):
    if not os.path.exists(a.labels):
        return {"skipped": "labels.jsonl not present (%s)" % a.labels}
    by, dups = collections.defaultdict(dict), 0
    for r in load_labels(a.labels):
        if r["annotator_id"] in by[r["item_code"]]:
            dups += 1
            continue
        by[r["item_code"]][r["annotator_id"]] = r
    ana = {h["item_code"] for h in h300 if h["role"] == "analysis"}
    out = {"duplicate_item_annotator_rows": dups}
    for dom, items in (("h300_analysis", sorted(ana)), ("all_labelled", sorted(by))):
        d = {"n_items": len(items), "n_items_with_labels": sum(i in by for i in items)}
        for q, metric in (("q1", "ordinal"), ("q2", "ordinal"), ("q3", "nominal")):
            units = [[v[q] for v in by.get(i, {}).values() if v[q] is not None and v[q] != "NA"] for i in items]
            al = kripp_alpha(units, metric)
            d[q] = dict(metric=metric, alpha=r4(al), n_pairable_items=sum(len(u) >= 2 for u in units),
                        n_values=sum(len(u) for u in units),
                        n_NA=sum(v[q] == "NA" for i in items for v in by.get(i, {}).values()) if q == "q2" else None)
        d["q1_alpha_lt_0.4"] = None if d["q1"]["alpha"] is None else d["q1"]["alpha"] < 0.4
        d["q2_alpha_lt_0.4"] = None if d["q2"]["alpha"] is None else d["q2"]["alpha"] < 0.4
        out[dom] = d
    return out


def rule3(a, pack_by_code, h300, judges_ro):
    if not os.path.exists(a.labels):
        return {"skipped": "labels.jsonl not present (%s)" % a.labels}
    H = collections.defaultdict(list)
    bad = 0
    for r in load_labels(a.labels):
        if r["q1"] is None:
            bad += 1
        else:
            H[r["item_code"]].append(r["q1"])
    rows = []
    for h in h300:
        if h["role"] != "analysis":
            continue
        r = dict(pack_by_code[h["item_code"]])
        r["H"] = mean_or_none(H.get(h["item_code"], []))
        rows.append(r)
    common = [r for r in rows if r["H"] is not None and r["H_m"] is not None]
    return {"n_h300_analysis": len(rows), "n_with_H": sum(r["H"] is not None for r in rows), "n_with_H_and_H_m": len(common),
            "annotators_per_item": dict(collections.Counter(len(H.get(r["item_code"], [])) for r in rows)),
            "unusable_label_rows": bad,
            "rho_Hm_H": pair_block(common, "H_m", "H"),
            "rho_judge_H": {j: dict(valid=v["valid"], rho=pair_block(common, "q1|" + j, "H")) for j, v in judges_ro.items()},
            "rule2a_side_by_side_same_clips": {"with_H_m": triple_block(common, "H_m"), "with_H": triple_block(common, "H"),
                                               "stratified_with_H_m": strat_block(common, "H_m"),
                                               "stratified_with_H": strat_block(common, "H"),
                                               "spline5_with_H_m": spline_block(common, "H_m"),
                                               "spline5_with_H": spline_block(common, "H"),
                                               "strat20_with_H_m": strat_block(common, "H_m", K=20),
                                               "strat20_with_H": strat_block(common, "H", K=20)},
            "rule2a_side_by_side_primary": dict(primary_manifest("spline5_with_H", ("with_H", "strat20_with_H"),
                                                                 ("stratified_with_H",)),
                                                same_for_H_m=dict(primary_key="spline5_with_H_m",
                                                                  supplementary_not_for_decision=["with_H_m", "strat20_with_H_m"],
                                                                  appendix_only=["stratified_with_H_m"]),
                                                note="values are keys of rule2a_side_by_side_same_clips")}


def human_robustness(a, pack_by_code, h300):
    if not os.path.exists(a.labels):
        return {"skipped": "labels.jsonl not present (%s)" % a.labels}
    H = collections.defaultdict(list)
    for r in load_labels(a.labels):
        if r["q1"] is not None:
            H[r["item_code"]].append(r["q1"])
    rows = []
    for h in h300:
        if h["role"] == "analysis":
            r = dict(pack_by_code[h["item_code"]])
            r["H"] = mean_or_none(H.get(h["item_code"], []))
            rows.append(r)
    use = [r for r in rows if r["H"] is not None]
    out = {"n_h300_analysis": len(rows), "n_with_H": len(use), "triple_M_H_F": triple_block(use, "H"),
           "stratified_rho_M_H_F_quintiles": strat_block(use, "H"), "spline5_rho_M_H_given_logF": spline_block(use, "H"),
           "strat20_rho_M_H_F_20strata": strat_block(use, "H", K=20)}
    if "skipped" not in out["spline5_rho_M_H_given_logF"]:
        out["primary_spline5_rho_M_H_given_logF"] = out["spline5_rho_M_H_given_logF"]["spline5_rho"]
    out.update(primary_manifest("primary_spline5_rho_M_H_given_logF", ("triple_M_H_F", "strat20_rho_M_H_F_20strata"),
                                ("stratified_rho_M_H_F_quintiles",)))
    return out


def readout(a, checks):
    C = load_calls(a.calls, keep_values=True)
    lab = {k: r.get("labels") for k, r in C["formal"].items()}
    pack, b3, h300 = rd(a.pack), rd(a.b), rd(a.h300)
    judges, judges_ro, qc_out = {}, {}, {}
    qcrows = [r for r in pack if r["condition"] in QC]
    for j in checks["judges_present"]:
        st = checks["judge_coverage"][j]
        if st == "incomplete" and not a.allow_incomplete:
            judges[j] = dict(status="incomplete", coverage=checks["coverage"][j], readout=None)
            continue
        per = {}
        for r in qcrows:
            l = lab.get(("pack", r["item_code"], j))
            ok = l is not None and (l["q1"] >= 4 if r["condition"] == "qc_right" else l["q3"] == "N")
            per[r["item_code"]] = dict(condition=r["condition"], correct=bool(ok), parsed=l is not None)
        n_ok = sum(v["correct"] for v in per.values())
        valid = n_ok >= QC_MIN
        judges[j] = dict(status=("valid" if valid else "invalid") + ("" if st == "complete" else "_on_incomplete_data"),
                         valid=valid, appendix_only=not valid, coverage=checks["coverage"][j],
                         qc=dict(n_correct=n_ok, n_clips=len(qcrows), threshold=QC_MIN,
                                 by_condition={c: sum(v["correct"] for v in per.values() if v["condition"] == c) for c in QC}))
        judges_ro[j] = judges[j]
        qc_out[j] = dict(n_correct=n_ok, valid=valid, clips=per)
    valid = [j for j in JUDGES if j in judges_ro and judges_ro[j]["valid"]]
    # per-clip H_m (valid judges) and each judge's q1
    for r in pack:
        ls = [lab.get(("pack", r["item_code"], j)) for j in valid]
        r["H_m"] = mean_or_none([l["q1"] for l in ls if l is not None])
        for j in judges_ro:
            l = lab.get(("pack", r["item_code"], j))
            r["q1|" + j] = None if l is None else l["q1"]
    ana = [r for r in pack if r["condition"] not in QC]
    res = dict(spec="exp/queue/EXP-003c.md (part B, model proxy)",
               inputs=dict(calls=a.calls, pack=a.pack, exp003b=a.b, h300=a.h300, labels=a.labels),
               checks=checks, absent_judges=checks["judges_absent"], judges=judges, valid_judges=valid)
    res["rule2"] = rule2(ana, judges_ro) if valid else {"skipped": "no valid judge"}
    if not valid:   # per-judge appendix still useful when every judge failed QC
        res["rule2"]["per_judge_appendix"] = {j: dict(valid=False, primary=PRIMARY, spline5=spline_block(ana, "q1|" + j),
                                                      triple=triple_block(ana, "q1|" + j)) for j in judges_ro}
    have = [j for j in JUDGES if j in judges_ro]
    if len(have) == 2:
        dom = {"analysis_788": [("pack", r["item_code"]) for r in ana],
               "qc_40": [("pack", r["item_code"]) for r in qcrows],
               "exp003b_298": [("003b", r["item_code"]) for r in b3 if r["in_annotation"]]}
        dom["all"] = dom["analysis_788"] + dom["qc_40"] + dom["exp003b_298"]
        res["rule5_interjudge"] = rule5(dom, lab, have[0], have[1], ana)
        res["rule5_interjudge"]["valid"] = {j: judges_ro[j]["valid"] for j in have}
    else:
        res["rule5_interjudge"] = {"skipped": "needs 2 judges with readouts; have %s" % have}
    if valid:
        res["rule4_exp003b_proxy"], by = rule4(b3, lab, valid, judges_ro)
    else:
        res["rule4_exp003b_proxy"], by = {"skipped": "no valid judge"}, {}
    res["exp003_rule3_proxy_measurer_vs_judge"] = exp003_rule3_proxy(ana, lab, valid) if valid else {"skipped": "no valid judge"}
    res["human_krippendorff_alpha"] = human_alpha(a, h300)
    res["human_robustness_M_H"] = human_robustness(a, {r["item_code"]: r for r in pack}, h300)
    res["rule3_calibration"] = rule3(a, {r["item_code"]: r for r in pack}, h300, judges_ro) if valid else \
        {"skipped": "no valid judge"}
    internals = dict(pack={r["item_code"]: r for r in pack}, by003b=by)
    return res, qc_out, internals


def fmt_ci(d):
    return "-" if not d or "point" not in d else "%s %s" % (d["point"], d["ci95"])


def write_md_section(res):
    L = [MD_BEGIN, "## B 部分：模型代理（探索性，只报告；不是人工，D-081）", "",
         "Generated by tools/exp003c/summary.py; full numbers in summary_model.json, QC in model_qc.json. Absent judges: %s." % (
             ", ".join(res["absent_judges"]) or "none"), "", "| judge | status | QC correct / 40 |", "|---|---|---|"]
    for j, v in res["judges"].items():
        L.append("| %s | %s | %s |" % (j, v["status"], v.get("qc", {}).get("n_correct", "-")))
    r2 = res["rule2"]
    if "a_partial_rho_M_Hm_given_F" in r2:
        L += ["", "Rule 2 (788 analysis clips, n with H_m = %d; primary statistic spline5, PROTOCOL v3 / D-158):" % r2["n_with_H_m"],
              "- (a) PRIMARY spline5 rho(M, H_m | ns(log F, 5 df)): %s" % fmt_ci(r2.get("a_spline5_rho_M_Hm_given_logF")),
              "- (a) supplementary, not for the decision: partial rho(M, H_m | F) %s; strat20 %s" % (
                  fmt_ci(r2["a_partial_rho_M_Hm_given_F"]), fmt_ci(r2["strat20_rho_M_Hm_F_20strata"].get("stratified_rho"))),
              "- (b) |rho(M, F)|: %s" % r2["b_abs_rho_M_F_all_788"]["abs_point"],
              "- (c) rho(H_m, F): %s; rho(M, H_m): %s; raw - partial: %s; partial rho(H_m, F | M): %s" % tuple(
                  fmt_ci(r2["c"][k]) for k in ("rho_H_F", "rho_M_H", "drop_rho_M_H_minus_partial", "partial_H_F_given_M"))]
    if "control_scores" in r2:
        cs = r2["control_scores"]
        L += ["- control scores (report only), spline5 first, partial rho(score, H_m | F) alongside: vlm %s / %s; wmr %s / %s" % (
            fmt_ci(cs["vlm_spline5"].get("spline5_rho")), fmt_ci(cs["vlm"].get("partial_M_H_given_F")),
            fmt_ci(cs["wmr_spline5"].get("spline5_rho")), fmt_ci(cs["wmr"].get("partial_M_H_given_F")))]
    if "sensitivity" in r2:
        se = r2["sensitivity"]
        L += ["- sensitivity, spline5 first, partial rho alongside: " + "; ".join(
            "%s %s / %s" % (k, fmt_ci(se[k + "_spline5"].get("spline5_rho")), fmt_ci(se[k].get("partial_M_H_given_F")))
            for k in ("F_mean", "M_capped", "M_newgate"))]
    hr = res["human_robustness_M_H"]
    if "triple_M_H_F" in hr:
        L += ["- human (H300, n=%d): PRIMARY spline5 %s; supplementary: partial | F %s, strat20 %s; rho(M, H) %s" % (
            hr["n_with_H"], fmt_ci(hr["spline5_rho_M_H_given_logF"].get("spline5_rho")),
            fmt_ci(hr["triple_M_H_F"].get("partial_M_H_given_F")),
            fmt_ci(hr["strat20_rho_M_H_F_20strata"].get("stratified_rho")), fmt_ci(hr["triple_M_H_F"].get("rho_M_H")))]
    r4_ = res["rule4_exp003b_proxy"]
    if "main_meets_rate_paired" in r4_:
        m, s = r4_["main_meets_rate_paired"]["measure_seq-sim_only"], r4_["sensitivity_without_all_NA_tasks"]["measure_seq-sim_only"]
        L += ["", "Rule 4 (EXP-003b proxy): meets rate measure_seq - sim_only %s %s (n=%d); without all-NA tasks %s %s (n=%d)" % (
            m["mean"], m["ci95"], m["n_tasks"], s["mean"], s["ci95"], s["n_tasks"])]
    r5 = res["rule5_interjudge"]
    if "analysis_788" in r5:
        x = r5["analysis_788"]
        L += ["", "Rule 5 (788): q1 Spearman %s, linear kappa %s, q3 agreement %s (n=%d)" % (
            x["q1_spearman"], x["q1_kappa_linear"], x["q3_agreement"], x["n_both_parsed"])]
    if "stratified_rho_M_Hm_F_quintiles" in r2:
        L += ["", "Appendix: strat5 = stratified Spearman rho(M, H_m) within F quintiles (size-weighted; %s): %s" % (
            STRAT5_NOTE, fmt_ci(r2["stratified_rho_M_Hm_F_quintiles"].get("stratified_rho")))]
    if "triple_M_H_F" in hr:
        L += ["Appendix: human strat5 (%s): %s" % (STRAT5_NOTE, fmt_ci(hr["stratified_rho_M_H_F_quintiles"].get("stratified_rho")))]
    p3 = res["exp003_rule3_proxy_measurer_vs_judge"]
    if "agreement" in p3:
        L += ["", "EXP-003 rule 3 proxy (m0.1.4 pass vs valid-judge q2 >= 4): agreement %s, kappa %s (n=%d; all-NA excluded %d)" % (
            p3["agreement"], p3["kappa"], p3["n_used"], p3["n_all_NA"])]
    ha = res["human_krippendorff_alpha"]
    L += ["", "Human Krippendorff alpha (H300 analysis): " + (ha.get("skipped") or "q1 %s, q2 %s, q3 %s" % (
        ha["h300_analysis"]["q1"]["alpha"], ha["h300_analysis"]["q2"]["alpha"], ha["h300_analysis"]["q3"]["alpha"]))]
    r3 = res["rule3_calibration"]
    L += ["", "Rule 3: " + (r3.get("skipped") or "rho(H_m, H) %s (n=%d)" % (fmt_ci(r3["rho_Hm_H"].get("rho")), r3["n_with_H_and_H_m"])),
          "", MD_END]
    return "\n".join(L)


def merge_md(path, section):
    old = open(path).read() if os.path.exists(path) else ""
    if MD_BEGIN in old and MD_END in old:
        new = old[:old.index(MD_BEGIN)] + section + old[old.index(MD_END) + len(MD_END):]
    else:
        new = old + ("\n\n" if old and not old.endswith("\n") else "\n" if old else "") + section + "\n"
    atomic_write(path, new)


def run(a, write=True):
    checks = structure(a)
    print(json.dumps(dict(mode="run", **{k: checks[k] for k in ("kinds", "prompt_sha_mismatch", "duplicate_formal_keys",
                                                                 "judges_present", "judges_absent", "judge_coverage")}),
                     ensure_ascii=False))
    res, qc_out, internals = readout(a, checks)
    if write:
        os.makedirs(a.out, exist_ok=True)
        atomic_write(os.path.join(a.out, "summary_model.json"), json.dumps(res, indent=1, ensure_ascii=False))
        atomic_write(os.path.join(a.out, "model_qc.json"), json.dumps(qc_out, indent=1, ensure_ascii=False))
        merge_md(os.path.join(a.out, "summary.md"), write_md_section(res))
        print(json.dumps(dict(written=[os.path.join(a.out, n) for n in ("summary_model.json", "model_qc.json", "summary.md")])))
    return res, qc_out, internals


# ---------------------------------------------------------------- selftest (synthetic data only)
# spline5 rule 2 (a) of scenario SA (seed 21) computed by the pre-v3 summary.py (HEAD, 2026-10-17): the v3 primary
# field must reproduce it exactly (PROTOCOL v3 changes which statistic is primary, not the statistic)
SA_SPLINE5_PRE_V3 = (0.6614, [0.6194, 0.7012])
PH = ("bounce", "collision", "freefall", "pendulum", "pendulum_collision", "projectile")


def _fake(tmp, seed, judges, qc_bad, mode="M_effect", labels=True, drop_ana=(), drop_judge=None):
    """synthetic pack (828) / EXP-003b (300) / H300 / calls / labels in the real schemas. qc_bad[j] = number of QC clips the
    judge gets wrong. mode M_effect: H depends on a latent that M tracks, F independent; F_only: H and M both depend on F."""
    rng = np.random.default_rng(seed)
    os.makedirs(tmp, exist_ok=True)
    ph_i = [("projectile_bounce" if i % 25 == 3 else PH[i % 6]) for i in range(100)]
    pre = {"pendulum_collision": "C2", "projectile_bounce": "C1"}
    tasks = ["%s-sel-%04d" % (pre.get(p, "P%d" % (1 + i % 5)), i) for i, p in enumerate(ph_i)]
    phen = dict(zip(tasks, ph_i))   # composite field below mimics the pack (projectile_bounce -> False)
    codes = iter("X%05x" % v for v in rng.permutation(1 << 20)[:2000])
    pack, true = [], {}
    for cond, n in (("t2v", 267), ("ctl", 267), ("picked", 254)):
        for i in range(n):
            t = tasks[i % 100]
            F = float(np.exp(rng.normal(1.0, 0.5)))
            zf = (math.log(F) - 1.0) / 0.5
            if mode == "M_effect":
                Q = rng.normal(0, 1)
                M = -float(np.exp(-0.8 * Q + rng.normal(0, 0.5)))
            else:
                Q = zf + rng.normal(0, 0.3)
                M = -float(np.exp(-0.8 * zf + rng.normal(0, 0.5)))
            if rng.random() < 0.15:
                M = -1.0
            c = next(codes)
            true[c] = Q
            pack.append(dict(video_id="v" + c, condition=cond, task_id=t, phenomenon=phen[t], composite=phen[t] == "pendulum_collision",
                             M=M, M_capped=max(M, -1.0), M_newgate=M, F_peak=F, F_mean=F * 0.4, item_code=c,
                             vlm=int(np.clip(np.round(5.5 + 2 * Q + rng.normal(0, 1)), 1, 10)), wmr=float(rng.normal()),
                             **{"pass": bool(Q + rng.normal(0, 0.7) > 0.3)}))
    for cond in QC:
        for i in range(20):
            c = next(codes)
            pack.append(dict(video_id="v" + c, condition=cond, task_id=tasks[i], phenomenon=phen[tasks[i]], composite=None,
                             M=None, M_capped=None, F_peak=1.0, F_mean=0.4, item_code=c))
    b3 = []
    off = {"measure_seq": 0.9, "sim_only": 0.0, "vlm_video": 0.0}
    for t in tasks:
        for arm in ARMS:
            c = next(codes)
            Q = rng.normal(off[arm], 1)
            true[c] = Q
            b3.append(dict(item_code=c, in_annotation=not ((arm == "vlm_video" and t == tasks[7]) or (arm == "measure_seq" and t == tasks[13])),
                           task_id=t, arm=arm, phenomenon=phen[t], scorer_pass=bool(rng.random() < (0.85 if arm == "measure_seq" else 0.6)),
                           M=-0.1))
    ana = [r for r in pack if r["condition"] not in QC]
    pick = sorted(rng.choice(len(ana), 280, replace=False))
    h300 = [dict(item_code=ana[i]["item_code"], task_id=ana[i]["task_id"], condition=ana[i]["condition"], role="analysis") for i in pick]
    for cond in QC:
        h300 += [dict(item_code=r["item_code"], task_id=r["task_id"], condition=cond, role=cond)
                 for r in [x for x in pack if x["condition"] == cond][:10]]
    rows = []
    for j in judges:   # trial rows (other schema, codes not in clips; formal-looking labels as a trap)
        rows.append(dict(kind="trial", prompt_version="v1", item_code="Ta%04d" % 1, judge=j, labels=dict(q1=1, q2=1, q3="N"),
                         parsed=dict(q1=1, q2=1, q3="N"), ref=dict(q1=5, q2="4", q3="Y")))
    # QC trap: a trial row for a real QC item with a wrong answer (must not count)
    rows.append(dict(kind="trial", item_code=[r for r in pack if r["condition"] == "qc_right"][0]["item_code"], judge=judges[0],
                     labels=dict(q1=1, q2=1, q3="N"), parsed=dict(q1=1, q2=1, q3="N")))
    plan = {}
    for jn, j in enumerate(judges):
        qcs = [r for r in pack if r["condition"] in QC]
        bad = set(r["item_code"] for r in qcs[::2][:qc_bad[j]])
        for s, R_ in (("pack", pack), ("003b", [r for r in b3 if r["in_annotation"]])):
            for r in R_:
                c = r["item_code"]
                if s == "pack" and r["condition"] in QC:
                    good = c not in bad
                    q1 = (5 if good else 3) if r["condition"] == "qc_right" else 2
                    q3 = ("N" if good else "Y") if r["condition"] == "qc_wrong" else "Y"
                    lab = dict(q1=q1, q2=3, q3=q3)
                else:
                    Q = true[c]
                    q1 = int(np.clip(np.round(3 + Q + rng.normal(0, 0.6)), 1, 5))
                    q2 = "NA" if rng.random() < (0.08 if jn == 0 else 0.2) else int(np.clip(np.round(3.3 + Q + rng.normal(0, 0.7)), 1, 5))
                    lab = dict(q1=q1, q2=q2, q3="Y" if rng.random() < 0.95 else "N")
                plan[(s, c, j)] = dict(kind="formal", set=s, item_code=c, judge=j, effort=None, commit="fake",
                                       prompt_sha=PROMPT_SHA, attempts=[], labels=lab, parse_failed=False)
    # planted q2 cases on EXP-003b clips (only meaningful when both judges are present)
    bc = [r["item_code"] for r in b3 if r["in_annotation"] and r["arm"] == "sim_only"]
    planted = {}
    if len(judges) == 2:
        j0, j1 = judges
        cases = [("NA", 5, dict(meets=True, all_na=False)), ("NA", 3, dict(meets=False, all_na=False)),
                 ("NA", "NA", dict(meets=False, all_na=True)), ("NA", "NA", dict(meets=False, all_na=True)),
                 (None, "NA", dict(meets=False, all_na=True)), (4, 5, dict(meets=True, all_na=False))]
        for c, (u, v, want) in zip(bc, cases):
            for jj, q in ((j0, u), (j1, v)):
                if q is None:
                    plan[("003b", c, jj)].update(labels=None, parse_failed=True)
                else:
                    plan[("003b", c, jj)]["labels"]["q2"] = q
            planted[c] = want
    # a parse failure on an analysis clip and on one QC clip (QC: counts as incorrect) for judge 0
    plan[("pack", ana[5]["item_code"], judges[0])].update(labels=None, parse_failed=True)
    for k in (20, 21):   # every judge q2 = NA on two analysis clips (EXP-003 rule 3 proxy: listed separately)
        for j in judges:
            plan[("pack", ana[k]["item_code"], j)]["labels"]["q2"] = "NA"
    qc0 = [r for r in pack if r["condition"] == "qc_wrong"][1]["item_code"]
    plan[("pack", qc0, judges[0])].update(labels=None, parse_failed=True)
    rows.append(dict(kind="error", set="pack", item_code=ana[6]["item_code"], judge=judges[0], err="HTTP 500"))
    drop = [("pack", ana[k]["item_code"], drop_judge) for k in drop_ana]
    for k in sorted(plan):
        if k not in drop:
            rows.append(plan[k])
    rows.append(dict(plan[("pack", ana[7]["item_code"], judges[0])], labels=dict(q1=1, q2=1, q3="N")))  # duplicate key
    for k in drop:
        rows.append(dict(kind="error", set=k[0], item_code=k[1], judge=k[2], err="timeout"))

    def wr(name, rr):
        with open(os.path.join(tmp, name), "w") as f:
            for r in rr:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    wr("model_calls.jsonl", rows)
    wr("pack_clips.jsonl", pack)
    wr("b_clips.jsonl", b3)
    wr("h300_list.jsonl", h300)
    if labels:
        L = []
        for h in h300:
            Q = true.get(h["item_code"], 0.0)
            for an in ("ann1", "ann2", "ann3"):
                L.append(dict(item_code=h["item_code"], annotator_id=an, q1_plausibility=int(np.clip(np.round(3 + Q + rng.normal(0, 0.7)), 1, 5)),
                              q2_spec="NA" if rng.random() < 0.15 else int(np.clip(np.round(3.3 + Q + rng.normal(0, 0.7)), 1, 5)),
                              q3_consistent="是" if rng.random() < 0.9 else "否"))
        wr("labels.jsonl", L)
    a = argparse.Namespace(calls=os.path.join(tmp, "model_calls.jsonl"), pack=os.path.join(tmp, "pack_clips.jsonl"),
                           b=os.path.join(tmp, "b_clips.jsonl"), h300=os.path.join(tmp, "h300_list.jsonl"),
                           labels=os.path.join(tmp, "labels.jsonl"), out=os.path.join(tmp, "out"), allow_incomplete=False)
    return a, plan, planted, ana, qc0


def selftest():
    G, J6 = "gemini-3.8-flash", "gpt-6.1-sol"
    # unit tests
    x = np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5.0])
    brute = np.array([np.sum(x < v) + (np.sum(x == v) + 1) / 2 for v in x])
    assert np.allclose(rankavg(x), brute)
    rng = np.random.default_rng(1)
    X, Z = rng.normal(size=400), rng.normal(size=400)
    Y = X + Z + rng.normal(size=400)
    t = st_triple(X, Y, Z)
    rx, ry, rz = rankavg(X), rankavg(Y), rankavg(Z)
    res = lambda u: u - np.polyval(np.polyfit(rz, u, 1), rz)  # noqa: E731
    assert abs(t["partial_M_H_given_F"] - np.corrcoef(res(rx), res(ry))[0, 1]) < 1e-9
    res2 = lambda u: u - np.polyval(np.polyfit(rx, u, 1), rx)  # noqa: E731
    assert abs(t["partial_H_F_given_M"] - np.corrcoef(res2(ry), res2(rz))[0, 1]) < 1e-9
    assert kappa_linear([0, 1, 2], [0, 2, 2], [0, 1, 2]) == 0.6667 and kappa_bin([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert q2_rule([dict(q2="NA"), dict(q2=5)]) == dict(meets=True, all_na=False, q2_mean=5.0)
    assert q2_rule([dict(q2="NA"), dict(q2="NA")])["all_na"] and q2_rule([None, None])["meets"] is None
    assert q2_rule([None, dict(q2="NA")]) == dict(meets=False, all_na=True, q2_mean=None)
    assert q2_rule([dict(q2=4), dict(q2=3)])["meets"] is False and q2_rule([dict(q2=4), dict(q2=4)])["meets"] is True
    # Krippendorff (2011) "Computing Krippendorff's alpha-reliability", 4 coders x 12 units with missing values:
    # nominal 0.743, ordinal 0.815 (unit 12 has one value and is not pairable)
    kd = [[1, 1, 1], [2, 2, 3, 2], [3, 3, 3, 3], [3, 3, 3, 3], [2, 2, 2, 2], [1, 2, 3, 4], [4, 4, 4, 4], [1, 1, 2, 1],
          [2, 2, 2, 2], [5, 5, 5], [1, 1], [3]]
    assert round(kripp_alpha(kd, "nominal"), 3) == 0.743 and round(kripp_alpha(kd, "ordinal"), 3) == 0.815
    assert kripp_alpha([[1, 1, 1], [3, 3], [5, 5, 5]], "ordinal") == 1.0 and kripp_alpha([[2, 2], [2, 2]], "ordinal") is None
    assert prefix_kind("P3-test-0001") == "single" and prefix_kind("C1-sel-0003") == "composite"
    # stratified Spearman vs a manual computation; F equal to a cut point -> lower stratum; equal F share a stratum
    rng = np.random.default_rng(3)
    M_, F_ = rng.normal(size=50), rng.normal(size=50)
    H_ = M_ + rng.normal(size=50)
    o, per, cuts = st_strat(M_, H_, F_, detail=True)
    sk = np.searchsorted(cuts, F_, side="left")
    assert abs(o["stratified_rho"] - sum((sk == k).sum() * spearman(M_[sk == k], H_[sk == k]) for k in range(5)) / 50) < 1e-12
    assert [n for n, _ in per] == [10] * 5
    assert np.array_equal(cuts, np.quantile(F_, [0.2, 0.4, 0.6, 0.8])) and [k / 5 for k in range(1, 5)] == [0.2, 0.4, 0.6, 0.8]
    M2, F2 = rng.normal(size=400), np.exp(rng.normal(size=400))   # strat20 (PROTOCOL v3 supplementary) vs manual
    H2 = M2 + rng.normal(size=400)
    o20, per20, cuts20 = st_strat(M2, H2, F2, detail=True, K=20)
    assert np.array_equal(cuts20, np.quantile(F2, [k / 20 for k in range(1, 20)])) and len(per20) == 20
    sk = np.searchsorted(cuts20, F2, side="left")
    assert abs(o20["stratified_rho"] - sum((sk == k).sum() * spearman(M2[sk == k], H2[sk == k]) for k in range(20)) / 400) < 1e-12
    o20b, per20b, _ = st_strat(M2[:45], H2[:45], F2[:45], detail=True, K=20)   # strata with < 3 clips left out
    good = [(n, r) for n, r in per20b if not math.isnan(r)]
    assert any(math.isnan(r) for _, r in per20b) and all(n >= 3 for n, _ in good)
    assert abs(o20b["stratified_rho"] - sum(n * r for n, r in good) / sum(n for n, _ in good)) < 1e-12
    sk, cuts = f_strata(np.arange(10.0))
    assert sk.tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    Ft = np.array([1.0] * 4 + [2.0] * 3 + [3.0] * 3)
    sk, cuts = f_strata(Ft)
    assert all(len(set(sk[Ft == v])) == 1 for v in set(Ft)) and sk[0] == 0
    # spline5 here == spline5 of tools/exp003c/method_calibration.py (vectorised) on one synthetic dataset, real 788
    # cluster structure (task ids / conditions only), full 10,000-resample bootstrap
    MC = importlib.util.module_from_spec(importlib.util.spec_from_file_location("mc", os.path.join(PV, "tools/exp003c/method_calibration.py")))
    MC.__spec__.loader.exec_module(MC)
    ti_, T_ = MC.task_structure()
    Mx, Hx, Fx = MC.generate("monotone", 0.3, np.random.default_rng([4, 2, 6]), ti_, T_)
    mca = MC.analyse(Mx, Hx, Fx, ti_, T_, methods=("spline5", "strat20"))
    mc = mca["spline5"]
    sb = cluster_boot(["T%03d" % t for t in ti_], st_spline, Mx, Hx, Fx, min_clips=15)["spline5_rho"]
    assert abs(sb["point"] - mc["point"]) <= 5e-5 and abs(sb["ci95"][0] - mc["lo"]) <= 5e-5 and abs(sb["ci95"][1] - mc["hi"]) <= 5e-5, (sb, mc)
    # strat20 here (strat_block's bootstrap function) == method_calibration.py strat20, same data, full bootstrap
    mc20 = mca["strat20"]
    s20 = cluster_boot(["T%03d" % t for t in ti_], functools.partial(st_strat, K=20), Mx, Hx, Fx, min_clips=15)["stratified_rho"]
    assert abs(s20["point"] - mc20["point"]) <= 5e-5 and abs(s20["ci95"][0] - mc20["lo"]) <= 5e-5 \
        and abs(s20["ci95"][1] - mc20["hi"]) <= 5e-5 and s20["n_nan_boot"] == mc20["n_nan"], (s20, mc20)
    assert math.isnan(st_spline(Mx[:50], Hx[:50], np.r_[0.0, Fx[1:50]])["spline5_rho"])   # log F undefined -> nan
    root = tempfile.mkdtemp(prefix="st003c_")
    try:
        md = os.path.join(root, "x.md")
        open(md, "w").write("# EXP-003c\n\n## A 部分\nhuman text\n")
        merge_md(md, MD_BEGIN + "\nv1\n" + MD_END)
        merge_md(md, MD_BEGIN + "\nv2\n" + MD_END)
        txt = open(md).read()
        assert "human text" in txt and "v2" in txt and "v1" not in txt and txt.count(MD_BEGIN) == 1
        # SA: both judges valid, planted M effect, labels present
        a, plan, planted, ana, qc0 = _fake(os.path.join(root, "sa"), 21, [G, J6], qc_bad={G: 3, J6: 2})
        s, q, I = run(a)
        assert s["judges"][G]["status"] == "valid" and s["judges"][G]["qc"]["n_correct"] == 40 - 3 - 1, s["judges"][G]["qc"]
        assert q[G]["clips"][qc0]["correct"] is False and s["judges"][J6]["qc"]["n_correct"] == 38
        assert s["valid_judges"] == [J6, G]
        c = ana[0]["item_code"]
        assert abs(I["pack"][c]["H_m"] - np.mean([plan[("pack", c, j)]["labels"]["q1"] for j in (G, J6)])) < 1e-12
        c5 = ana[5]["item_code"]   # judge-0 parse failure -> H_m = the other judge's q1
        assert I["pack"][c5]["H_m"] == plan[("pack", c5, J6)]["labels"]["q1"]
        c7 = ana[7]["item_code"]   # duplicate formal key: first row wins
        assert abs(I["pack"][c7]["H_m"] - np.mean([plan[("pack", c7, j)]["labels"]["q1"] for j in (G, J6)])) < 1e-12
        r2 = s["rule2"]
        assert r2["n_with_H_m"] == 788 and r2["a_partial_rho_M_Hm_given_F"]["ci95"][0] > 0, r2["a_partial_rho_M_Hm_given_F"]
        assert r2["full"]["n_tasks"] == 100 and r2["b_abs_rho_M_F_all_788"]["abs_point"] < 0.2
        assert set(r2["decomposition"]["condition"]) == {"t2v", "ctl", "picked"}
        assert set(r2["decomposition"]["single_vs_composite"]) == {"single", "composite"}
        pk = rd(a.pack)
        tp = s["checks"]["task_prefix"]
        n_pb = sum(r["phenomenon"] == "projectile_bounce" for r in pk)
        assert tp["projectile_bounce_prefixes"] == {"C1": n_pb} and n_pb > 0
        assert tp["composite_field_vs_prefix_mismatch"] == sum(r["phenomenon"] == "projectile_bounce" for r in ana)
        n_c = sum(r["task_id"].startswith("C") for r in ana)
        assert r2["decomposition"]["single_vs_composite"]["composite"]["triple"]["n_clips"] == n_c == tp["analysis_clips_per_kind"]["composite"]
        cs = r2["control_scores"]
        assert cs["vlm"]["partial_M_H_given_F"]["ci95"][0] > 0 and cs["wmr"]["partial_M_H_given_F"]["ci95"] is not None
        p3 = s["exp003_rule3_proxy_measurer_vs_judge"]
        assert {ana[20]["item_code"], ana[21]["item_code"]} <= set(p3["all_NA_item_codes"])
        assert p3["n_used"] + p3["n_all_NA"] + p3["n_missing"] == 788 and p3["kappa"] > 0
        assert sum(p3["table_measurer_judge"].values()) == p3["n_used"]
        ha = s["human_krippendorff_alpha"]["h300_analysis"]
        assert ha["n_items_with_labels"] == 280 and 0.3 < ha["q1"]["alpha"] < 0.95 and ha["q2"]["n_NA"] > 0
        assert ha["q2"]["alpha"] is not None and ha["q3"]["alpha"] is not None and ha["q1_alpha_lt_0.4"] is False
        assert s["human_krippendorff_alpha"]["all_labelled"]["n_items"] == 300
        st = r2["stratified_rho_M_Hm_F_quintiles"]   # planted M effect: clearly > 0 (seen 0.66 [0.61, 0.70])
        assert st["stratified_rho"]["ci95"][0] > 0.5 and sum(x["n"] for x in st["per_stratum"]) == 788, st
        assert len(st["per_stratum"]) == 5 and st["n_strata_undefined"] == 0 and st["stratified_rho"]["n_nan_boot"] == 0
        hr = s["human_robustness_M_H"]               # human H, planted: seen 0.64 [0.55, 0.70]
        assert hr["n_with_H"] == 280 and hr["stratified_rho_M_H_F_quintiles"]["stratified_rho"]["ci95"][0] > 0.4
        assert hr["triple_M_H_F"]["partial_M_H_given_F"]["ci95"][0] > 0.4
        assert "stratified_with_H" in s["rule3_calibration"]["rule2a_side_by_side_same_clips"]
        spl = r2["spline5_rho_M_Hm_given_logF"]["spline5_rho"]       # planted: seen 0.66 [0.62, 0.70]
        assert spl["ci95"][0] > 0.5 and spl["n_nan_boot"] == 0 and r2["stratified_rho_M_Hm_F_quintiles"]["note"] == STRAT5_NOTE
        assert hr["spline5_rho_M_H_given_logF"]["spline5_rho"]["ci95"][0] > 0.4   # human H planted: seen 0.64 [0.57, 0.71]
        sbs = s["rule3_calibration"]["rule2a_side_by_side_same_clips"]
        assert "spline5_with_H" in sbs and "spline5_with_H_m" in sbs and sbs["stratified_with_H"]["note"] == STRAT5_NOTE
        # PROTOCOL v3 (D-158): spline5 is the primary field; partial rho + strat20 supplementary; strat5 appendix only
        ana_rows = [r for r in I["pack"].values() if r["condition"] not in QC]
        assert r2["primary"] == PRIMARY == "spline5" and r2["primary_key"] == "a_spline5_rho_M_Hm_given_logF"
        assert r2[r2["primary_key"]] == r2["spline5_rho_M_Hm_given_logF"]["spline5_rho"] == spline_block(ana_rows, "H_m")["spline5_rho"]
        assert r2["supplementary_not_for_decision"] == ["a_partial_rho_M_Hm_given_F", "strat20_rho_M_Hm_F_20strata"]
        assert r2["appendix_only"] == ["stratified_rho_M_Hm_F_quintiles"] and all(k in r2 for k in r2["supplementary_not_for_decision"])
        # spline5 numbers == the pre-v3 spline5 path (HEAD summary.py on this same synthetic SA input, seed 21)
        assert (r2["a_spline5_rho_M_Hm_given_logF"]["point"], r2["a_spline5_rho_M_Hm_given_logF"]["ci95"]) == SA_SPLINE5_PRE_V3, \
            r2["a_spline5_rho_M_Hm_given_logF"]
        s20 = r2["strat20_rho_M_Hm_F_20strata"]
        assert s20["n_strata"] == 20 and len(s20["per_stratum"]) == 20 and sum(x["n"] for x in s20["per_stratum"]) == 788
        assert s20["note"] == STRAT20_NOTE and s20["stratified_rho"]["ci95"][0] > 0.4 and len(s20["cut_points_F"]) == 19
        assert s20["stratified_rho"] == strat_block(ana_rows, "H_m", K=20)["stratified_rho"]
        cs = r2["control_scores"]
        assert cs["primary"] == "spline5" and cs["vlm_spline5"] == spline_block(ana_rows, "H_m", mkey="vlm")
        assert cs["wmr_spline5"]["spline5_rho"]["ci95"] is not None and list(cs).index("vlm_spline5") < list(cs).index("vlm")
        assert all(g["primary"] == "spline5" and ("spline5_rho" in g["spline5"] or "skipped" in g["spline5"])
                   for d in r2["decomposition"].values() for g in d.values())
        assert r2["decomposition"]["condition"]["ctl"]["spline5"] == spline_block([r for r in ana_rows if r["condition"] == "ctl"], "H_m")
        assert all(v["primary"] == "spline5" and v["spline5"]["spline5_rho"]["ci95"] is not None for v in r2["per_judge_appendix"].values())
        se = r2["sensitivity"]   # D-158 add. 1: spline5 swaps the same variable as the partial triple
        assert se["primary"] == "spline5" and se["F_mean_spline5"] == spline_block(ana_rows, "H_m", fkey="F_mean")
        assert se["M_capped_spline5"] == spline_block(ana_rows, "H_m", mkey="M_capped")
        assert se["M_newgate_spline5"] == spline_block(ana_rows, "H_m", mkey="M_newgate")
        assert se["F_mean"] == triple_block(ana_rows, "H_m", fkey="F_mean") and "log F_mean" in se["F_mean_spline5"]["method"]
        assert "log F_peak" in se["M_capped_spline5"]["method"] and all(
            se[k + "_spline5"]["spline5_rho"]["n_nan_boot"] == 0 for k in ("F_mean", "M_capped", "M_newgate"))
        # synthetic F_mean = 0.4 F_peak and M_newgate = M: log F_mean is log F_peak shifted (same quantile knots after
        # the [0, 1] scaling) -> same spline5 as the primary (to rounding); M_newgate == M -> identical
        assert abs(se["F_mean_spline5"]["spline5_rho"]["point"] - r2["a_spline5_rho_M_Hm_given_logF"]["point"]) <= 2e-4
        assert se["M_newgate_spline5"]["spline5_rho"] == r2["a_spline5_rho_M_Hm_given_logF"]
        assert list(se).index("F_mean_spline5") < list(se).index("F_mean")
        assert hr["primary"] == "spline5" and hr["primary_spline5_rho_M_H_given_logF"] == hr["spline5_rho_M_H_given_logF"]["spline5_rho"]
        assert hr["strat20_rho_M_H_F_20strata"]["n_strata"] == 20 and hr["stratified_rho_M_H_F_quintiles"]["note"] == STRAT5_NOTE
        assert "strat20_with_H" in sbs and "strat20_with_H_m" in sbs
        assert s["rule3_calibration"]["rule2a_side_by_side_primary"]["primary_key"] == "spline5_with_H" in sbs
        mdt = open(os.path.join(a.out, "summary.md")).read()
        assert "(a) PRIMARY spline5" in mdt and mdt.index("PRIMARY spline5") < mdt.index("partial rho(M, H_m | F)") \
            and "Appendix: strat5" in mdt and "- sensitivity, spline5 first" in mdt
        assert s["checks"]["pack_F_peak_nonpositive_or_missing"] == 0   # synthetic F_peak is always > 0
        assert "projectile_bounce" in r2["decomposition"]["phenomenon"]
        by = I["by003b"]
        flat = {v["item_code"]: v for tv in by.values() for v in tv.values()}
        for code, want in planted.items():
            got = {k: flat[code][k] for k in want}
            assert got == want, (code, got, want)
        r4_ = s["rule4_exp003b_proxy"]
        m = r4_["main_meets_rate_paired"]["measure_seq-sim_only"]
        assert m["n_tasks"] == 99 and m["ci95"][0] > 0, m
        assert r4_["main_meets_rate_paired"]["measure_seq-vlm_video"]["n_tasks"] == 98
        sens = r4_["sensitivity_without_all_NA_tasks"]["measure_seq-sim_only"]
        drop = {tt for tt, v in by.items() if any(v.get(arm, {}).get("all_na") for arm in ("measure_seq", "sim_only"))}
        assert sens["n_tasks_removed_all_NA"] == len(drop) >= 3 and sens["n_tasks"] == 99 - len(drop & {tt for tt in by if "measure_seq" in by[tt]})
        hand = sum(1 for k, v in plan.items() if k[0] == "003b" and k[2] == J6 and v["labels"] and v["labels"]["q2"] == "NA"
                   and next(r for r in rd(a.b) if r["item_code"] == k[1])["arm"] == "sim_only")
        assert r4_["q2_NA_share_per_judge_arm"][J6]["sim_only"]["NA"] == hand
        assert r4_["per_arm"]["sim_only"]["n_clips"] == 100 and r4_["per_arm"]["measure_seq"]["n_clips"] == 99
        assert r4_["overpass_diff_measure_seq_minus_sim_only"]["ci95"] is not None
        r5 = s["rule5_interjudge"]
        assert r5["analysis_788"]["q1_kappa_linear"] > 0.3 and r5["analysis_788"]["n_both_parsed"] == 787
        assert r5["analysis_788"]["q1_spearman_clustered_ci"]["rho"]["ci95"][0] > 0
        r3 = s["rule3_calibration"]
        assert r3["n_h300_analysis"] == 280 and r3["rho_Hm_H"]["rho"]["ci95"][0] > 0 and r3["annotators_per_item"] == {3: 280}
        assert os.path.exists(os.path.join(a.out, "summary.md")) and os.path.exists(os.path.join(a.out, "model_qc.json"))
        # SB: 6.1 invalid (QC 20/40), labels absent -> H_m = gemini only, rule 3 skipped
        a, plan, _, ana, _ = _fake(os.path.join(root, "sb"), 22, [G, J6], qc_bad={G: 0, J6: 20}, labels=False)
        s, q, I = run(a)
        assert s["judges"][J6]["status"] == "invalid" and s["judges"][J6]["appendix_only"] and s["valid_judges"] == [G]
        c = ana[0]["item_code"]
        assert I["pack"][c]["H_m"] == plan[("pack", c, G)]["labels"]["q1"]
        assert I["pack"][ana[5]["item_code"]]["H_m"] is None and s["rule2"]["n_with_H_m"] == 787
        assert ana[5]["item_code"] in s["rule2"]["missing_H_m_item_codes"]
        assert s["rule2"]["per_judge_appendix"][J6]["valid"] is False and "skipped" in s["rule3_calibration"]
        assert "skipped" in s["human_krippendorff_alpha"] and "skipped" in s["human_robustness_M_H"]
        assert s["rule2"]["primary"] == "spline5" and "a_spline5_rho_M_Hm_given_logF" in s["rule2"]
        assert "analysis_788" in s["rule5_interjudge"]
        # SC: F-only confound, 6.1 absent -> raw rho(M,H_m) > 0 but partial ~ 0; rho(H_m,F) > 0
        a, _, _, _, _ = _fake(os.path.join(root, "sc"), 23, [G], qc_bad={G: 0}, mode="F_only", labels=True)
        s, _, _ = run(a)
        assert J6 not in s["judges"] and s["absent_judges"] == [J6] and "skipped" in s["rule5_interjudge"]
        c_ = s["rule2"]["c"]
        assert c_["rho_M_H"]["ci95"][0] > 0.2 and c_["rho_H_F"]["ci95"][0] > 0.5, c_
        pa = s["rule2"]["a_partial_rho_M_Hm_given_F"]
        # rank-linear residualisation removes most, not all, of a nonlinear (rounded / clipped) monotone F confound:
        # the partial is small vs raw but need not be exactly 0 (seen 0.05-0.09 on this generator)
        assert abs(pa["point"]) < 0.2 < c_["rho_M_H"]["point"] - 0.3 and c_["drop_rho_M_H_minus_partial"]["ci95"][0] > 0.4, (pa, c_)
        # stratified Spearman under the pure F confound: NOT ~0 on this generator (seen H_m 0.17 [0.11, 0.23], human H
        # 0.17 [0.06, 0.29]; outer quintiles 0.2-0.4): F still varies inside the wide outer quintiles of a lognormal F
        # and drives both M and H there. Reported to the authors (D-082 add. 4), not tuned; only "well below raw" asserted.
        st = s["rule2"]["stratified_rho_M_Hm_F_quintiles"]
        assert st["stratified_rho"]["point"] < c_["rho_M_H"]["point"] - 0.3, st
        # spline5 under this (strong, rho(H_m,F) ~0.8) pure F confound: seen 0.073 [0.011, 0.135] on this seed; over 20
        # seeds of this generator the point is -0.009 (sd 0.036), i.e. this seed is a ~2 sd draw -> bound the point only
        assert abs(s["rule2"]["spline5_rho_M_Hm_given_logF"]["spline5_rho"]["point"]) < 0.1
        assert abs(s["human_robustness_M_H"]["spline5_rho_M_H_given_logF"]["spline5_rho"]["point"]) < 0.1
        hr = s["human_robustness_M_H"]
        assert hr["stratified_rho_M_H_F_quintiles"]["stratified_rho"]["point"] < hr["triple_M_H_F"]["rho_M_H"]["point"] - 0.3
        # SD: 6.1 incomplete (3 pack items never succeeded) -> excluded unless --allow_incomplete
        a, plan, _, ana, _ = _fake(os.path.join(root, "sd"), 24, [G, J6], qc_bad={G: 0, J6: 0}, labels=False,
                                   drop_ana=(10, 11, 12), drop_judge=J6)
        s, _, I = run(a)
        assert s["judges"][J6]["status"] == "incomplete" and s["judges"][J6]["readout"] is None and s["valid_judges"] == [G]
        assert len(s["checks"]["unresolved_error_keys"]) == 3 and s["checks"]["coverage"][J6]["pack"]["missing"] == 3
        a.allow_incomplete = True
        s, _, I = run(a, write=False)
        assert s["judges"][J6]["status"] == "valid_on_incomplete_data" and s["valid_judges"] == [J6, G]
        assert s["rule5_interjudge"]["analysis_788"]["n_both_parsed"] == 788 - 1 - 3
        C = load_calls(a.calls, keep_values=False)
        assert all("labels" not in r for r in C["formal"].values())
        print("SELFTEST OK (EXP-003c; PROTOCOL v3 primary = spline5)")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    m = ap.add_mutually_exclusive_group()
    m.add_argument("--dry_schema", action="store_true", help="default: counts and coverage only")
    m.add_argument("--run", action="store_true", help="compute the readout and write files")
    m.add_argument("--selftest", action="store_true")
    ap.add_argument("--calls", default=R + "/EXP-003c/model_calls.jsonl")
    ap.add_argument("--pack", default=R + "/EXP-003/pack_v1/clips.jsonl")
    ap.add_argument("--b", default=R + "/EXP-003b/pack_v1/clips.jsonl")
    ap.add_argument("--h300", default=R + "/EXP-003c/h300_list.jsonl")
    ap.add_argument("--labels", default=R + "/EXP-003c/labels.jsonl")
    ap.add_argument("--out", default=R + "/EXP-003c")
    ap.add_argument("--allow_incomplete", action="store_true", help="also read out judges with missing calls (flagged)")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.run:
        return run(a)
    print(json.dumps(dict(mode="dry_schema", **structure(a)), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
