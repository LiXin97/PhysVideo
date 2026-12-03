"""EXP-003c: choose the motion-confound adjustment for rule 2(a)-style readouts by simulation (D-082 add. 5). Synthetic
data ONLY: no judge call, no label, no score field is read. From exp/results/EXP-003/pack_v1/clips.jsonl only task_id and
condition of the 788 analysis clips are read (the real cluster structure: 100 tasks, their clip counts and order).

Methods (M, H rank-transformed first; every statistic recomputed inside every bootstrap resample):
  spline5   ranks of M and H each regressed (OLS on the resample) on a natural cubic spline of log F_peak with 5 df plus
            intercept (R ns(df=5) convention: boundary knots = resample min / max, 4 interior knots at the resample's
            0.2/0.4/0.6/0.8 quantiles, np.quantile linear; ESL truncated-power basis on log F scaled to [0, 1]);
            Pearson correlation of the two residual vectors.
  strat10   stratified Spearman, F_peak deciles (np.quantile linear cut points, F equal to a cut -> lower stratum),
            Spearman rho(M, H) per stratum (>= 3 clips and non-constant ranks, else left out), mean weighted by stratum
            size -- the same rule as tools/exp003c/summary.py st_strat with 10 strata.
  strat20   the same with 20 strata.
  partial   partial Spearman rho(M, H | F) (rank-transform M, H, F; textbook partial on rank correlations), = summary.py.
  strat5    (extra, not a candidate) the current 5-stratum version in summary.py.
  raw       (extra, not a candidate) unadjusted Spearman rho(M, H): shows how strong the tested confound is.
CI: task-clustered bootstrap, A1.boot_idx(100) (numpy default_rng(0).integers(0, 100, (10000, 100))), the same index
matrix for every dataset (as summary.py); each resampled task brings all its clips with multiplicity. Vectorised as
integer clip weights: a statistic on the expanded resample equals the weighted statistic (weighted average ranks, weighted
Pearson, weighted OLS, expanded-sample np.quantile); --check compares the vectorised code with a plain loop over expanded
resamples that calls summary.py's own functions.
Generators (3 forms x {pure F confound, planted 0.2, planted 0.4}, 200 seeds each; numpy default_rng([form, effect, seed])):
  log F = task effect N(0, 0.4^2) + 0.5 t_5 (clip), F_peak = exp(1 + log F): synthetic long right tail (real F_peak values
  are not read). Latent M* = sqrt(.5) g(logF) + sqrt(.5) e_M, H* = sqrt(.5) h(logF) + sqrt(.5) e_H with g, h standardised
  shape functions; e_M = a Q + sqrt(1-a^2) n_M, e_H = a Q + sqrt(1-a^2) n_H; Q, n_M, n_H independent, each 30% task-level /
  70% clip-level variance. Pure confound: a = 0 (M and H independent given F). Planted: a calibrated so that the oracle
  (population conditional rank correlation of M and H given F: 400,000 clips, ranks, residuals of 400 equal-count F bins)
  is 0.2 or 0.4. Observed M = -exp(-0.8 M*) with M = -1 for "unmeasurable" clips (probability logistic(-2 + 0.8 logF),
  depends on F only); observed H = mean of 2 judges' clip(round(3 + H* + N(0, 0.6^2)), 1, 5) (9 levels, many ties).
  forms: linear g = h = logF; monotone g = exp(1.2 min(logF, 3)), h = max(logF + 2.5, 0)^2; inverted_u g = -logF^2,
  h = -(logF - 0.25)^2. (v1 used g = exp(1.2 logF) uncapped: exp of a t5 tail has no finite moments, the population
  standardisation (sd ~1.3e7) flattened g, so M did not depend on F and the monotone pure-confound cell tested nothing;
  v1 kept in ckpts .../method_calibration/, v2 = .../method_calibration_v2/.)
Selection (D-082 add. 5, fixed before any run): among spline5 / strat10 / strat20 / partial, those whose 95% CI excludes 0
in <= 10% of seeds in ALL three pure-confound versions qualify; pick the qualifying method with the highest detection rate
(CI low > 0) in the planted versions (mean over the 6 planted cells; ties -> the lower maximum false-positive rate). None
qualifies -> no pick.
usage: nice -n 19 python3 tools/exp003c/method_calibration.py --check
       nice -n 19 python3 tools/exp003c/method_calibration.py --bench
       nice -n 19 python3 tools/exp003c/method_calibration.py --run --procs 24 --out DIR [--seeds 200]
       python3 tools/exp003c/method_calibration.py --report --out DIR --md exp/results/EXP-003c/method_calibration.md
H300 check (D-082 add. 6): spline5 only, the three pure-confound forms, 200 seeds each, with the cluster structure of the
280 H300 analysis clips (task_id / role of exp/results/EXP-003c/h300_list.jsonl, fixed, md5 checked; nothing
else of the file is read); same bootstrap (A1.boot_idx over the 100 H300 tasks, 10,000, seed 0).
       nice -n 19 python3 tools/exp003c/method_calibration.py --h300_check --procs 24 [--out_h300 DIR]
       python3 tools/exp003c/method_calibration.py --report_h300 [--out_h300 DIR] --md ...   (writes a marked md section)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import collections  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
PACK = PV + "/exp/results/EXP-003/pack_v1/clips.jsonl"
QC = ("qc_right", "qc_wrong")
H300 = PV + "/exp/results/EXP-003c/h300_list.jsonl"
H300_MD5 = "18e51514538a3ccde58ce78e59865b43"
H300_BEGIN, H300_END = "<!-- h300-check:begin -->", "<!-- h300-check:end -->"
METHODS = ("spline5", "strat10", "strat20", "partial", "strat5", "raw")
CANDIDATES = ("spline5", "strat10", "strat20", "partial")
FORMS = ("linear", "monotone", "inverted_u")
EFFECTS = (("pure", 0.0), ("planted_0.2", 0.2), ("planted_0.4", 0.4))
FP_MAX = 0.10
CHUNK = 500


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


A1 = _load("a1", PV + "/tools/exp002/sel/a1_pool_readout.py")


def task_structure(h300=False):
    """task index per analysis clip (file order), number of tasks. Only task_id / condition (H300: role) are kept."""
    tids = []
    if h300:
        import hashlib
        assert hashlib.md5(open(H300, "rb").read()).hexdigest() == H300_MD5, "H300 list changed since <RUN_COMMIT>"
    for l in open(H300 if h300 else PACK):
        if l.strip():
            r = json.loads(l)
            if (r["role"] == "analysis") if h300 else (r["condition"] not in QC):
                tids.append(r["task_id"])
    tasks = sorted(set(tids))
    pos = {t: i for i, t in enumerate(tasks)}
    return np.array([pos[t] for t in tids]), len(tasks)


# ---------------------------------------------------------------- generators
def shapes(form, z):
    if form == "linear":
        return z, z
    if form == "monotone":   # v2: log F capped at 3 inside exp (v1 exp(1.2 logF) of a t5 tail had no finite moments)
        return np.exp(1.2 * np.minimum(z, 3.0)), np.maximum(z + 2.5, 0.0) ** 2
    if form == "inverted_u":
        return -z ** 2, -(z - 0.25) ** 2
    raise ValueError(form)


def _logf(rng, ti, T):
    return rng.normal(0, 0.4, T)[ti] + 0.5 * rng.standard_t(5, len(ti))


_STD = {}


def std_consts(form):
    if form not in _STD:
        rng = np.random.default_rng(12345)
        z = _logf(rng, np.arange(2_000_000) // 8, 250_000)
        g, h = shapes(form, z)
        _STD[form] = (g.mean(), g.std(), h.mean(), h.std())
    return _STD[form]


def generate(form, a, rng, ti, T):
    n = len(ti)
    z = _logf(rng, ti, T)
    g, h = shapes(form, z)
    gm, gs, hm, hs = std_consts(form)
    g, h = (g - gm) / gs, (h - hm) / hs

    def noise():
        return math.sqrt(0.3) * rng.normal(size=T)[ti] + math.sqrt(0.7) * rng.normal(size=n)
    Q, nM, nH = noise(), noise(), noise()
    b = math.sqrt(1 - a * a)
    Ms = math.sqrt(0.5) * g + math.sqrt(0.5) * (a * Q + b * nM)
    Hs = math.sqrt(0.5) * h + math.sqrt(0.5) * (a * Q + b * nH)
    M = -np.exp(-0.8 * Ms)
    M[rng.random(n) < 1 / (1 + np.exp(-(-2.0 + 0.8 * z)))] = -1.0
    H = np.mean([np.clip(np.round(3 + Hs + rng.normal(0, 0.6, n)), 1, 5) for _ in range(2)], axis=0)
    return M, H, np.exp(1.0 + z)


def rankavg(x):
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return ((np.cumsum(cnt) - cnt) + (cnt + 1) / 2.0)[inv]


def oracle(form, a, n_pop=400_000, bins=400, seed=777):
    rng = np.random.default_rng(seed)
    ti = np.arange(n_pop) // 8
    M, H, F = generate(form, a, rng, ti, n_pop // 8)
    rM, rH = rankavg(M), rankavg(H)
    b = np.minimum((rankavg(F) - 1) * bins // n_pop, bins - 1).astype(int)
    res = []
    for r in (rM, rH):
        mu = np.bincount(b, r, bins) / np.bincount(b, None, bins)
        res.append(r - mu[b])
    return float(np.corrcoef(res[0], res[1])[0, 1])


def calibrate(form, target):
    lo, hi = 0.0, 0.99
    for _ in range(18):
        mid = (lo + hi) / 2
        if oracle(form, mid) < target:
            lo = mid
        else:
            hi = mid
    a = (lo + hi) / 2
    return a, oracle(form, a)


# ---------------------------------------------------------------- vectorised weighted statistics
class Sorted:
    """sort order + tie groups of a fixed value vector (shared by every resample)."""

    def __init__(self, v):
        self.order = np.argsort(v, kind="stable")
        vs = v[self.order]
        self.vs = vs
        new = np.r_[True, vs[1:] != vs[:-1]]
        self.starts = np.flatnonzero(new)
        self.grp = np.cumsum(new) - 1
        self.inv = np.empty_like(self.order)
        self.inv[self.order] = np.arange(len(v))


def wrank(W, S):
    """weighted average ranks (= ranks on the expanded resample) in the original clip order."""
    G = np.add.reduceat(W[:, S.order], S.starts, axis=1)
    R = (np.cumsum(G, axis=1) - G) + (G + 1) / 2.0
    return R[:, S.grp][:, S.inv]


def wpearson(x, y, W):
    sw = W.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        dx = x - (W * x).sum(1, keepdims=True) / sw
        dy = y - (W * y).sum(1, keepdims=True) / sw
        sxy, sxx, syy = (W * dx * dy).sum(1), (W * dx * dx).sum(1), (W * dy * dy).sum(1)
        d = np.sqrt(sxx * syy)
        return np.where(d > 0, sxy / np.where(d > 0, d, 1), np.nan)


def wquant(W, S, ps):
    """np.quantile(expanded resample, p) (linear) per row, for every p; S = Sorted of the value vector."""
    cum = np.cumsum(W[:, S.order], axis=1)
    N = cum[:, -1]
    n = W.shape[1]
    out = []
    for p in ps:
        h = (N - 1) * p
        j0 = np.floor(h)
        fr = h - j0
        i0 = np.minimum((cum <= j0[:, None]).sum(1), n - 1)
        i1 = np.minimum((cum <= (j0 + 1)[:, None]).sum(1), n - 1)
        out.append(S.vs[i0] + fr * (S.vs[i1] - S.vs[i0]))
    return np.stack(out, 1)


def ns_basis(u, kn):
    """ESL natural cubic spline basis; u (B, n) in [0, 1]; kn (B, K) knots incl. boundary -> (B, n, K)."""
    K = kn.shape[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        def d(k):
            return (np.maximum(u - kn[:, k, None], 0) ** 3 - np.maximum(u - kn[:, K - 1, None], 0) ** 3) / (kn[:, K - 1, None] - kn[:, k, None])
        dl = d(K - 2)
        cols = [np.ones_like(u), u] + [d(k) - dl for k in range(K - 2)]
    return np.stack(cols, 2)


def stats_chunk(W, M, H, F, SM, SH, SF, SX, x, methods=METHODS):
    """the requested methods for the resamples in W (B, n) -> dict method -> (B,)."""
    out = {}
    rM, rH = wrank(W, SM), wrank(W, SH)
    if "raw" in methods or "partial" in methods:
        rF = wrank(W, SF)
        mh, mf, hf = wpearson(rM, rH, W), wpearson(rM, rF, W), wpearson(rH, rF, W)
        out["raw"] = mh
        with np.errstate(invalid="ignore", divide="ignore"):
            out["partial"] = (mh - mf * hf) / np.sqrt((1 - mf * mf) * (1 - hf * hf))
    if "spline5" in methods:
        out["spline5"] = spline_chunk(W, rM, rH, SX, x)
    # stratified
    for K in (5, 10, 20):
        if "strat%d" % K not in methods:
            continue
        cuts = wquant(W, SF, [k / K for k in range(1, K)])
        st = (cuts[:, None, :] < F[None, :, None]).sum(2)
        num = np.zeros(len(W))
        den = np.zeros(len(W))
        for k in range(K):
            Wk = W * (st == k)
            nk = Wk.sum(1)
            r = wpearson(wrank(Wk, SM), wrank(Wk, SH), Wk)
            good = (nk >= 3) & np.isfinite(r)
            num += np.where(good, nk * np.nan_to_num(r), 0)
            den += np.where(good, nk, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["strat%d" % K] = np.where(den > 0, num / den, np.nan)
    return out


def spline_chunk(W, rM, rH, SX, x):
    """spline5 on weighted resamples: residual correlation of rank(M), rank(H) after ns(log F, df=5) + intercept."""
    kn = wquant(W, SX, (0.0, 0.2, 0.4, 0.6, 0.8, 1.0))
    span = (kn[:, -1] - kn[:, 0])[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        u = (x[None, :] - kn[:, :1]) / span
        knu = (kn - kn[:, :1]) / span
    X = ns_basis(u, knu)
    XW = X * W[:, :, None]
    A = np.einsum("bni,bnj->bij", XW, X)
    Y = np.stack([rM, rH], 2)
    rhs = np.einsum("bni,bnk->bik", XW, Y)
    beta = np.full(rhs.shape, np.nan)
    ok = np.isfinite(A).all((1, 2)) & np.isfinite(rhs).all((1, 2))
    if ok.any():
        try:
            beta[ok] = np.linalg.solve(A[ok], rhs[ok])
        except np.linalg.LinAlgError:
            for b in np.flatnonzero(ok):
                try:
                    beta[b] = np.linalg.solve(A[b], rhs[b])
                except np.linalg.LinAlgError:
                    pass
    R = Y - np.einsum("bni,bik->bnk", X, beta)
    return wpearson(R[:, :, 0], R[:, :, 1], W)


_BOOT = {}


def boot_weights(ti, T, lo, hi):
    if T not in _BOOT:
        _BOOT[T] = A1.boot_idx(T)
    idx = _BOOT[T][lo:hi]
    cnt = np.zeros((len(idx), T))
    np.add.at(cnt, (np.repeat(np.arange(len(idx)), idx.shape[1]), idx.ravel()), 1)
    return cnt[:, ti]


def analyse(M, H, F, ti, T, nboot=None, methods=METHODS):
    SM, SH, SF = Sorted(M), Sorted(H), Sorted(F)
    x = np.log(F)
    SX = Sorted(x)
    pt = stats_chunk(np.ones((1, len(M))), M, H, F, SM, SH, SF, SX, x, methods)
    nb = nboot or A1.NBOOT
    vals = {m: [] for m in methods}
    for lo in range(0, nb, CHUNK):
        W = boot_weights(ti, T, lo, min(lo + CHUNK, nb))
        r = stats_chunk(W, M, H, F, SM, SH, SF, SX, x, methods)
        for m in methods:
            vals[m].append(r[m])
    out = {}
    for m in methods:
        v = np.concatenate(vals[m])
        g = v[np.isfinite(v)]
        out[m] = dict(point=float(pt[m][0]), lo=float(np.percentile(g, 2.5)) if len(g) else None,
                      hi=float(np.percentile(g, 97.5)) if len(g) else None, n_nan=int(len(v) - len(g)))
    return out


# ---------------------------------------------------------------- loop reference (expanded resamples, summary.py code)
def check(nres=40):
    S3 = _load("s3c", PV + "/tools/exp003c/summary.py")
    ti, T = task_structure()
    worst = collections.defaultdict(float)
    for form in FORMS:
        M, H, F = generate(form, 0.4, np.random.default_rng([9, FORMS.index(form)]), ti, T)
        SM, SH, SF = Sorted(M), Sorted(H), Sorted(F)
        x = np.log(F)
        W = boot_weights(ti, T, 0, nres)
        vec = stats_chunk(W, M, H, F, SM, SH, SF, Sorted(x), x)
        idx = A1.boot_idx(T)[:nres]
        for b in range(nres):
            sel = np.repeat(np.arange(len(ti)), np.bincount(idx[b], minlength=T)[ti])
            m, hh, f = M[sel], H[sel], F[sel]
            ref = {"partial": S3.st_triple(m, hh, f)["partial_M_H_given_F"], "strat5": S3.st_strat(m, hh, f)["stratified_rho"]}
            for K in (10, 20):
                cuts = np.quantile(f, [k / K for k in range(1, K)])
                s = np.searchsorted(cuts, f, side="left")
                num = den = 0.0
                for k in range(K):
                    q = s == k
                    r = S3.spearman(m[q], hh[q]) if q.sum() >= 3 else math.nan
                    if not math.isnan(r):
                        num += q.sum() * r
                        den += q.sum()
                ref["strat%d" % K] = num / den
            lx = np.log(f)
            kn = np.quantile(lx, [0, .2, .4, .6, .8, 1])
            u, knu = (lx - kn[0]) / (kn[-1] - kn[0]), (kn - kn[0]) / (kn[-1] - kn[0])
            X = ns_basis(u[None], knu[None])[0]
            res = [y - X @ np.linalg.lstsq(X, y, rcond=None)[0] for y in (S3.rankavg(m), S3.rankavg(hh))]
            ref["spline5"] = float(np.corrcoef(res[0], res[1])[0, 1])
            for k, v in ref.items():
                worst[k] = max(worst[k], abs(v - vec[k][b]))
    print(json.dumps({"check_max_abs_diff_vectorised_vs_loop": {k: float("%.3g" % v) for k, v in worst.items()},
                      "n_resamples_per_form": nres}))
    assert all(v < 1e-8 for v in worst.values()), worst


# ---------------------------------------------------------------- driver
def _job(args):
    form, eff, a, seed, ti, T = args
    rng = np.random.default_rng([FORMS.index(form), [e for e, _ in EFFECTS].index(eff), seed])
    M, H, F = generate(form, a, rng, ti, T)
    t0 = time.time()
    r = analyse(M, H, F, ti, T)
    return dict(form=form, effect=eff, a=a, seed=seed, sec=round(time.time() - t0, 2), **r)


def run(a):
    ti, T = task_structure()
    os.makedirs(a.out, exist_ok=True)
    calp = os.path.join(a.out, "calibration.json")
    if os.path.exists(calp):
        cal = json.load(open(calp))
    else:
        cal = {}
        for form in FORMS:
            cal[form] = {"pure": dict(a=0.0, oracle=oracle(form, 0.0))}
            for eff, tgt in EFFECTS[1:]:
                aa, orc = calibrate(form, tgt)
                cal[form][eff] = dict(a=aa, oracle=orc)
        tmp = calp + ".tmp"
        json.dump(cal, open(tmp, "w"), indent=1)
        os.replace(tmp, calp)
    print(json.dumps({"calibration": cal}))
    outp = os.path.join(a.out, "runs.jsonl")
    done = set()
    if os.path.exists(outp):
        for l in open(outp):
            r = json.loads(l)
            done.add((r["form"], r["effect"], r["seed"]))
    jobs = [(f, e, cal[f][e]["a"], s, ti, T) for f in FORMS for e, _ in EFFECTS for s in range(a.seeds)
            if (f, e, s) not in done]
    print(json.dumps({"jobs": len(jobs), "done_before": len(done), "procs": a.procs}), flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.procs) as pool, open(outp, "a") as f:
        for i, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=1)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if (i + 1) % 100 == 0:
                print(json.dumps({"done": i + 1, "of": len(jobs), "elapsed_s": round(time.time() - t0)}), flush=True)
    print(json.dumps({"finished": len(jobs), "wall_s": round(time.time() - t0)}))


def _job_h300(args):
    form, seed, ti, T = args
    rng = np.random.default_rng([FORMS.index(form), 0, seed])
    M, H, F = generate(form, 0.0, rng, ti, T)
    t0 = time.time()
    r = analyse(M, H, F, ti, T, methods=("spline5",))
    return dict(form=form, effect="pure", seed=seed, n_clips=len(ti), n_tasks=T, sec=round(time.time() - t0, 2), **r)


def run_h300(a):
    ti, T = task_structure(h300=True)
    os.makedirs(a.out_h300, exist_ok=True)
    outp = os.path.join(a.out_h300, "runs.jsonl")
    done = set()
    if os.path.exists(outp):
        done = {(r["form"], r["seed"]) for r in map(json.loads, open(outp))}
    jobs = [(f, s, ti, T) for f in FORMS for s in range(a.seeds) if (f, s) not in done]
    print(json.dumps({"h300_clips": len(ti), "h300_tasks": T, "jobs": len(jobs), "done_before": len(done)}), flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.procs) as pool, open(outp, "a") as f:
        for r in pool.imap_unordered(_job_h300, jobs, chunksize=1):
            f.write(json.dumps(r) + "\n")
            f.flush()
    print(json.dumps({"finished": len(jobs), "wall_s": round(time.time() - t0)}))


def h300_section(out_h300, seeds):
    rows = [json.loads(l) for l in open(os.path.join(out_h300, "runs.jsonl"))]
    fp, pt, wd, n = {}, {}, {}, {}
    for f in FORMS:
        rr = [r for r in rows if r["form"] == f]
        lo = np.array([r["spline5"]["lo"] for r in rr], float)
        hi = np.array([r["spline5"]["hi"] for r in rr], float)
        fp[f] = float(np.mean((lo > 0) | (hi < 0)))
        pt[f] = float(np.mean([r["spline5"]["point"] for r in rr]))
        wd[f] = float(np.mean(hi - lo))
        n[f] = len(rr)
    ok = all(v <= FP_MAX for v in fp.values())
    nc = rows[0]["n_clips"] if rows else 0
    nt = rows[0]["n_tasks"] if rows else 0
    L = [H300_BEGIN, "## H300 check (D-082 补记 6)", "",
         "spline5 only, pure F confound (no direct M–H link), the three generators above (monotone with log F ≤ 3 inside "
         "exp), %d seeds each; cluster structure of the %d H300 analysis clips over %d tasks (task_id / role of "
         "`exp/results/EXP-003c/h300_list.jsonl`, fixed at <RUN_COMMIT>, md5 18e515…5b43); bootstrap A1.boot_idx(%d), 10,000 "
         "resamples, seed 0. Raw rows `%s/runs.jsonl`." % (seeds, nc, nt, nt, out_h300), "",
         "| form | seeds | FP rate (CI excludes 0) | mean point | mean CI width |", "|---|---|---|---|---|"]
    for f in FORMS:
        L.append("| %s | %d | %.3f | %+.3f | %.2f |" % (f, n[f], fp[f], pt[f], wd[f]))
    L += ["", "All three ≤ %.2f: **%s**." % (FP_MAX, "yes" if ok else "NO"), "", H300_END]
    return "\n".join(L), fp, ok


def splice_section(md_text, section):
    if H300_BEGIN in md_text and H300_END in md_text:
        return md_text[:md_text.index(H300_BEGIN)] + section + md_text[md_text.index(H300_END) + len(H300_END):]
    return md_text.rstrip("\n") + "\n\n" + section + "\n"


def report_h300(a):
    sec, fp, ok = h300_section(a.out_h300, a.seeds)
    old = open(a.md).read() if os.path.exists(a.md) else ""
    tmp = a.md + ".tmp"
    open(tmp, "w").write(splice_section(old, sec))
    os.replace(tmp, a.md)
    print(json.dumps(dict(h300_fp=fp, all_le_0p10=ok)))


def confound_diag(ti, T, seeds=20):
    """pure-confound strength per form: mean Spearman rho(M,F), rho(H,F), rho(M,H) over seeds (same generator seeds)."""
    out = {}
    for form in FORMS:
        v = []
        for seed in range(seeds):
            M, H, F = generate(form, 0.0, np.random.default_rng([FORMS.index(form), 0, seed]), ti, T)
            rM, rH, rF = rankavg(M), rankavg(H), rankavg(F)
            v.append([np.corrcoef(rM, rF)[0, 1], np.corrcoef(rH, rF)[0, 1], np.corrcoef(rM, rH)[0, 1]])
        out[form] = np.mean(v, 0).tolist()
    return out


def report(a):
    cal = json.load(open(os.path.join(a.out, "calibration.json")))
    rows = [json.loads(l) for l in open(os.path.join(a.out, "runs.jsonl"))]
    cell = collections.defaultdict(list)
    for r in rows:
        cell[(r["form"], r["effect"])].append(r)
    tab = {}
    for (form, eff), rr in cell.items():
        for m in METHODS:
            lo = np.array([x[m]["lo"] for x in rr], float)
            hi = np.array([x[m]["hi"] for x in rr], float)
            pt = np.array([x[m]["point"] for x in rr], float)
            tab[(form, eff, m)] = dict(n=len(rr), excl0=float(np.mean((lo > 0) | (hi < 0))), det=float(np.mean(lo > 0)),
                                       mean_point=float(np.nanmean(pt)), mean_width=float(np.nanmean(hi - lo)),
                                       n_nan_boot=int(sum(x[m]["n_nan"] for x in rr)))
    fp = {m: max(tab[(f, "pure", m)]["excl0"] for f in FORMS) for m in METHODS}
    det = {m: float(np.mean([tab[(f, e, m)]["det"] for f in FORMS for e, _ in EFFECTS[1:]])) for m in METHODS}
    qual = [m for m in CANDIDATES if fp[m] <= FP_MAX]
    pick = sorted(qual, key=lambda m: (-det[m], fp[m]))[0] if qual else None
    secs = [r["sec"] for r in rows]
    L = ["# EXP-003c: motion-confound adjustment chosen by simulation (D-082 补记 5)", "",
         "Synthetic data only (no judge call, label or score field read). Script `tools/exp003c/method_calibration.py`; raw "
         "per-seed results `%s/runs.jsonl` (%d rows), calibration `%s/calibration.json`." % (a.out, len(rows), a.out), "",
         "## Setup",
         "- Cluster structure: the real 788 analysis clips of pack_v1 (100 tasks, real clip counts per task; only task_id / "
         "condition read). F_peak: synthetic long-tailed (log F = task N(0, 0.4²) + 0.5·t₅, F = exp(1 + log F)); real F "
         "values not read.",
         "- Latent M\\*, H\\* = √½·shape(log F) + √½·(a·Q + √(1−a²)·noise); Q and noises 30% task / 70% clip variance. "
         "Observed M = −exp(−0.8 M\\*), M = −1 for \"unmeasurable\" clips (probability depends on F only); observed H = mean "
         "of 2 judges' clip(round(3 + H\\* + N(0, 0.6²)), 1, 5) (9 levels).",
         "- Shapes: linear g = h = log F; monotone g = exp(1.2 log F), h = max(log F + 2.5, 0)²; inverted U g = −log F², "
         "h = −(log F − 0.25)².",
         "- True effect = oracle conditional rank correlation of M, H given F (400k clips, 400 F bins); a calibrated by "
         "bisection. Pure confound a = 0.",
         "- Methods (ranks of M, H first; refit / re-stratify in every resample): spline5 = residual correlation after a "
         "natural cubic spline of log F (5 df, knots at the resample's quantiles); strat10 / strat20 = stratified "
         "Spearman over F deciles / 20 strata (same rule as summary.py); partial = current partial Spearman; strat5 = "
         "current 5-stratum version (extra, not a candidate).",
         "- CI: task-clustered bootstrap, 10,000 resamples, A1.boot_idx seed 0 (same matrix every dataset), 95% "
         "percentile; vectorised as integer clip weights, checked equal (< 1e-8) to a loop over expanded resamples "
         "using summary.py's functions.",
         "- %d seeds per cell; selection rule fixed before the run (D-082 补记 5): qualify if CI excludes 0 in ≤ 10%% of "
         "seeds in all three pure-confound versions; pick the highest mean detection rate (CI low > 0) over the 6 planted "
         "cells." % (a.seeds,), "",
         "- Revision (before any formal readout): the first run's monotone generator was broken (uncapped exp of a "
         "t₅-tailed log F; M had no F dependence, rank corr 0.007, so its pure-confound cell could not produce false "
         "positives). Fixed by capping log F at 3 inside exp; the 600 monotone datasets were re-run, the linear and "
         "inverted-U rows (unchanged generators, re-checked bit-identical) carried over. First run kept in "
         "`.../EXP-003c/method_calibration/` (its monotone rows invalid). The selection rule was not changed.", "",
         "## Confound strength (pure confound, mean of 20 seeds: Spearman ρ(M,F), ρ(H,F), raw ρ(M,H))", "",
         "| form | ρ(M,F) | ρ(H,F) | raw ρ(M,H) |", "|---|---|---|---|"] + [
             "| %s | %.3f | %.3f | %.3f |" % ((f,) + tuple(v)) for f, v in confound_diag(*task_structure()).items()] + [
         "", "Non-monotone shapes give small ρ(·,F) but a strong dependence on F; raw ρ(M,H) is the spurious association "
         "each method has to remove.", "",
         "## Calibration (oracle)", "", "| form | pure | planted 0.2 | planted 0.4 |", "|---|---|---|---|"]
    for f in FORMS:
        L.append("| %s | %s |" % (f, " | ".join("a=%.3f, oracle %.3f" % (cal[f][e]["a"], cal[f][e]["oracle"]) for e, _ in EFFECTS)))
    L += ["", "## False-positive rate (pure confound: share of seeds whose CI excludes 0)", "",
          "| method | " + " | ".join(FORMS) + " | max |", "|---|" + "---|" * (len(FORMS) + 1)]
    for m in METHODS:
        L.append("| %s | %s | %.3f |" % (m, " | ".join("%.3f" % tab[(f, "pure", m)]["excl0"] for f in FORMS), fp[m]))
    L += ["", "## Detection rate (planted: share of seeds with CI low > 0)", "",
          "| method | " + " | ".join("%s %s" % (f, e.split("_")[1]) for f in FORMS for e, _ in EFFECTS[1:]) + " | mean |",
          "|---|" + "---|" * (2 * len(FORMS) + 1)]
    for m in METHODS:
        L.append("| %s | %s | %.3f |" % (m, " | ".join("%.3f" % tab[(f, e, m)]["det"] for f in FORMS for e, _ in EFFECTS[1:]), det[m]))
    L += ["", "## Bias: mean point estimate − oracle", "",
          "| method | " + " | ".join("%s %s" % (f, e.split("_")[-1] if e != "pure" else "pure") for f in FORMS for e, _ in EFFECTS) + " |",
          "|---|" + "---|" * (3 * len(FORMS))]
    for m in METHODS:
        L.append("| %s | %s |" % (m, " | ".join("%+.3f" % (tab[(f, e, m)]["mean_point"] - cal[f][e]["oracle"])
                                               for f in FORMS for e, _ in EFFECTS)))
    L += ["", "## Mean point estimate (mean CI width)", "",
          "| method | " + " | ".join("%s %s" % (f, e.split("_")[-1] if e != "pure" else "pure") for f in FORMS for e, _ in EFFECTS) + " |",
          "|---|" + "---|" * (3 * len(FORMS))]
    for m in METHODS:
        L.append("| %s | %s |" % (m, " | ".join("%.3f (%.2f)" % (tab[(f, e, m)]["mean_point"], tab[(f, e, m)]["mean_width"])
                                               for f in FORMS for e, _ in EFFECTS)))
    ranked = sorted(qual, key=lambda m: (-det[m], fp[m]))
    gap = (det[ranked[0]] - det[ranked[1]]) if len(ranked) > 1 else None
    near = [m for m in CANDIDATES if abs(fp[m] - FP_MAX) <= 0.02]
    L += ["", "## Selection outcome", "",
          "- Qualifying (max FP ≤ %.2f): %s." % (FP_MAX, ", ".join(qual) if qual else "none"),
          "- Pick: **%s**." % (pick or "none qualifies — no pick (all numbers above)"),
          "- Detection gap pick − runner-up: %s (SE of one rate at %d seeds ≈ 0.03; a mean over 6 cells is less noisy, but a "
          "gap of 1–2 points is within noise)." % ("n/a" if gap is None else "%.3f (%s)" % (gap, ranked[1]), a.seeds),
          "- Minimum detection rate over the 6 planted cells: %s (at n = 788 and true ρ ≥ 0.2 detection is close to "
          "saturated, so this criterion separates the candidates only weakly)." % (
              ", ".join("%s %.3f" % (m, min(tab[(f, e, m)]["det"] for f in FORMS for e, _ in EFFECTS[1:])) for m in CANDIDATES)),
          "- Candidates whose max FP is within 0.02 of the 0.10 line (boundary within 200-seed noise): %s." % (
              ", ".join("%s %.3f" % (m, fp[m]) for m in near) or "none"),
          "- summary.py's readout is unchanged; research decides after reading this file.", "",
          "Compute: %d datasets × 10,000 resamples, %d processes at nice 19 on the controller; per dataset median %.1f s.%s" % (
              len(rows), a.procs, float(np.median(secs)), (" " + a.wall_note) if a.wall_note else ""), ""]
    text = "\n".join(L)
    old = open(a.md).read() if os.path.exists(a.md) else ""
    if H300_BEGIN in old and H300_END in old:   # keep the H300 check section written by --report_h300
        text = splice_section(text, old[old.index(H300_BEGIN):old.index(H300_END) + len(H300_END)])
    tmp = a.md + ".tmp"
    open(tmp, "w").write(text)
    os.replace(tmp, a.md)
    print(json.dumps(dict(fp=fp, det=det, qualifying=qual, pick=pick, rows=len(rows))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--check", action="store_true")
    m.add_argument("--bench", action="store_true")
    m.add_argument("--run", action="store_true")
    m.add_argument("--report", action="store_true")
    m.add_argument("--h300_check", action="store_true")
    m.add_argument("--report_h300", action="store_true")
    ap.add_argument("--out", default=(os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-003c/method_calibration_v2"))
    ap.add_argument("--md", default=PV + "/exp/results/EXP-003c/method_calibration.md")
    ap.add_argument("--out_h300", default=(os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-003c/method_calibration_h300"))
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--wall_note", default="", help="free text appended to the compute line of the md")
    a = ap.parse_args()
    if a.check:
        return check()
    if a.bench:
        ti, T = task_structure()
        M, H, F = generate("monotone", 0.3, np.random.default_rng(1), ti, T)
        t0 = time.time()
        analyse(M, H, F, ti, T)
        s = time.time() - t0
        n = len(FORMS) * len(EFFECTS) * a.seeds
        print(json.dumps({"sec_per_dataset_10000": round(s, 1), "datasets": n,
                          "est_wall_min_at_procs": round(s * n / a.procs / 60, 1), "procs": a.procs}))
        return
    if a.run:
        return run(a)
    if a.h300_check:
        return run_h300(a)
    if a.report_h300:
        return report_h300(a)
    return report(a)


if __name__ == "__main__":
    main()
