"""EXP-007d CPU smoke (control machine: no GPU, no model weights, no network; every output goes under --work, nothing is
written to the shared disk). Checks, in order:
  1 configs   gens_nov3 = the repo's geophys_physicsiq.json minus its DINOv3 members (order, fields, fusion unchanged);
              stores / layers / jobs each configuration needs; gdef* readout layers (dinov3 18, dinov2 12).
  2 gdef      geophys_score.combine (gdef path) on a synthetic manifest + signal cache == geophys.rate per task with
              video_signals patched to return the same signals (exact).
  3 gens      geophys_score.combine (gens / gens_nov3 path) on synthetic feature stores (random trajectories, every
              member of both configs computed by the repo's compute_member) == geophys.pick on the same sets reading
              the same stores (ensure_store patched to a no-op): same chosen clip in every task, incl. a task with a
              missing clip; ties: fused scores on round(., 9).
  3b seeds    (D-110 addendum 4) VOneNet seed stores on the same synthetic set: jobs lists one VOneNet extraction per seed;
              combine --vone_seeds 0-2: seed_scores[s] == a single-seed combine on seed s (bit for bit; seed 0 == the
              legacy combine above), score == mean over seeds, tie_key == sum of the integer rank sums, members of
              other encoders shared; readout on fake multi-seed files: per-seed selectors <cfg>@s<seed> with the
              expected pass rates, vone_seed_range, no per-seed entries in the paired differences.
  4 rules     tie_low (lowest wins, None ties with the best), uniform60 indices (60 distinct, 0 and n-1 included),
              repo first-60 rule for 81 frames, video-id parsing; D-110 addendum 5: the 4-way choice {seed 0, 8-seed
              average} x {G-def, G-ens} (readout.choose_version) on 11 cases incl. ties (G-def first, then the average;
              4-decimal rounding; unavailable versions), version_selectors per seed layout.
  5 plan      (--plan) every sel / test / t2v clip resolved to an archive member (tar headers only, no extraction).
  6 readout   (--readout) readout.py on fake score files: constant score == random and oracle score (0 pass / 1 fail)
              == ideal per task, config choice, missing-score ties, D-113 main version, and every reproduction check
              against 007c / 007b / A1 / D-105 passing (sel, test, t2v). Addendum 5 end to end on multi-seed fake files:
              seed 0 wins (selector gens@s0) and is the formal G on test (main readout, versions table with three
              report-only rows, u60 in the same seed version, D-105 rows) and on t2v; seed 0 == average -> average;
              G-def == seed 0 -> G-def.
usage: PYTHONPATH=<RUNS_ROOT>/third_party/GeoPhys \
         python3 tools/exp007d/smoke_cpu.py --work <scratch dir> [--plan] [--readout]
"""
import argparse
import contextlib
import copy
import io
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OK = []


def ok(name, cond, detail=""):
    OK.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"  {detail}" if detail else ""), flush=True)


def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def synth_store(path, n, layers, atoms, P, meta_extra, rng):
    """a feature store in the repo's layout (extract.py docstring) filled from random trajectories."""
    from numpy.lib.format import open_memmap
    os.makedirs(path, exist_ok=True)
    L, T = len(layers), 60
    G = open_memmap(os.path.join(path, "gram.npy"), mode="w+", dtype=np.float32, shape=(n, L, len(atoms), T, T))
    for i in range(n):
        for li in range(L):
            for ai in range(len(atoms)):
                z = np.cumsum(rng.normal(size=(T, 8)), 0) + rng.normal(size=8)
                G[i, li, ai] = (z @ z.T).astype(np.float32)
    for v in ("raw", "l2", "spd"):
        sq = open_memmap(os.path.join(path, f"t2_{v}_sq.npy"), mode="w+", dtype=np.float32, shape=(n, L, P, T - 1))
        dt = open_memmap(os.path.join(path, f"t2_{v}_dot.npy"), mode="w+", dtype=np.float32, shape=(n, L, P, T - 2))
        sq[:] = rng.gamma(2.0, 1.0, size=sq.shape).astype(np.float32) + 0.01
        dt[:] = rng.normal(size=dt.shape).astype(np.float32)
        sq.flush(), dt.flush()
    np.save(os.path.join(path, "done.npy"), np.ones(n, bool))
    G.flush()
    json.dump(dict(meta_extra, layers=layers, atoms=atoms, P=P), open(os.path.join(path, "meta.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--readout", action="store_true")
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    os.environ["E7D_WORK"] = os.path.join(work, "node")
    os.environ["E7D_OUT"] = os.path.join(work, "scores")
    G = load_mod("geophys_score", os.path.join(HERE, "geophys_score.py"))
    rng = np.random.default_rng(7)

    # ---- 1 configs
    orig = json.load(open(G.config_file("gens")))
    nov3 = json.load(open(G.config_file("gens_nov3")))
    keep = [m for m in orig["members"] if m["backbone"] != "dinov3"]
    ok("configs: gens has 20 members, rank fusion", len(orig["members"]) == 20 and orig["fusion"] == "rank")
    ok("configs: gens_nov3 == gens minus its 7 DINOv3 members (order, fields, fusion)",
       nov3["members"] == keep and nov3["fusion"] == orig["fusion"] and len(keep) == 13)
    st = {c: G.config_stores(c) for c in ("gens", "gens_nov3")}
    ok("configs: gens_nov3 stores are a subset of gens stores with the same layers",
       all(st["gens"].get(k) == v for k, v in st["gens_nov3"].items()), json.dumps({c: {f"{b}:{p}": l for (b, p), l in v.items()} for c, v in st.items()}))
    g = G.geo("first60")
    ok("configs: gdef readout dinov3 block 18, gdef_nov3 dinov2 block 12 (repo READOUT)",
       g.B.READOUT["dinov3"] == "18" and g.B.READOUT["dinov2"] == "12")
    ok("configs: geophys import uses the work store root", g.E.STORES == os.path.join(work, "node", "stores", "first60"))

    # ---- synthetic manifest: 3 tasks x 16, one missing clip
    tasks = ["P1-sel-9001", "P2-sel-9002", "C3-sel-9003"]
    tasks.sort()
    vids, videos, index, missing = [], [], [], []
    for t in tasks:
        for k in range(G.K):
            vid = f"{t}__ctl{k}"
            if t == tasks[1] and k == 5:
                missing.append(vid)
                continue
            index.append({"scen": t, "cand": k, "vi": len(videos), "video_id": vid})
            videos.append(os.path.join(work, "node", "videos", "sel", t, vid + ".mp4"))
            vids.append(vid)
    man = {"split": "sel", "tasks": tasks, "videos": videos, "video_ids": vids, "index": index, "missing": missing,
           "expected": len(tasks) * G.K}
    G.wjson(G.manifest_path("sel"), man)

    # ---- 2 gdef: combine vs geophys.rate with the same signals
    sig = {}
    for vid, p in zip(vids, videos):
        r = rng.integers(0, 6, size=5).astype(float)           # coarse values -> ties inside a task
        sig[p] = None if rng.random() < 0.05 else {s: float(x) for s, x in zip(G.SIGNALS, r)}
    os.makedirs(os.path.join(work, "node", "cache", "first60"), exist_ok=True)
    with open(os.path.join(work, "node", "cache", "first60", "signals_sel_dinov3.jsonl"), "w") as f:
        for vid, p in zip(vids, videos):
            f.write(json.dumps({"video_id": vid, "path": p, "setting": "dinov3|18|direct|first60", "signals": sig[p]}) + "\n")
    rows = G.cmd_combine(argparse.Namespace(split="sel", config="gdef", frames="first60"))
    got = {r["video_id"]: r for r in rows}
    g.B.get_backbone = lambda name, device="cuda": object()
    g.S.video_signals = lambda ext, path, layer, prep, device: sig[path]
    worst = 0.0
    for t in tasks:
        ps = [videos[e["vi"]] for e in index if e["scen"] == t]
        es = [e for e in index if e["scen"] == t]
        for e, o in zip(es, g.A.rate(ps, backbone="dinov3", device="cpu")):
            r = got[e["video_id"]]["score"]
            worst = max(worst, 0.0 if (r is None and np.isnan(o["score"])) else abs(o["score"] - r))
    ok("gdef: combine rows == geophys.rate per task (exact, incl. ties and skipped videos)", worst == 0.0, f"max |diff| {worst}")
    ok("gdef: missing clip written as a no-score row", got[missing[0]]["missing"] and got[missing[0]]["score"] is None)
    ok("gdef: score file rows = tasks x 16", len(rows) == len(tasks) * G.K)

    # ---- 3 gens: combine vs geophys.pick on the same synthetic stores
    tag_api = "api" + hashlib.md5("\n".join(videos).encode()).hexdigest()[:12]
    for (b, p) in sorted(set(st["gens"]) | set(st["gens_nov3"])):
        atoms = ["flat", "mean", "cls"] if b in ("dinov2", "dinov3") else ["flat", "mean"]
        sp = os.path.join(g.root, f"{G.prefix('sel')}_{b}_{p}")
        synth_store(sp, len(videos), G.store_layers(b, p), atoms, 128,
                    {"videos": videos, "scenarios": tasks, "index": [{k: e[k] for k in ("scen", "cand", "vi")} for e in index]}, rng)
        os.symlink(sp, os.path.join(g.root, f"{tag_api}_{b}_{p}"))
    g.E.ensure_store = lambda *x, **k: None          # pick() would extract; the stores above stand in
    for cfg in ("gens", "gens_nov3"):
        rows = G.cmd_combine(argparse.Namespace(split="sel", config=cfg, frames="first60"))
        got = {r["video_id"]: r for r in rows}
        sets = [[videos[e["vi"]] for e in index if e["scen"] == t] for t in tasks]
        chosen = g.A.pick(sets, config=G.config_file(cfg, g), device="cpu")
        same = True
        for t, s, c in zip(tasks, sets, chosen):
            es = [e for e in index if e["scen"] == t]
            sc = np.array([got[e["video_id"]]["score"] for e in es], float)
            same &= int(np.argmin(sc)) == c
        ok(f"{cfg}: combine argmin == geophys.pick in every task (synthetic stores, a missing clip)", same, f"pick {chosen}")
        mem = [r["members"] for r in rows if not r["missing"]]
        ok(f"{cfg}: member values finite for every present clip", all(all(x is not None for x in m) for m in mem),
           f"{len(mem[0])} members")
        ok(f"{cfg}: missing clip has no score", got[missing[0]]["score"] is None)

    # ---- 3b VOneNet seeds (D-110 addendum 4)
    legacy = {cfg: {r["video_id"]: r for r in G.cmd_combine(argparse.Namespace(split="sel", config=cfg, frames="first60"))}
              for cfg in ("gens", "gens_nov3")}
    for sd in (1, 2):
        for p in ("direct", "hf"):
            if ("vonenet", p) in st["gens"]:
                synth_store(os.path.join(g.root, G.store_name("sel", "vonenet", p, sd)), len(videos), G.store_layers("vonenet", p),
                            ["flat", "mean"], 128, {"videos": videos, "scenarios": tasks,
                                                    "index": [{k: e[k] for k in ("scen", "cand", "vi")} for e in index]}, rng)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        G.cmd_jobs(argparse.Namespace(configs=["gens", "gens_nov3"], vone_seeds="0-2"))
    jl_ = buf.getvalue().split("\n")
    vl = [j for j in jl_ if "vonenet" in j]
    ok("seeds: jobs lists each VOneNet store once per seed, other stores once",
       len(vl) == 3 * sum(b == "vonenet" for b, _ in st["gens"]) and len(jl_) == len(set(jl_))
       and all(f"--vone_seed {sd}" in " ".join(vl) for sd in (0, 1, 2)), " | ".join(vl))
    for cfg in ("gens", "gens_nov3"):
        multi = {r["video_id"]: r for r in G.cmd_combine(argparse.Namespace(split="sel", config=cfg, frames="first60", vone_seeds="0-2"))}
        single = {sd: {r["video_id"]: r for r in G.cmd_combine(argparse.Namespace(split="sel", config=cfg, frames="first60",
                                                                                    vone_seeds=str(sd)))} for sd in (1, 2)}
        pres = [v for v, r in multi.items() if not r["missing"]]
        ok(f"seeds {cfg}: seed_scores[0] == the legacy single-seed combine (bit for bit)",
           all(multi[v]["seed_scores"]["0"] == legacy[cfg][v]["score"] for v in pres))
        ok(f"seeds {cfg}: seed_scores[s] == a combine on seed s alone (s = 1, 2; bit for bit)",
           all(multi[v]["seed_scores"][str(sd)] == single[sd][v]["score"] for v in pres for sd in (1, 2)))
        ok(f"seeds {cfg}: score == mean over seeds, tie_key == sum of round(15 S_s)",
           all(abs(multi[v]["score"] - np.mean([multi[v]["seed_scores"][str(sd)] for sd in (0, 1, 2)])) <= 1e-12
               and multi[v]["tie_key"] == sum(int(round(15 * multi[v]["seed_scores"][str(sd)])) for sd in (0, 1, 2)) for v in pres))
        cf = json.load(open(G.config_file(cfg)))
        nv = [j for j, m in enumerate(cf["members"]) if m["backbone"] != "vonenet"]
        ok(f"seeds {cfg}: non-VOneNet members identical across seeds, VOneNet members differ",
           all(multi[v]["members"][j] == single[sd][v]["members"][j] for v in pres for sd in (1, 2) for j in nv)
           and any(multi[v]["seed_scores"]["1"] != multi[v]["seed_scores"]["0"] for v in pres))
        ok(f"seeds {cfg}: missing clip has no score, vone_seeds recorded",
           multi[missing[0]]["score"] is None and all(multi[v]["vone_seeds"] == [0, 1, 2] for v in pres))
    G.cmd_combine(argparse.Namespace(split="sel", config="gens", frames="first60"))      # leave the legacy single-seed rows

    # ---- 4 rules
    RO = load_mod("e7d_readout", os.path.join(HERE, "readout.py"))
    S = [{"x": 0.3, "pass": 1}, {"x": 0.1, "pass": 0}, {"x": None, "pass": 1}, {"x": 0.1, "pass": 1}]
    ok("tie_low: lowest wins, ties kept, None ties with the best", RO.tie_low(S, "x") == [S[1], S[2], S[3]])
    ok("tie_low: all None -> whole subset", RO.tie_low([{"x": None}, {"x": None}], "x") == [{"x": None}, {"x": None}])
    ok("tie key: gdef round(score, 9); inf / NaN -> None", RO.gkey(1 / 3) == round(1 / 3, 9) and RO.gkey(float("inf")) is None
       and RO.gkey(float("nan")) is None)
    r1 = np.float32(3) / 15 + np.float32(7) / 15 + np.float32(5) / 15          # rank sums 15 = 15 in float32, any order
    r2 = np.float32(5) / 15 + np.float32(3) / 15 + np.float32(7) / 15
    zr = [np.float32(x) for x in rng.integers(0, 16, size=(2000, 20)) / np.float32(15)]
    exact = all(RO.gkey(float(np.sum(np.array(v, np.float32))), "gens") == int(round(float(np.sum(np.round(np.array(v) * 15)))))
                for v in zr)
    ok("tie key: gens = integer rank sum round(15 S), exact on 2,000 random float32 fusions of 20 ranks",
       exact and RO.gkey(float(r1), "gens") == RO.gkey(float(r2), "gens") == 15)
    idx = np.round(np.linspace(0, 80, 60)).astype(int)
    ok("uniform60: 60 distinct indices of 81, first 0 last 80", len(set(idx)) == 60 and idx[0] == 0 and idx[-1] == 80)
    first = list(range(81))[::81 // 60][:60]
    ok("repo rule on 81 frames: step 81 // 60 = 1 -> frames 0..59", first == list(range(60)))
    ok("video-id parsing", G.parse_vid("C3-test-0000__ctl12") == ("C3-test-0000", 12)
       and G.parse_vid("C3-test-0000__t2v2") == ("C3-test-0000", 2))
    # D-110 addendum 5: the 4-way choice
    order = RO.version_order("orig")
    ok("addendum 5: preference order G-def before G-ens, then the 8-seed average before seed 0 (both D-113 versions)",
       order == ["avg8/gdef", "seed0/gdef", "avg8/gens", "seed0/gens"]
       and RO.version_order("nov3") == ["avg8/gdef_nov3", "seed0/gdef_nov3", "avg8/gens_nov3", "seed0/gens_nov3"], json.dumps(order))

    def cv(gd, ga, g0):            # G-def is seed-invariant: its two versions carry the same b8
        return RO.choose_version({"avg8/gdef": gd, "seed0/gdef": gd, "avg8/gens": ga, "seed0/gens": g0}, order)
    cases = [((0.30, 0.35, 0.33), "avg8/gens"),            # average highest
             ((0.30, 0.33, 0.36), "seed0/gens"),           # seed 0 highest
             ((0.40, 0.35, 0.33), "avg8/gdef"),            # G-def highest
             ((0.35, 0.35, 0.30), "avg8/gdef"),            # G-def == G-ens average -> G-def
             ((0.35, 0.30, 0.35), "avg8/gdef"),            # G-def == G-ens seed 0 -> G-def
             ((0.30, 0.36, 0.36), "avg8/gens"),            # seed 0 == average > G-def -> average
             ((0.35, 0.35, 0.35), "avg8/gdef"),            # all equal -> G-def
             ((0.30, 0.35001, 0.35004), "avg8/gens"),      # equal at 4 decimals -> tie -> average
             ((0.30, 0.35001, 0.35006), "seed0/gens"),     # 0.3501 > 0.3500
             ((0.30, 0.35, None), "avg8/gens"),            # no seed-0 version (file without seed 0)
             ((0.30, None, 0.36), "seed0/gens")]           # no average (seed-0-only file)
    got = [cv(*x)[0] for x, _ in cases]
    ok("addendum 5: choose_version on 11 cases (highest b8 on 4 decimals; ties -> G-def, then average; unavailable skipped)",
       got == [w for _, w in cases], json.dumps(got))
    ok("addendum 5: tied_at_max lists every key at the max, in preference order",
       cv(0.35, 0.35, 0.35)[1] == order and cv(0.30, 0.36, 0.36)[1] == ["avg8/gens", "seed0/gens"]
       and cv(0.35, 0.30, 0.35)[1] == ["avg8/gdef", "seed0/gdef", "seed0/gens"])

    def vinfo(*ls):
        return {"path": "x", "vone_seeds": sorted({json.dumps(x) for x in ls})}
    ok("addendum 5: version_selectors (no VOneNet -> seed-invariant; seeds 0-7 -> c / c@s0; seed 0 only -> c, no average)",
       RO.version_selectors("gdef", vinfo(None)) == {"avg8": "gdef", "seed0": "gdef"}
       and RO.version_selectors("gens", vinfo(list(range(8)))) == {"avg8": "gens", "seed0": "gens@s0"}
       and RO.version_selectors("gens_u60", vinfo(list(range(8)))) == {"avg8": "gens_u60", "seed0": "gens_u60@s0"}
       and RO.version_selectors("gens", vinfo([0])) == {"avg8": None, "seed0": "gens"}
       and RO.version_selectors("gens", vinfo([1, 2])) == {"avg8": "gens", "seed0": None})

    # ---- 5 plan
    if a.plan:
        for sp_ in ("sel", "test", "t2v"):
            r = G.cmd_plan(argparse.Namespace(split=sp_))
            ok(f"plan {sp_}: every clip in an archive, 16 per task", r["missing"] == 0 and r["items_per_task"] == [16]
               and r["tasks_in_items"] == r["tasks"], json.dumps(r))

    # ---- 6 readout on fake scores
    if a.readout:
        sdir, odir = os.path.join(work, "fake_scores"), os.path.join(work, "readout")
        os.makedirs(sdir, exist_ok=True)
        os.makedirs(odir, exist_ok=True)
        stamp = "2026-10-16T00:00:00Z"

        def write(split, name, pools, fn):
            with open(os.path.join(sdir, f"scores_{split}_{name}.jsonl"), "w") as f:
                for C in pools.values():
                    for c in C:
                        f.write(json.dumps({"video_id": c["video_id"], "score": fn(c), "scored_at": stamp,
                                            "frames": "first60", "geophys": "fake"}) + "\n")

        def run(split):
            p = subprocess.run([sys.executable, os.path.join(HERE, "readout.py"), "--split", split, "--scores_dir", sdir,
                                "--out_dir", odir], capture_output=True, text=True)
            return p.returncode, (p.stdout + p.stderr)[-1500:]

        def tasks_rows(split):
            return [json.loads(l) for l in open(os.path.join(odir, f"selector_{split}_tasks.jsonl"))]
        _, pools_sel, _, _ = RO.ctl_pool("sel")
        r2 = np.random.default_rng(11)
        write("sel", "gdef", pools_sel, lambda c: 0.5)                                  # constant -> random
        write("sel", "gens", pools_sel, lambda c: 0.0 if c["pass"] else 1.0)            # oracle -> ideal
        write("sel", "gdef_nov3", pools_sel, lambda c: 1.0 if c["pass"] else 0.0)       # anti-oracle
        write("sel", "gens_nov3", pools_sel, lambda c: None if r2.random() < 0.03 else float(r2.integers(0, 5)))
        rc, out = run("sel")
        ok("readout sel: exit 0 (reproduction of 007c shared selectors exact)", rc == 0, out[-300:] if rc else "")
        if rc == 0:
            T = tasks_rows("sel")
            ok("readout sel: constant score == random per task", all(r[f"b{b}"]["gdef"] == r[f"b{b}"]["random"] for r in T for b in (4, 8, 16)))
            ok("readout sel: oracle score == ideal per task", all(r[f"b{b}"]["gens"] == r[f"b{b}"]["ideal"] for r in T for b in (4, 8, 16)))
            ch = json.load(open(os.path.join(odir, "config_choice.json")))
            ok("readout sel: config choice orig -> gens (b8 higher), nov3 -> gens_nov3 (vs anti-oracle)",
               ch["orig"]["chosen"] == "gens" and ch["nov3"]["chosen"] == "gens_nov3", json.dumps({v: ch[v]["b8"] for v in ("orig", "nov3")}))
            J = json.load(open(os.path.join(odir, "selector_sel.json")))
            ok("readout sel: missing-score count reported", J["g_scores"]["gens_nov3"]["no_score"] > 0,
               str(J["g_scores"]["gens_nov3"]["no_score"]))
            ok("readout sel (addendum 5): 4 version rows per D-113 version; seed-invariant fake files -> avg8/gens, selector "
               "gens; nov3 chooses on its own",
               list(ch["orig"]["versions"]) == RO.version_order("orig") and ch["orig"]["winner"]["key"] == "avg8/gens"
               and ch["orig"]["seed_version"] == "avg8" and ch["orig"]["selector"] == "gens"
               and ch["nov3"]["winner"]["key"] == "avg8/gens_nov3" and all(r["seed_invariant"] for r in ch["orig"]["versions"].values()),
               json.dumps({v: {k: r.get("b8") for k, r in ch[v]["versions"].items()} for v in ("orig", "nov3")}))
        # equal b8 -> G-def: identical score files for gdef and gens in a separate output dir
        sdir2, odir2 = os.path.join(work, "fake_scores_tie"), os.path.join(work, "readout_tie")
        os.makedirs(sdir2, exist_ok=True)
        for nm in ("gdef", "gens"):
            with open(os.path.join(sdir2, f"scores_sel_{nm}.jsonl"), "w") as f:
                f.write(open(os.path.join(sdir, "scores_sel_gens_nov3.jsonl")).read())
        p = subprocess.run([sys.executable, os.path.join(HERE, "readout.py"), "--split", "sel", "--scores_dir", sdir2,
                            "--out_dir", odir2], capture_output=True, text=True)
        ch2 = json.load(open(os.path.join(odir2, "config_choice.json"))) if p.returncode == 0 else {}
        ok("readout sel: equal b8 -> G-def", ch2.get("orig", {}).get("chosen") == "gdef" and "nov3" not in ch2,
           json.dumps(ch2.get("orig", {}).get("b8")))
        ok("readout sel (addendum 5): all 4 versions tied -> avg8/gdef, tied_at_max = all four",
           ch2.get("orig", {}).get("winner", {}).get("key") == "avg8/gdef" and ch2["orig"]["tied_at_max"] == RO.version_order("orig"))

        def write_seeds(path, pools, fns, seeds=(0, 1, 2)):
            with open(path, "w") as f:
                for C in pools.values():
                    for c in C:
                        ss = {str(sd): fns[sd](c) for sd in seeds}
                        f.write(json.dumps({"video_id": c["video_id"], "score": float(np.mean(list(ss.values()))), "tie_key": None,
                                            "seed_scores": ss, "vone_seeds": list(seeds), "scored_at": stamp, "frames": "first60",
                                            "geophys": "fake"}) + "\n")
        oracle, anti, const = (lambda c: 0.0 if c["pass"] else 1.0), (lambda c: 1.0 if c["pass"] else 0.0), (lambda c: 0.5)
        # D-110 addendum 4: multi-seed score files (seed 0 oracle, 1 constant, 2 anti-oracle; main score = their mean)
        sdir3, odir3 = os.path.join(work, "fake_scores_seeds"), os.path.join(work, "readout_seeds")
        os.makedirs(sdir3, exist_ok=True)
        for nm in ("gdef", "gdef_nov3", "gens_nov3"):
            with open(os.path.join(sdir3, f"scores_sel_{nm}.jsonl"), "w") as f:
                f.write(open(os.path.join(sdir, f"scores_sel_{nm}.jsonl")).read())
        with open(os.path.join(sdir3, "scores_sel_gens.jsonl"), "w") as f:
            for C in pools_sel.values():
                for c in C:
                    ss = {"0": 0.0 if c["pass"] else 1.0, "1": 0.5, "2": 1.0 if c["pass"] else 0.0}
                    f.write(json.dumps({"video_id": c["video_id"], "score": float(np.mean(list(ss.values()))), "tie_key": None,
                                        "seed_scores": ss, "vone_seeds": [0, 1, 2], "scored_at": stamp, "frames": "first60",
                                        "geophys": "fake"}) + "\n")
        p = subprocess.run([sys.executable, os.path.join(HERE, "readout.py"), "--split", "sel", "--scores_dir", sdir3,
                            "--out_dir", odir3], capture_output=True, text=True)
        ok("readout seeds: exit 0 (shared selectors still reproduce 007c exactly)", p.returncode == 0, (p.stdout + p.stderr)[-300:] if p.returncode else "")
        if p.returncode == 0:
            J = json.load(open(os.path.join(odir3, "selector_sel.json")))
            T = [json.loads(l) for l in open(os.path.join(odir3, "selector_sel_tasks.jsonl"))]
            vr = J["vone_seed_range"]["gens"]
            ok("readout seeds: per-seed selectors gens@s0 == ideal, gens@s1 == random per task",
               all(r[f"b{b}"]["gens@s0"] == r[f"b{b}"]["ideal"] and r[f"b{b}"]["gens@s1"] == r[f"b{b}"]["random"] for r in T for b in (4, 8, 16)))
            ok("readout seeds: vone_seed_range min / max over the per-seed pass rates, G = the averaged file score",
               vr["b8"]["max"] == J["variants"]["b8"]["selectors"]["gens@s0"]["mean"] and vr["b8"]["min"] == J["variants"]["b8"]["selectors"]["gens@s2"]["mean"]
               and vr["b8"]["G_averaged"] == J["variants"]["b8"]["selectors"]["gens"]["mean"] and "measure_minus_G_b8" in vr,
               json.dumps(vr["b8"]))
            pdf = J["variants"]["b8"]["paired_diff"]
            ok("readout seeds: only the seed-0 version (gens@s0) gets paired differences, seeds 1-2 none; G-def seed-invariant note",
               "measure-gens@s0" in pdf and "measure-gens" in pdf and not any(f"@s{sd}" in k for k in pdf for sd in (1, 2))
               and J["vone_seed_range"]["gdef"]["per_seed"] is None)
            ch3 = json.load(open(os.path.join(odir3, "config_choice.json")))
            ok("readout seeds (addendum 5): seed 0 (oracle) beats the average (constant) and G-def (constant) -> seed0/gens, "
               "chosen gens, selector gens@s0",
               ch3["orig"]["winner"]["key"] == "seed0/gens" and ch3["orig"]["chosen"] == "gens" and ch3["orig"]["selector"] == "gens@s0"
               and ch3["orig"]["versions"]["seed0/gens"]["b8"] == J["variants"]["b8"]["selectors"]["ideal"]["mean"]
               and ch3["orig"]["versions"]["avg8/gens"]["vone_seeds"] == [0, 1, 2]
               and not ch3["orig"]["versions"]["avg8/gens"]["seed_invariant"],
               json.dumps({k: r["b8"] for k, r in ch3["orig"]["versions"].items()}))
        # addendum 5 ties end to end: seed 0 == average -> average; G-def == seed 0 -> G-def
        for tag, gdef_fn, fns, want in (("seedtie", const, {0: oracle, 1: oracle, 2: oracle}, "avg8/gens"),
                                        ("gdeftie", oracle, {0: oracle, 1: const, 2: anti}, "avg8/gdef")):
            sd_, od_ = os.path.join(work, f"fake_scores_{tag}"), os.path.join(work, f"readout_{tag}")
            os.makedirs(sd_, exist_ok=True)
            with open(os.path.join(sd_, "scores_sel_gdef.jsonl"), "w") as f:
                for C in pools_sel.values():
                    for c in C:
                        f.write(json.dumps({"video_id": c["video_id"], "score": gdef_fn(c), "scored_at": stamp,
                                            "frames": "first60", "geophys": "fake"}) + "\n")
            write_seeds(os.path.join(sd_, "scores_sel_gens.jsonl"), pools_sel, fns)
            p = subprocess.run([sys.executable, os.path.join(HERE, "readout.py"), "--split", "sel", "--scores_dir", sd_,
                                "--out_dir", od_], capture_output=True, text=True)
            chx = json.load(open(os.path.join(od_, "config_choice.json"))) if p.returncode == 0 else {}
            ok(f"readout sel (addendum 5) {tag}: winner {want}", (chx.get("orig") or {}).get("winner", {}).get("key") == want
               and len(chx["orig"]["tied_at_max"]) >= 2, json.dumps({k: r.get("b8") for k, r in (chx.get("orig") or {}).get("versions", {}).items()})
               + " tied " + json.dumps((chx.get("orig") or {}).get("tied_at_max")) + ((p.stdout + p.stderr)[-300:] if p.returncode else ""))
        _, pools_t, _, _ = RO.ctl_pool("test")
        write("test", "gens", pools_t, lambda c: 0.0 if c["pass"] else 1.0)
        write("test", "gens_nov3", pools_t, lambda c: 0.5)
        write("test", "gens_u60", pools_t, lambda c: float(r2.random()))
        rc, out = run("test")
        ok("readout test: exit 0 (007b readout_wmr / A1 a1_ctl / D-105 selectors_mind reproduced exactly)", rc == 0, out[-300:] if rc else "")
        if rc == 0:
            T = tasks_rows("test")
            J = json.load(open(os.path.join(odir, "selector_test.json")))
            ok("readout test: oracle == ideal, constant == random per task",
               all(r[f"b{b}"]["gens"] == r[f"b{b}"]["ideal"] and r[f"b{b}"]["gens_nov3"] == r[f"b{b}"]["random"] for r in T for b in (4, 8, 16)))
            ok("readout test: D-113 auto main version = orig (complete, before 10-18)", J["main_readout"]["main_version"] == "orig"
               and J["main_readout"]["config"] == "gens", json.dumps(J["main_readout"]["measure-G_b8"]))
            ok("readout test: D-105 item-1 block on 240 tasks with measure-G under m-ind",
               J["d105_item1"]["n_tasks"] == 240 and "measure-gens" in J["d105_item1"]["variants"]["b8"]["paired_diff_mind"])
            ok("readout test: u60 selector and diffs present", "gens_u60" in J["selectors"]
               and "gens_u60-gens" in J["variants"]["b8"]["paired_diff"])
            ok("readout test: fail decomposition includes G", "gens" in J["variants"]["b8"]["fail_decomposition"])
        _, pools_v, _, _ = RO.t2v_pool()
        write("t2v", "gens", pools_v, lambda c: 0.0 if c["pass"] else 1.0)
        write("t2v", "gens_nov3", pools_v, lambda c: 0.5)
        rc, out = run("t2v")
        ok("readout t2v: exit 0 (A1 a1_t2v reproduced exactly)", rc == 0, out[-300:] if rc else "")
        if rc == 0:
            T = tasks_rows("t2v")
            ok("readout t2v: oracle == ideal, constant == random per task",
               all(r[f"b{b}"]["gens"] == r[f"b{b}"]["ideal"] and r[f"b{b}"]["gens_nov3"] == r[f"b{b}"]["random"] for r in T for b in (4, 8, 16)))
        # addendum 5 on test / t2v: the seed-0 winner of fake_scores_seeds is the formal G (config_choice.json in odir3)
        ch3 = json.load(open(os.path.join(odir3, "config_choice.json")))
        n3 = ch3["nov3"]["chosen"]
        seeds_fns = {0: oracle, 1: const, 2: anti}              # seed 0 oracle, average constant
        for nm, fn in (("gdef", const), (n3, const)):
            with open(os.path.join(sdir3, f"scores_test_{nm}.jsonl"), "w") as f:
                for C in pools_t.values():
                    for c in C:
                        f.write(json.dumps({"video_id": c["video_id"], "score": fn(c), "scored_at": stamp, "frames": "first60",
                                            "geophys": "fake"}) + "\n")
        write_seeds(os.path.join(sdir3, "scores_test_gens.jsonl"), pools_t, seeds_fns)
        write_seeds(os.path.join(sdir3, "scores_test_gens_u60.jsonl"), pools_t, {0: oracle, 1: oracle, 2: oracle})
        p = subprocess.run([sys.executable, os.path.join(HERE, "readout.py"), "--split", "test", "--scores_dir", sdir3,
                            "--out_dir", odir3], capture_output=True, text=True)
        ok("readout test (addendum 5): exit 0 with multi-seed files (reproduction checks exact)", p.returncode == 0,
           (p.stdout + p.stderr)[-300:] if p.returncode else "")
        if p.returncode == 0:
            T = [json.loads(l) for l in open(os.path.join(odir3, "selector_test_tasks.jsonl"))]
            J = json.load(open(os.path.join(odir3, "selector_test.json")))
            M, pdf, vt = J["main_readout"], J["variants"]["b8"]["paired_diff"], J["versions"]["orig"]["table"]
            ok("readout test (addendum 5): main readout G = seed0/gens (selector gens@s0), measure-G = measure-gens@s0",
               M["main_version"] == "orig" and M["config"] == "gens" and M["seed_version"] == "seed0" and M["selector"] == "gens@s0"
               and M["measure-G_b8"] == pdf["measure-gens@s0"] and "VOneNet seed 0" in M["G_is"], json.dumps(M["measure-G_b8"]))
            ok("readout test (addendum 5): gens@s0 == ideal, gens (average) == random, gdef == random per task",
               all(r[f"b{b}"]["gens@s0"] == r[f"b{b}"]["ideal"] and r[f"b{b}"]["gens"] == r[f"b{b}"]["random"]
                   and r[f"b{b}"]["gdef"] == r[f"b{b}"]["random"] for r in T for b in (4, 8, 16)))
            ok("readout test (addendum 5): versions table: 4 rows, only seed0/gens formal, 3 report-only rows with b8 and measure - G",
               list(vt) == RO.version_order("orig") and [k for k, e in vt.items() if e["formal"]] == ["seed0/gens"]
               and all(e["role"] == "report only" and e["available"] and "b8" in e and f"measure-{e['selector']}" in e["paired_diff_b8"]
                       for k, e in vt.items() if k != "seed0/gens")
               and vt["avg8/gdef"]["selector"] == vt["seed0/gdef"]["selector"] == "gdef" and vt["avg8/gens"]["selector"] == "gens"
               and vt["seed0/gens"]["sel_b8"] == ch3["orig"]["versions"]["seed0/gens"]["b8"]
               and J["versions"]["nov3"]["formal"]["config"] == n3, json.dumps({k: e.get("b8", {}).get("mean") for k, e in vt.items()}))
            ok("readout test (addendum 5): u60 in the winner's seed version (gens_u60@s0), G_u60 - G present (= 0 here)",
               M["u60"]["selector"] == "gens_u60@s0" and pdf["gens_u60@s0-gens@s0"]["mean"] == 0.0 and "gens_u60-gens" in pdf
               and "measure-gens_u60@s0" in pdf, json.dumps(M["u60"]))
            ok("readout test (addendum 5): D-105 rows and recovery for every version, seeds 1-2 only in vone_seed_range",
               all(f"measure-{s}" in J["d105_item1"]["variants"]["b8"]["paired_diff_mind"] for s in ("gdef", "gens", "gens@s0"))
               and "recovery_gens@s0" in J["variants"]["b8"] and not any(f"@s{sd}" in k for k in pdf for sd in (1, 2))
               and J["vone_seed_range"]["gens"]["b8"]["per_seed"]["0"] == J["variants"]["b8"]["selectors"]["gens@s0"]["mean"])
        write_seeds(os.path.join(sdir3, "scores_t2v_gens.jsonl"), pools_v, seeds_fns)
        with open(os.path.join(sdir3, f"scores_t2v_{n3}.jsonl"), "w") as f:
            for C in pools_v.values():
                for c in C:
                    f.write(json.dumps({"video_id": c["video_id"], "score": 0.5, "scored_at": stamp, "frames": "first60",
                                        "geophys": "fake"}) + "\n")
        p = subprocess.run([sys.executable, os.path.join(HERE, "readout.py"), "--split", "t2v", "--scores_dir", sdir3,
                            "--out_dir", odir3], capture_output=True, text=True)
        ok("readout t2v (addendum 5): exit 0 with a multi-seed file", p.returncode == 0, (p.stdout + p.stderr)[-300:] if p.returncode else "")
        if p.returncode == 0:
            T = [json.loads(l) for l in open(os.path.join(odir3, "selector_t2v_tasks.jsonl"))]
            J = json.load(open(os.path.join(odir3, "selector_t2v.json")))
            vt, pdf = J["versions"]["orig"]["table"], J["variants"]["b8"]["paired_diff"]
            ok("readout t2v (addendum 5): formal G gens@s0 (== ideal) with G-random / G-vlm397 / measure-G; average report only; "
               "G-def not scored on t2v",
               all(r[f"b{b}"]["gens@s0"] == r[f"b{b}"]["ideal"] for r in T for b in (4, 8, 16))
               and all(k in pdf for k in ("gens@s0-random", "gens@s0-vlm397", "measure-gens@s0", "measure-gens"))
               and vt["seed0/gens"]["formal"] and vt["avg8/gens"]["role"] == "report only"
               and not vt["avg8/gdef"]["available"] and not vt["seed0/gdef"]["available"])
    n_fail = sum(not c for _, c in OK)
    print(f"\n{len(OK) - n_fail}/{len(OK)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
