#!/usr/bin/env python3
"""N2 end-to-end cost frontier (D-276, post-hoc, zero GPU, read-only on all inputs).

Per split (EXP-052 test3 / EXP-032 test / EXP-034 test2) and per arm, per episode:
  generator calls, render GPU s, Blender-assets GPU s, measurement GPU s, gate GPU s, simulator wall s (in-process
  PyBullet), planner tokens, delivery latency, queue/wait split out.  Pass rates are READ from existing readouts
  (never recomputed).  Missing components are None and flagged; nothing is estimated or imputed (the only
  "expected value" is the T2V x8-of-16 pool in EXP-032, flagged).

Run:  python3 n2_cost_frontier.py        (writes n2_cost_frontier.json next to this file, atomically)
"""
import glob
import json
import os
import re
import sys
import tarfile
import time
from collections import Counter, defaultdict

REPO = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
RES = REPO + "/exp/results"
OUT_DIR = REPO + "/readouts/readouts"

BAD_TRAJ_LINES = Counter()


# --------------------------------------------------------------------------- helpers
def jload(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def jl(p):
    out = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    BAD_TRAJ_LINES[p] += 1
    return out


def pctl(sorted_v, q):
    if not sorted_v:
        return None
    k = (len(sorted_v) - 1) * q
    f = int(k)
    c = min(f + 1, len(sorted_v) - 1)
    return sorted_v[f] + (sorted_v[c] - sorted_v[f]) * (k - f)


def stats(vals):
    """mean / median / p90 over non-None values; n_missing counts None."""
    v = sorted(x for x in vals if x is not None)
    n_all = len(vals)
    if not v:
        return {"n": 0, "n_missing": n_all, "mean": None, "median": None, "p90": None, "sum": None}
    return {"n": len(v), "n_missing": n_all - len(v), "mean": round(sum(v) / len(v), 3),
            "median": round(pctl(v, 0.5), 3), "p90": round(pctl(v, 0.9), 3), "sum": round(sum(v), 2)}


def add(a, b):
    """None-propagating add (missing + x = missing)."""
    if a is None or b is None:
        return None
    return a + b


def atomic_write(path, text):
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- traj index
class Traj:
    """Per-episode tool-call aggregates from <run_dir>/traj/*.jsonl (all rows of that episode_id)."""

    def __init__(self, run_dir):
        self.run_dir = run_dir
        self.by_ep = defaultdict(lambda: {"wall": defaultdict(float), "n": Counter(), "resume": 0,
                                          "tokens_seen": False})
        for f in sorted(glob.glob(os.path.join(run_dir, "traj", "*.jsonl"))):
            with open(f) as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except Exception:
                        BAD_TRAJ_LINES[f] += 1
                        continue
                    e = self.by_ep[r.get("episode_id")]
                    t = r.get("tool")
                    if t == "t_sim" and (r.get("args") or {}).get("preview") == "render":
                        t = "t_sim_render"      # preview=render waits for the Blender job: wall is not simulator time
                    e["n"][t] += 1
                    w = r.get("wall_s")
                    if isinstance(w, (int, float)):
                        e["wall"][t] += w
                    rn = r.get("resume_n")
                    if isinstance(rn, int) and rn > e["resume"]:
                        e["resume"] = rn

    def get(self, ep_id):
        return self.by_ep.get(ep_id)


# --------------------------------------------------------------------------- episode metrics
def episode_row(run_dir, ep_id, traj, root_info=None):
    """One episode -> dict of components (None = not logged)."""
    d = os.path.join(run_dir, "episodes", ep_id)
    bill = jload(d + "/bill.json")
    st = jload(d + "/state.json")
    am = jload(d + "/agent_meta.json")
    row = {"episode_id": ep_id, "has_bill": bill is not None, "has_state": st is not None,
           "has_agent_meta": am is not None}
    task = (bill or st or {}).get("task_id")
    row["task_id"] = task
    # generator calls
    row["gen_calls"] = (bill or {}).get("calls_used", (st or {}).get("calls_used"))
    row["delivered"] = bool(bill and bill.get("final"))
    # GPU components: state.json is the full spend (incl. prefetched-but-unused assets collected at finish);
    # bill.json is the used-only caliber for assets.  render/measure/gate identical in both.
    g_state = (st or {}).get("gpu_s")
    g_bill = (bill or {}).get("gpu_s")
    g = g_state or g_bill
    row["gpu_render_s"] = g.get("render") if g else None
    row["gpu_assets_state_s"] = g_state.get("assets") if g_state else None
    row["gpu_assets_bill_s"] = g_bill.get("assets") if g_bill else None
    row["gpu_measure_s"] = g.get("measure") if g else None
    row["gpu_gate_s"] = g.get("gate") if g else None
    # planner tokens (agent's own LLM calls; shared root planning is in the prefix)
    u = (am or {}).get("usage")
    row["planner_prompt_tokens"] = u.get("prompt_tokens") if u else None
    row["planner_completion_tokens"] = u.get("completion_tokens") if u else None
    row["planner_calls"] = u.get("calls") if u else None
    row["planner_tokens_source"] = "agent_meta.usage" if u else None
    if not u and bill is not None and bill.get("turns") == 0:
        # logged fact: harness finished the episode (all targets met on the cached first clip) with 0 agent turns
        row["planner_prompt_tokens"] = row["planner_completion_tokens"] = row["planner_calls"] = 0
        row["planner_tokens_source"] = "bill.turns==0 (no LLM turn)"
    # latency
    row["latency_s"] = (bill or {}).get("wall_s")
    row["resume_n"] = max((am or {}).get("resume_n") or 0, (traj.get(ep_id) or {}).get("resume", 0) if traj else 0)
    # traj-derived
    t = traj.get(ep_id) if traj else None
    if t is not None:
        row["sim_wall_s"] = round(t["wall"].get("t_sim", 0.0), 3)
        row["n_sim_calls"] = t["n"].get("t_sim", 0)
        row["sim_render_preview_wall_s"] = round(t["wall"].get("t_sim_render", 0.0), 2)
        row["n_sim_render_preview"] = t["n"].get("t_sim_render", 0)
        n_r = t["n"].get("t_render", 0)
        n_mg = t["n"].get("t_measure", 0) + t["n"].get("t_gate", 0)
        tw_r = t["wall"].get("t_render", 0.0)
        tw_m = t["wall"].get("t_measure", 0.0)
        tw_g = t["wall"].get("t_gate", 0.0)
        tw_all = sum(t["wall"].values())
        row["tool_wall_render_s"] = round(tw_r, 2)
        row["tool_wall_measure_gate_s"] = round(tw_m + tw_g, 2)
        # render wall on the worker: sum of state.videos[*].wall_s of non-cached clips
        ww = None
        n_exec = 0
        if st and isinstance(st.get("videos"), dict):
            ww = sum(v.get("wall_s") or 0.0 for v in st["videos"].values() if not v.get("cached_first"))
            n_exec = sum(1 for v in st["videos"].values() if not v.get("cached_first"))
        row["worker_render_wall_s"] = None if ww is None else round(ww, 2)
        row["queue_wait_render_s"] = None if ww is None else round(tw_r - ww, 2)
        mg = add(row["gpu_measure_s"], row["gpu_gate_s"])
        row["queue_wait_measure_gate_s"] = None if mg is None else round(tw_m + tw_g - mg, 2)
        row["nontool_wall_s"] = None if row["latency_s"] is None else round(row["latency_s"] - tw_all, 2)
        # per-CALL waits (the sum is not additive when an agent submits renders in parallel, e.g. sim_only)
        # per executed (non-cached) clip: EXP-052 cached-first-clip episodes (0 agent turns) have no executed render -> None
        row["render_call_wait_mean_s"] = (None if (ww is None or n_exec == 0) else round((tw_r - ww) / n_exec, 2))
        row["measure_gate_call_wait_mean_s"] = (None if (mg is None or n_mg == 0) else round((tw_m + tw_g - mg) / n_mg, 2))
    else:
        for k in ("sim_wall_s", "n_sim_calls", "sim_render_preview_wall_s", "n_sim_render_preview",
                  "tool_wall_render_s", "tool_wall_measure_gate_s",
                  "worker_render_wall_s", "queue_wait_render_s", "queue_wait_measure_gate_s", "nontool_wall_s",
                  "render_call_wait_mean_s", "measure_gate_call_wait_mean_s"):
            row[k] = None
    return row


def root_sim_info(root_run_dir, root_traj, root_ep_id):
    """Shared root-planning prefix of one task: simulator wall (from traj) and episode wall (bill)."""
    bill = jload(os.path.join(root_run_dir, "episodes", root_ep_id, "bill.json")) if root_ep_id else None
    t = root_traj.get(root_ep_id) if (root_traj and root_ep_id) else None
    return {"root_episode_id": root_ep_id,
            "sim_wall_s": None if t is None else round(t["wall"].get("t_sim", 0.0), 3),
            "n_sim_calls": None if t is None else t["n"].get("t_sim", 0),
            "latency_s": None if bill is None else bill.get("wall_s")}


def orphan_cost(run_dir, canon_ids):
    """Episode dirs still sitting in <run>/episodes that are NOT the episode adopted for a task (abandoned / superseded
    attempts): recorded state.json GPU s.  Reported separately; never in arm totals."""
    tot = Counter()
    n = n_state = 0
    for d in glob.glob(os.path.join(run_dir, "episodes", "*")):
        if os.path.basename(d) in canon_ids:
            continue
        n += 1
        st = jload(d + "/state.json")
        if not st:
            continue
        n_state += 1
        for k, v in (st.get("gpu_s") or {}).items():
            tot[k] += v or 0.0
    return {"n_orphan_dirs": n, "n_with_state": n_state, "gpu_s_recorded": {k: round(v, 1) for k, v in tot.items()}}


def reclaim_waste(run_dir):
    """GPU s recorded in state.json of attempts moved aside after reclaim/rerun (reported separately, never in arm totals)."""
    tot = Counter()
    n = 0
    for pat in ("rerun_archive_*/*", "episodes_aside_*/*"):
        for d in glob.glob(os.path.join(run_dir, pat)):
            st = jload(d + "/state.json")
            if not st:
                continue
            n += 1
            for k, v in (st.get("gpu_s") or {}).items():
                tot[k] += v or 0.0
    return {"n_archived_attempts": n, "gpu_s_recorded": {k: round(v, 1) for k, v in tot.items()}}


# --------------------------------------------------------------------------- T2V pools
def parse_t2v_logs(tar_glob):
    """job_id -> render gpu_s list; video_id -> measure wall_s list, from <tar>:logs/{t2v_*,meas_*}.log."""
    render = defaultdict(list)
    meas = defaultdict(list)
    n_tar = 0
    for f in sorted(glob.glob(tar_glob)):
        n_tar += 1
        with tarfile.open(f) as t:
            for m in t.getmembers():
                if not (m.isfile() and m.name.startswith("logs/") and m.name.endswith(".log")):
                    continue
                base = os.path.basename(m.name)
                if base.startswith("t2v_"):
                    data = t.extractfile(m).read().decode("utf8", "ignore")
                    for js in re.findall(r'\{"job_id"[^{}]*\}', data):
                        try:
                            r = json.loads(js)
                            render[r["job_id"]].append(r["gpu_s"])
                        except Exception:
                            pass
                elif base.startswith("meas_"):
                    data = t.extractfile(m).read().decode("utf8", "ignore")
                    for vid, w in re.findall(r'\{"video_id": "([^"]+)", "wall_s": ([0-9.]+)', data):
                        meas[vid].append(float(w))
    return render, meas, n_tar


def t2v_task_rows(task_ids, clip_ids_by_task, render, meas, expected_k=None):
    """Per-task T2V x8 cost.  Exact sum over listed clips; if expected_k is given (EXP-032: 8 of 16 pool),
    cost = expected_k * mean(per-clip cost of that task's pool clips) -- an expectation over the random draw."""
    rows = []
    for t in task_ids:
        ids = clip_ids_by_task.get(t, [])
        r_vals = [render[i][0] for i in ids if i in render]
        m_vals = [meas[i][0] for i in ids if i in meas]
        row = {"task_id": t, "n_pool_clips": len(ids), "n_render_logged": len(r_vals), "n_measure_logged": len(m_vals)}
        if expected_k is None:
            row["gen_calls"] = len(ids)
            row["gpu_render_s"] = round(sum(r_vals), 2) if len(r_vals) == len(ids) and ids else None
            row["gpu_measure_s"] = round(sum(m_vals), 2) if len(m_vals) == len(ids) and ids else None
        else:
            row["gen_calls"] = expected_k
            row["gpu_render_s"] = round(expected_k * sum(r_vals) / len(r_vals), 2) if r_vals else None
            row["gpu_measure_s"] = round(expected_k * sum(m_vals) / len(m_vals), 2) if m_vals else None
        row["gpu_assets_state_s"] = 0.0     # T2V has no control video
        row["gpu_assets_bill_s"] = 0.0
        row["gpu_gate_s"] = None            # gate ran as a batch vLLM stage: no per-clip timing logged
        row["sim_wall_s"] = 0.0
        row["planner_prompt_tokens"] = 0
        row["planner_completion_tokens"] = 0
        row["planner_calls"] = 0
        row["latency_s"] = None             # batch pipeline, no delivery latency logged
        derived(row)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- arm summary
METRICS = ["gen_calls", "gpu_render_s", "gpu_assets_state_s", "gpu_assets_bill_s", "gpu_measure_s", "gpu_gate_s",
           "sim_wall_s", "n_sim_render_preview", "sim_render_preview_wall_s",
           "planner_prompt_tokens", "planner_completion_tokens", "latency_s",
           "render_call_wait_mean_s", "measure_gate_call_wait_mean_s"]


def derived(row):
    """Totals that need several components (None if any part missing)."""
    r = row
    r["planner_tokens_total"] = add(r.get("planner_prompt_tokens"), r.get("planner_completion_tokens"))
    # effective GPU = render + assets(state) + measure + gate ; gate-free variant reported too (T2V gate missing)
    g4 = [r.get(k) for k in ("gpu_render_s", "gpu_assets_state_s", "gpu_measure_s", "gpu_gate_s")]
    r["gpu_total_state_s"] = None if any(x is None for x in g4) else round(sum(g4), 2)
    g3 = [r.get(k) for k in ("gpu_render_s", "gpu_assets_state_s", "gpu_measure_s")]
    r["gpu_total_excl_gate_s"] = None if any(x is None for x in g3) else round(sum(g3), 2)
    return row


METRICS += ["planner_tokens_total", "gpu_total_state_s", "gpu_total_excl_gate_s"]


def summarize(rows, resume_key="resume_n"):
    s = {"n_episodes": len(rows)}
    s["components"] = {m: stats([r.get(m) for r in rows]) for m in METRICS}
    rn = [r.get(resume_key) for r in rows if r.get(resume_key) is not None]
    s["n_resumed_episodes"] = sum(1 for x in rn if x and x > 0) if rn else None
    clean = [r for r in rows if not r.get(resume_key)]
    s["latency_s_clean_no_resume"] = stats([r.get("latency_s") for r in clean]) if rn else None
    s["n_not_delivered"] = sum(1 for r in rows if r.get("delivered") is False)
    return s


def with_prefix(rows, prefix_by_task):
    """Add shared-prefix cost (root planning [+ cached first clip]) to each row -> *_incl keys."""
    out = []
    for r in rows:
        p = prefix_by_task.get(r["task_id"], {})
        x = dict(r)
        x["gpu_render_incl_s"] = add(r.get("gpu_render_s"), p.get("cache_gpu_render_s", 0.0))
        x["gpu_assets_state_incl_s"] = add(r.get("gpu_assets_state_s"), p.get("cache_gpu_assets_s", 0.0))
        cm = 0.0 if r.get("_skip_cache_measure") else p.get("cache_gpu_measure_s", 0.0)
        x["gpu_measure_incl_s"] = add(r.get("gpu_measure_s"), cm)
        x["gpu_gate_incl_s"] = add(r.get("gpu_gate_s"), p.get("cache_gpu_gate_s", 0.0))
        x["sim_wall_incl_s"] = add(r.get("sim_wall_s"), p.get("root_sim_wall_s", 0.0))
        pt = p.get("root_tokens")            # None when root-planner tokens are not logged
        x["planner_tokens_incl"] = add(r.get("planner_tokens_total"), pt)
        lat = r.get("latency_s")
        for k in ("root_latency_s", "cache_latency_s"):
            lat = add(lat, p.get(k, 0.0))
        x["latency_incl_s"] = lat
        g = [x["gpu_render_incl_s"], x["gpu_assets_state_incl_s"], x["gpu_measure_incl_s"], x["gpu_gate_incl_s"]]
        x["gpu_total_incl_s"] = None if any(v is None for v in g) else round(sum(g), 2)
        g3 = g[:3]
        x["gpu_total_incl_excl_gate_s"] = None if any(v is None for v in g3) else round(sum(g3), 2)
        out.append(x)
    return out


INCL_METRICS = ["gpu_render_incl_s", "gpu_assets_state_incl_s", "gpu_measure_incl_s", "gpu_gate_incl_s",
                "gpu_total_incl_s", "gpu_total_incl_excl_gate_s", "sim_wall_incl_s", "planner_tokens_incl", "latency_incl_s"]


def summarize_incl(rows):
    return {m: stats([r.get(m) for r in rows]) for m in INCL_METRICS}


# --------------------------------------------------------------------------- splits
def build_052():
    S = {"split": "EXP-052 test3", "n_tasks": 300}
    run = CK + "/EXP-052/test3_r1"
    cache_run = CK + "/EXP-052/test3_r1-cache"
    roots_run = CK + "/EXP-052/test3_r1-roots"
    ro = jload(RES + "/EXP-052/readout_052.json")
    sec = jload(RES + "/EXP-052/readout_052_secondary.json")
    S["sources"] = {
        "episodes": run + "/episodes  (canonical episode per (task,arm) = last status line in "
                    "EXP-052/test3/test3_r1.out whose episode dir exists; cross-checked with readout_052.json picks)",
        "traj": run + "/traj", "root_planner": roots_run, "first_clip_cache": cache_run,
        "t2v_logs": CK + "/EXP-052/t2v/t2v_*_out.tar:logs/{t2v_*,meas_*}.log",
        "offline_measure_sim_only_pool": CK + "/EXP-052/offline/meas_m014_*.jsonl + offline_items_sim8.jsonl",
        "pass_rate_m014": RES + "/EXP-052/readout_052.json  (pass_rates)",
        "pass_rate_m_alt_v2_m_ind": RES + "/EXP-052/readout_052_secondary.json  (instruments)"}
    tasks = list(ro["per_task_pass"]["order"])
    assert len(tasks) == 300
    # canonical episodes
    last = {}
    out_path = CK + "/EXP-052/test3/test3_r1.out"
    with open(out_path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "episode_id" in r and "arm" in r:
                if os.path.isdir(os.path.join(run, "episodes", r["episode_id"])):
                    last[(r["task_id"], r["arm"])] = r["episode_id"]
    mism = 0
    for t, p in ro["picks"].items():
        for arm, key in (("alocked", "alocked"), ("simonly", "simonly")):
            vid = p.get(key)
            if vid:
                ep = re.sub(r"-v\d+$", "", vid)
                if last.get((t, arm)) != ep:
                    mism += 1
    S["picks_vs_out_episode_mismatch"] = mism
    traj = Traj(run)
    cache_traj = Traj(cache_run)
    roots_traj = Traj(roots_run)
    rows = {"A_locked": [], "sim_only": []}
    prefix = {}
    canon_arm, canon_cache, canon_root = set(), set(), set()
    miss_ep = {"A_locked": [], "sim_only": []}
    for t in tasks:
        for arm, nm in (("alocked", "A_locked"), ("simonly", "sim_only")):
            ep = last.get((t, arm))
            if ep is None:
                miss_ep[nm].append(t)
                continue
            r = derived(episode_row(run, ep, traj))
            rows[nm].append(r)
            canon_arm.add(ep)
            am = jload(os.path.join(run, "episodes", ep, "agent_meta.json")) or {}
            if t not in prefix:
                root_ep = am.get("root_planner_episode")
                cache_ep = am.get("first_cache_episode")
                canon_root.add(root_ep)
                canon_cache.add(cache_ep)
                ri = root_sim_info(roots_run, roots_traj, root_ep)
                cb = jload(os.path.join(cache_run, "episodes", cache_ep, "bill.json")) if cache_ep else None
                cg = (cb or {}).get("gpu_s") or {}
                cs = jload(os.path.join(cache_run, "episodes", cache_ep, "state.json")) if cache_ep else None
                csg = (cs or {}).get("gpu_s") or cg
                prefix[t] = {"root_episode_id": root_ep, "cache_episode_id": cache_ep,
                             "root_sim_wall_s": ri["sim_wall_s"], "root_latency_s": ri["latency_s"],
                             "root_tokens": None,     # root-planner usage not logged in EXP-052 (roots/*.json, traj planner_turn have no usage)
                             "cache_gpu_render_s": csg.get("render") if cb else None,
                             "cache_gpu_assets_s": csg.get("assets") if cb else None,
                             "cache_gpu_measure_s": csg.get("measure") if cb else None,
                             "cache_gpu_gate_s": csg.get("gate") if cb else None,
                             "cache_latency_s": (cb or {}).get("wall_s")}
    # T2V x8 (exact: clips t2v1..t2v8)
    render, meas, ntar = parse_t2v_logs(CK + "/EXP-052/t2v/t2v_*_out.tar")
    clips = defaultdict(list)
    for f in sorted(glob.glob(CK + "/EXP-052/t2v/t2v_*_jobs.jsonl")):
        for r in jl(f):
            if r["job_id"] not in clips[r["task_id"]]:
                clips[r["task_id"]].append(r["job_id"])
    t2v_rows = t2v_task_rows(tasks, clips, render, meas)
    S["t2v_log_tars"] = ntar
    # S_best8_m: sim_only agent compute + offline m0.1.4 measurement of the whole pool
    off = {}
    for f in sorted(glob.glob(CK + "/EXP-052/offline/meas_m014_*.jsonl")):
        for r in jl(f):
            off.setdefault(r["video_id"], r.get("wall_s"))
    pool = defaultdict(list)
    for r in jl(CK + "/EXP-052/offline_items_sim8.jsonl"):
        m = re.match(r"^(.*)-sim_only-[0-9a-f]+-v\d+$", r["video_id"])
        if m:
            pool[m.group(1)].append(r["video_id"])
    s8_rows = []
    sim_by_task = {r["task_id"]: r for r in rows["sim_only"]}
    for t in tasks:
        base = sim_by_task.get(t)
        if base is None:
            continue
        x = dict(base)
        vids = pool.get(t, [])
        ws = [off.get(v) for v in vids]
        x["gpu_measure_s"] = round(sum(ws), 2) if vids and all(w is not None for w in ws) else None
        x["gpu_gate_s"] = None      # offline g0.1 ran on the whole pool as a batch stage, no per-clip timing -> missing (not sim_only's 1-clip gate)
        x["offline_pool_clips"] = len(vids)
        x["_skip_cache_measure"] = True    # offline run already re-measures the cached first clip
        x["latency_s"] = None   # offline selection: no delivery latency logged
        x["resume_n"] = base.get("resume_n")
        x["derived_from"] = "sim_only episode + offline m0.1.4 wall_s of its whole pool (measurement replaces sim_only's own delivered-clip measure)"
        derived(x)
        s8_rows.append(x)
    # pass rates
    pr14 = ro["pass_rates"]
    mal = sec["instruments"]["m-alt-v2"]["pass_rate"]
    mind = sec["instruments"]["m-ind-v1.1"]["pass_rate"]
    mal_n = sec["instruments"]["m-alt-v2"]["scope_tasks"]
    mind_n = sec["instruments"]["m-ind-v1.1"]["scope_tasks"]
    P = lambda a, b, c: {"m0.1.4": a, "m-alt-v2": b, "m-ind-v1.1": c}
    arms = {
        "A_locked (agent, b8)": {"rows": rows["A_locked"], "prefix": True,
                                 "pass": P(pr14["A_locked"], mal["A_locked"], mind["A_locked"])},
        "sim_only (agent, b8)": {"rows": rows["sim_only"], "prefix": True,
                                 "pass": P(pr14["sim_only"], mal["sim_only"], mind["sim_only"])},
        "S_best8_m (sim_only pool, m0.1.4 pick, offline)": {"rows": s8_rows, "prefix": True,
                                 "pass": P(pr14["S_best8_m"], mal["S_best8_m"], mind["S_best8_m"])},
        "T2V x8 + measure selector": {"rows": t2v_rows, "prefix": False,
                                 "pass": P(pr14["T2V_x8_measure"], mal["T2V_measure"], mind["T2V_measure"])},
    }
    S["pass_rate_scopes"] = {"m0.1.4": 300, "m-alt-v2": mal_n, "m-ind-v1.1": mind_n}
    S["extra_pass_rates"] = {"T2V_x8_vlm (m0.1.4)": pr14["T2V_x8_vlm"],
                             "note": "T2V x8 + VLM pick shares the T2V render cost; VLM tokens are not logged in vlm_scores.jsonl -> cost row omitted"}
    S["missing_episodes"] = miss_ep
    S["reclaim_waste"] = reclaim_waste(run)
    S["orphan_attempts"] = {"arm episodes (test3_r1)": orphan_cost(run, canon_arm),
                            "first-clip cache episodes": orphan_cost(cache_run, canon_cache),
                            "root-planner episodes": orphan_cost(roots_run, canon_root)}
    S["mind_lost_note"] = "EXP-052 uses m-alt-v2 (300 tasks); readout reports missing clip ids per arm = 0 (readout_052_secondary.json missing_clip_ids)"
    return S, arms, prefix


def build_032():
    S = {"split": "EXP-032 test", "n_tasks": 300}
    ro = jload(RES + "/EXP-032/main/readout.json")
    msum = jload(RES + "/EXP-032/mind_006c_v2/summary_b16_b4_b8_vlm_b8.json")
    mind = msum["rule3_per_arm"]
    lost_map = msum["rule_c_drop_lost"]["lost_tasks"]
    bp32 = jload(RES + "/EXP-032/both_pass/readout.json")["rows"]
    bp_lost = {"sim_only": bp32["Simulation-only"]["missing_clips"],
               "measure_seq": bp32["w/ control edits (measure_seq)"]["missing_clips"],
               "vlm_video": bp32["Video-VLM, with control edits"]["missing_clips"]}
    S["sources"] = {
        "episodes": "scores.jsonl episode_id per task in each run dir "
                    "(A-locked: CK/EXP-032/e32-test-restricted-b{4,8,16}, e32-test-restricted_vlm_video-b8; "
                    "free/sim_only/vlm_video: CK/EXP-002/test-*)",
        "root_planner": CK + "/EXP-002/test-roots (episodes+traj), tokens CK/EXP-002/test/roots.meta.jsonl",
        "t2v_logs": CK + "/EXP-002/test/t2v/t2v_*_out.tar:logs/{t2v_*,meas_*}.log (k=16 pool per task)",
        "pass_rate_m014": RES + "/EXP-032/main/readout.json (arms[].rate, compare[].rate_b)",
        "pass_rate_m_ind": RES + "/EXP-032/mind_006c_v2/summary_b16_b4_b8_vlm_b8.json (rule3_per_arm; 240 single-event tasks)"}
    # shared root planning
    roots_run = CK + "/EXP-002/test-roots"
    roots_traj = Traj(roots_run)
    root_meta = {}
    for r in jl(CK + "/EXP-002/test/roots.meta.jsonl"):
        if "task_id" in r:                   # last line of the file is a {'episodes','errors'} summary
            root_meta[r["task_id"]] = r      # last record per task
    S["root_meta_lines"] = sum(1 for _ in open(CK + "/EXP-002/test/roots.meta.jsonl"))
    runs = {
        "A_locked b4": (CK + "/EXP-032/e32-test-restricted-b4", "b4", "A-locked-b4"),
        "A_locked b8": (CK + "/EXP-032/e32-test-restricted-b8", "b8", "A-locked-b8"),
        "A_locked b16": (CK + "/EXP-032/e32-test-restricted-b16", "b16", "A-locked-b16"),
        "vlm_video-locked b8": (CK + "/EXP-032/e32-test-restricted_vlm_video-b8", "vlm_b8", "vlm-locked-vlm_b8"),
        "A_locked b8 rep off1000": (CK + "/EXP-032/e32-test-restricted-b8-off1000", "b8_off1000", None),
        "A_locked b8 rep off2000": (CK + "/EXP-032/e32-test-restricted-b8-off2000", "b8_off2000", None),
        "free (measure_seq) b4": (CK + "/EXP-002/test-measure_seq-b4", "free_b4", "measure_seq-b4"),
        "free (measure_seq) b8": (CK + "/EXP-002/test-measure_seq", "free_b8", "measure_seq"),
        "free (measure_seq) b16": (CK + "/EXP-002/test-measure_seq-b16", "free_b16", "measure_seq-b16"),
        "sim_only (b8)": (CK + "/EXP-002/test-sim_only", "sim_only", "sim_only"),
        "vlm_video (free, b8)": (CK + "/EXP-002/test-vlm_video", "vlm_video", "vlm_video"),
    }
    arms = {}
    prefix = {}
    tasks = None
    dup = {}
    orph32 = {}
    for name, (rd, key, mk) in runs.items():
        sc = jl(rd + "/scores.jsonl")
        by_task = {}
        for r in sc:
            by_task[r["task_id"]] = r      # last row wins; dup counted
        dup[name] = len(sc) - len(by_task)
        if tasks is None:
            tasks = sorted(by_task)
        traj = Traj(rd)
        rws = []
        for t in tasks:
            if t not in by_task:
                continue
            ep = by_task[t]["episode_id"]
            r = derived(episode_row(rd, ep, traj))
            rws.append(r)
            if t not in prefix:
                am = jload(os.path.join(rd, "episodes", ep, "agent_meta.json")) or {}
                root_ep = am.get("root_program")
                ri = root_sim_info(roots_run, roots_traj, root_ep)
                u = (root_meta.get(t) or {}).get("usage")
                prefix[t] = {"root_episode_id": root_ep, "root_sim_wall_s": ri["sim_wall_s"],
                             "root_latency_s": (root_meta.get(t) or {}).get("wall_s", ri["latency_s"]),
                             "root_tokens": (u["prompt_tokens"] + u["completion_tokens"]) if u else None}
        pr = ro["arms"][key]["rate"]
        mi = mind.get(mk) if mk else None
        lost = (len(lost_map[mk]) if mk in lost_map else bp_lost.get(mk)) if mk else None
        arms[name] = {"rows": rws, "prefix": True,
                      "pass": {"m0.1.4": pr, "m-alt-v2": None,
                               "m-ind-v1.1": mi["pass_mind"] if mi else None},
                      "m014_on_240_single_event": mi["pass_m014"] if mi else None,
                      "mind_lost_clips_counted_as_fail": lost}
        orph32[name] = orphan_cost(rd, {r["episode_id"] for r in rws})
    S["dup_score_rows"] = dup
    S["orphan_attempts"] = orph32
    # T2V x8 expected from the 16-clip pool
    render, meas, ntar = parse_t2v_logs(CK + "/EXP-002/test/t2v/t2v_*_out.tar")
    clips = defaultdict(list)
    for f in sorted(glob.glob(CK + "/EXP-002/test/t2v/t2v_*_jobs.jsonl")):
        for r in jl(f):
            if r["job_id"] not in clips[r["task_id"]]:
                clips[r["task_id"]].append(r["job_id"])
    S["t2v_log_tars"] = ntar
    cmp_ = {c["b"]: c for c in ro["compare"]}
    for b, k in ((4, "b4"), (8, "b8"), (16, "b16")):
        c = cmp_.get("t2v_measure@" + k)
        rws = t2v_task_rows(tasks, clips, render, meas, expected_k=b if b != 16 else None)
        if b == 16:
            pass
        for r in rws:
            r["note"] = "expected cost of a random draw of %d from the 16-clip pool" % b if b != 16 else "all 16 pool clips"
        arms["T2V x%d + measure selector" % b] = {
            "rows": rws, "prefix": False,
            "pass": {"m0.1.4": c["rate_b"] if c else None, "m-alt-v2": None, "m-ind-v1.1": None},
            "expected_value_flag": b != 16}
    S["pass_rate_scopes"] = {"m0.1.4": 300, "m-alt-v2": None, "m-ind-v1.1": 240}
    S["reclaim_waste"] = {n: reclaim_waste(runs[n][0]) for n in runs if "rep off" not in n}
    return S, arms, prefix


def build_034():
    S = {"split": "EXP-034 test2", "n_tasks": 150}
    at = jl(RES + "/EXP-034/arm_table_v2.jsonl")
    ep_by = defaultdict(dict)
    for r in at:
        ep_by[r["arm"]][r["task_id"]] = r["episode_id"]
    tasks = sorted(ep_by["restricted"])
    sm = jload(RES + "/EXP-034/arm_table_summary.json")
    bp = jload(RES + "/EXP-034/both_pass/readout.json")["rows"]
    rp = jload(RES + "/EXP-034/replan_test2/readout.json")
    tv = jload(RES + "/EXP-034/t2v_test2_readout.json")
    S["sources"] = {
        "episodes": "arm_table_v2.jsonl episode_id per (arm,task); runs CK/EXP-034/e34-test2-{restricted,restricted_vlm_video,measure_seq,sim_only}-b8, e34b-test2-replan_stop-b8",
        "root_planner": CK + "/EXP-034/e34-roots (episodes+traj), tokens CK/EXP-034/roots.meta.jsonl",
        "t2v_logs": CK + "/EXP-034/t2v/t2v_*_out.tar:logs/{t2v_*,meas_*}.log (8 clips per task)",
        "pass_rate_m014": RES + "/EXP-034/arm_table_summary.json; replan_test2/readout.json; t2v_test2_readout.json",
        "pass_rate_m_ind": RES + "/EXP-034/both_pass/readout.json (rows) and replan_test2/readout.json (m_ind; A-locked 77/120 after 10-26 re-render)"}
    roots_run = CK + "/EXP-034/e34-roots"
    roots_traj = Traj(roots_run)
    root_meta = {}
    for r in jl(CK + "/EXP-034/roots.meta.jsonl"):
        if "task_id" in r:
            root_meta[r["task_id"]] = r
    runs = {
        "A_locked (b8)": ("restricted", CK + "/EXP-034/e34-test2-restricted-b8", "restricted", None),
        "vlm_video-locked (b8)": ("restricted_vlm_video", CK + "/EXP-034/e34-test2-restricted_vlm_video-b8", "restricted_vlm_video", "Video-VLM (locked)"),
        "free (measure_seq) b8": ("measure_seq", CK + "/EXP-034/e34-test2-measure_seq-b8", "measure_seq", "w/ control edits (measure_seq)"),
        "sim_only (b8)": ("sim_only", CK + "/EXP-034/e34-test2-sim_only-b8", "sim_only", "Simulation-only"),
    }
    arms = {}
    prefix = {}
    orph34 = {}
    for name, (armkey, rd, sk, bk) in runs.items():
        traj = Traj(rd)
        rws = []
        for t in tasks:
            ep = ep_by[armkey].get(t)
            if ep is None:
                continue
            r = derived(episode_row(rd, ep, traj))
            rws.append(r)
            if t not in prefix:
                am = jload(os.path.join(rd, "episodes", ep, "agent_meta.json")) or {}
                root_ep = am.get("root_program") or am.get("root_planner_episode")
                ri = root_sim_info(roots_run, roots_traj, root_ep)
                u = (root_meta.get(t) or {}).get("usage")
                prefix[t] = {"root_episode_id": root_ep, "root_sim_wall_s": ri["sim_wall_s"],
                             "root_latency_s": (root_meta.get(t) or {}).get("wall_s", ri["latency_s"]),
                             "root_tokens": (u["prompt_tokens"] + u["completion_tokens"]) if u else None}
        p14 = sm[sk]["pass"] / sm[sk]["tasks"]
        if armkey == "restricted":
            mind_rate = rp["m_ind"]["pass_rate"]["A_locked"]
            lost = 0          # the 8 never-synced clips were re-rendered (sha-identical) and re-measured 10-26 (D-237 add. 6)
        else:
            mind_rate = bp[bk]["mind"] if bk else None
            lost = bp[bk]["missing_clips"] if bk else None     # 10-23 both_pass: lost clips count as not passed
        arms[name] = {"rows": rws, "prefix": True,
                      "pass": {"m0.1.4": round(p14, 4), "m-alt-v2": None, "m-ind-v1.1": mind_rate},
                      "mind_lost_clips_counted_as_fail": lost}
        orph34[name] = orphan_cost(rd, {r["episode_id"] for r in rws})
    # replan_stop (034b): GPU components from bill/state, sim wall from the plan dir; tokens + latency not verifiable
    rd = CK + "/EXP-034/e34b-test2-replan_stop-b8"
    plan_rd = rd + "-plan"
    traj = Traj(rd)
    ptraj = Traj(plan_rd)
    rws = []
    for t in tasks:
        r = derived(episode_row(rd, t + "-replan_stop", traj))
        # planners of this task live in the plan dir as <task>-ctl_planner-p*a*
        pw, pn = 0.0, 0
        for k, v in ptraj.by_ep.items():
            if k and k.startswith(t + "-ctl_planner-"):
                pw += v["wall"].get("t_sim", 0.0)
                pn += v["n"].get("t_sim", 0)
        r["sim_wall_s"] = round(pw + (r["sim_wall_s"] or 0.0), 3)
        r["n_sim_calls"] = pn + (r["n_sim_calls"] or 0)
        r["latency_s"] = None            # bill.wall_s of replan episodes does not cover the plan-dir planners: not comparable
        r["planner_prompt_tokens"] = None
        r["planner_completion_tokens"] = None
        r["planner_tokens_total"] = None
        r["nontool_wall_s"] = None
        rws.append(derived(r))
    arms["replan_stop (034b, b8)"] = {
        "rows": rws, "prefix": True,
        "pass": {"m0.1.4": rp["pass_rate"]["replan_stop"], "m-alt-v2": None,
                 "m-ind-v1.1": rp["m_ind"]["pass_rate"]["replan_stop"]},
        "mind_lost_clips_counted_as_fail": 0,     # all 120 clips re-rendered sha-identical (replan_test2/readout.json m_ind.replan_stop_items)
        "note": "planner tokens not logged for the per-render planners (plan dir has no agent_meta); latency not verified"}
    # T2V
    render, meas, ntar = parse_t2v_logs(CK + "/EXP-034/t2v/t2v_*_out.tar")
    clips = defaultdict(list)
    for r in jl(RES + "/EXP-034/t2v_test2_clips.jsonl"):
        if r["video_id"] not in clips[r["task_id"]]:
            clips[r["task_id"]].append(r["video_id"])
    S["t2v_log_tars"] = ntar
    rws = t2v_task_rows(tasks, clips, render, meas)
    arms["T2V x8 + measure selector"] = {
        "rows": rws, "prefix": False,
        "pass": {"m0.1.4": tv["variants"]["b8"]["selectors"]["measure"]["mean"], "m-alt-v2": None, "m-ind-v1.1": None}}
    S["pass_rate_scopes"] = {"m0.1.4": 150, "m-alt-v2": None, "m-ind-v1.1": 120}
    S["reclaim_waste"] = {n: reclaim_waste(runs[n][1]) for n in runs}
    S["orphan_attempts"] = orph34
    return S, arms, prefix


# --------------------------------------------------------------------------- markdown
def fm(s, d=0):
    if s is None or s.get("n", 0) == 0:
        return "缺"
    f = "%.{0}f".format(d)
    t = (f % s["mean"]) + " (" + (f % s["median"]) + "/" + (f % s["p90"]) + ")"
    if s["n_missing"]:
        t += " n=%d" % s["n"]
    return t


def pct(x):
    return "—" if x is None else "%.1f%%" % (100 * x)


def gpu_vals(A, S):
    """per-task GPU total used in the frontier: with shared prefix when the arm has one; falls back to the gate-less
    total (lower bound, lo=True) when any task lacks the gate component."""
    rows = A["episodes"]
    if isinstance(A["with_shared_prefix"], dict):
        inc = with_prefix(rows, S["shared_prefix_per_task"])
        vals = [(r["task_id"], r.get("gpu_total_incl_s")) for r in inc]
        if any(v is None for _, v in vals):
            return [(r["task_id"], r.get("gpu_total_incl_excl_gate_s")) for r in inc], True
        return vals, False
    vals = [(r["task_id"], r.get("gpu_total_state_s")) for r in rows]
    if any(v is None for _, v in vals):
        return [(r["task_id"], r.get("gpu_total_excl_gate_s")) for r in rows], True
    return vals, False


def gpu_mean(vals, n_tasks, subset):
    """GPU s per task.  all tasks: total spent / n_tasks (tasks with no episode spent 0 GPU, e.g. EXP-052 root_not_s1);
    subset (single-event = non-C3 task_ids): mean over the subset, matching the m-ind denominator."""
    if subset:
        vv = [v for t, v in vals if not t.startswith("C3-") and v is not None]
        return sum(vv) / len(vv) if vv else None
    vv = [v for t, v in vals if v is not None]
    if not vv:
        return None
    return sum(vv) / n_tasks if len(vv) == len(vals) else sum(vv) / len(vv)


def per_pass2(g, rate):
    return "—" if (g is None or not rate) else "%.0f" % (g / rate)


MAIN_ORDER = {
    "EXP-052": None, "EXP-032": None, "EXP-034": None}


def indep(pass_dict, split):
    if split == "EXP-052":
        return "m-alt-v2 " + pct(pass_dict.get("m-alt-v2")), pass_dict.get("m-alt-v2")
    r = pass_dict.get("m-ind-v1.1")
    return ("m-ind-v1.1† " + pct(r)) if r is not None else "缺", r


def write_md(res):
    L = []
    L.append("# N2 端到端成本前沿（D-276，事后描述，零 GPU）")
    L.append("")
    L.append("生成：%s；脚本 `readouts/readouts/n2_cost_frontier.py`，全部数字来自 `n2_cost_frontier.json`。" % res["generated_utc"])
    L.append("口径：每局取已落盘的 bill / state / agent_meta / traj；通过率**只读**已有读数文件，不重算；缺的成分标「缺」，不估补。平台排队、节点回收不算有效计算，单列。")
    L.append("路径缩写：CK = %s；RES = %s。" % (CK, RES))
    L.append("单元格 = 均值 (中位数/p90)，单位秒（GPU 秒、墙钟秒）或 token；`n=` 表示该成分只有这么多局有日志。")
    L.append("")
    L.append("## 一、出处与可得成分")
    for sk, S in res["splits"].items():
        L.append("")
        L.append("### %s（%s，%d 题）" % (sk, S["split"], S["n_tasks"]))
        for k, v in S["sources"].items():
            L.append("- %s：`%s`" % (k, v.replace(CK, "CK").replace(RES, "RES")))
        miss = defaultdict(list)
        names = {"gpu_gate_s": "门 GPU 秒", "latency_s": "交付延迟", "planner_tokens_total": "规划 token",
                 "sim_wall_s": "仿真墙钟", "gpu_measure_s": "测量 GPU 秒", "gpu_render_s": "渲染 GPU 秒",
                 "render_call_wait_mean_s": "渲染调用等待"}
        for an, A in S["arms"].items():
            for m, nm in names.items():
                st = A["components"][m]
                if st["n"] == 0:
                    miss[nm].append(an + "（全缺）")
                elif st["n_missing"] > 0:
                    miss[nm].append(an + "（缺 %d 局）" % st["n_missing"])
        L.append("- 缺失：" + ("；".join("%s：%s" % (k, "、".join(v)) for k, v in miss.items()) if miss else "无"))
        sp = S["shared_prefix_per_task_stats"]
        L.append("- 共享前缀（每题，所有走根程序的臂共用；不归任何单臂）：根规划仿真墙钟 %s s，根规划墙钟 %s s，根规划 token %s%s"
                 % (fm(sp["root_sim_wall_s"], 1), fm(sp["root_latency_s"], 0), fm(sp["root_tokens"], 0),
                    "（EXP-052 未记录）" if sp["root_tokens"]["n"] == 0 else ""))
        rw = S.get("reclaim_waste") or {}
        if "n_archived_attempts" in rw:
            L.append("- 回收重跑被挪走的尝试（不在任何臂总计，单列）：%d 次，记录到的 GPU 秒 %s" % (
                rw["n_archived_attempts"], json.dumps(rw["gpu_s_recorded"])))
        else:
            L.append("- 回收重跑被挪走的尝试（不在任何臂总计，单列；次数 / 其中渲染 GPU 秒）：" + "；".join(
                "%s %d / %.0f" % (k, v["n_archived_attempts"], v["gpu_s_recorded"].get("render", 0.0)) for k, v in rw.items()))
        oa = S.get("orphan_attempts") or {}
        if oa:
            def _o(v):
                g = v["gpu_s_recorded"]
                return "%d 个目录（%d 有 state）/ 渲染 %.0f、素材 %.0f、测量 %.0f GPU 秒" % (
                    v["n_orphan_dirs"], v["n_with_state"], g.get("render", 0), g.get("assets", 0), g.get("measure", 0))
            oa_show = {k: v for k, v in oa.items() if "rep off" not in k and v["n_orphan_dirs"] > 0}
            L.append("- 未被采用的落盘尝试（episodes/ 里不属于每题采用局的目录，即中断/被取代的尝试；不在任何臂总计，单列；只列有目录的臂）：" +
                     ("；".join("%s %s" % (k, _o(v)) for k, v in oa_show.items()) if oa_show else "无"))
        if isinstance(sp["cache_gpu_render_s"], dict):
            L.append("  首片缓存（EXP-052，两受控臂共用的 seed(task,1) 首片，臂内 bill 记 0）：渲染 %s、素材 %s、测量 %s、门 %s GPU 秒；缓存墙钟 %s s"
                     % (fm(sp["cache_gpu_render_s"], 0), fm(sp["cache_gpu_assets_s"], 0), fm(sp["cache_gpu_measure_s"], 1),
                        fm(sp["cache_gpu_gate_s"], 1), fm(sp["cache_latency_s"], 0)))
    L.append("")
    L.append("## 二、每臂成本（臂内记录，不含共享前缀）")
    for sk, S in res["splits"].items():
        L.append("")
        L.append("### %s" % sk)
        L.append("| 臂 | n | 生成调用 | 渲染 GPU | 素材 GPU | 测量 GPU | 门 GPU | GPU 合计* | 仿真 s** | 规划 token | 交付延迟 s | 渲染调用等待 s |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for an, A in S["arms"].items():
            if "rep off" in an:
                continue
            c = A["components"]
            gt = c["gpu_total_state_s"] if c["gpu_total_state_s"]["n"] else c["gpu_total_excl_gate_s"]
            gtx = fm(gt) + ("" if c["gpu_total_state_s"]["n"] else " (无门)")
            L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                an, A["n_episodes"], fm(c["gen_calls"], 1), fm(c["gpu_render_s"]), fm(c["gpu_assets_state_s"]),
                fm(c["gpu_measure_s"]), fm(c["gpu_gate_s"]), gtx,
                fm(c["sim_wall_s"], 1) + ("，另 %.1f 次预览/局" % c["n_sim_render_preview"]["mean"]
                                           if c["n_sim_render_preview"]["n"] and c["n_sim_render_preview"]["mean"] else ""),
                fm(c["planner_tokens_total"]), fm(c["latency_s"]), fm(c["render_call_wait_mean_s"])))
    L.append("")
    L.append("\\* GPU 合计 = 渲染 + 素材（state 口径，含预取未用）+ 测量 + 门；T2V 缺门，合计不含门。  ** 仿真 s = t_sim 调用墙钟（preview=sketch，进程内 PyBullet，非进程 CPU 时间）；sim_only 臂另有 preview=render 调用，其墙钟等 Blender 任务，不是仿真时间，故其仿真 s 为下界。")
    L.append("")
    L.append("## 三、含共享前缀的成本前沿（成本 vs 通过率）")
    L.append("通过率读自已有读数（见 json `pass_rate` 与出处）。GPU 秒/通过 = 已花 GPU 总秒 ÷ 通过题数（= 每题均值 ÷ 通过率；EXP-052 有 9 题未跑臂，GPU 记 0，按 300 题摊）。032/034 的独立尺是单现象子集（非 C3 题），分子也取同一子集的均值，分母口径一致。≥ 表示缺门，为下界。")
    for sk, S in res["splits"].items():
        L.append("")
        L.append("### %s" % sk)
        L.append("| 臂 | GPU 合计（含前缀，全体题均值） | 延迟 s（含前缀） | 规划 token（含前缀） | 仿真 s（含前缀） | m0.1.4（全体） | 独立尺 | GPU 秒/通过（m0.1.4，全体题） | GPU 秒/通过（独立尺；032/034 的 GPU 取同一单现象子集） |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for an, A in S["arms"].items():
            if "rep off" in an:
                continue
            w = A["with_shared_prefix"]
            vals, lo_flag = gpu_vals(A, S)
            lo = "≥" if lo_flag else ""
            if isinstance(w, dict):
                g = w["gpu_total_incl_s"] if w["gpu_total_incl_s"]["n"] else w["gpu_total_incl_excl_gate_s"]
                tok, sim, lat = w["planner_tokens_incl"], w["sim_wall_incl_s"], w["latency_incl_s"]
            else:  # T2V: no prefix
                g = A["components"]["gpu_total_state_s"] if A["components"]["gpu_total_state_s"]["n"] else A["components"]["gpu_total_excl_gate_s"]
                tok, sim, lat = A["components"]["planner_tokens_total"], A["components"]["sim_wall_s"], A["components"]["latency_s"]
            r14 = A["pass_rate"].get("m0.1.4")
            gm = per_pass2(gpu_mean(vals, S["n_tasks"], False), r14)
            if sk == "EXP-052":
                itxt, irate = indep(A["pass_rate"], sk)
                gi = per_pass2(gpu_mean(vals, S["n_tasks"], False), irate)
            else:
                itxt, irate = indep(A["pass_rate"], sk)
                lostn = A.get("mind_lost_clips_counted_as_fail")
                if irate is not None:
                    itxt += "（丢片算未过：%s）" % ("未列" if lostn is None else lostn)
                gi = per_pass2(gpu_mean(vals, S["n_tasks"], True), irate)
            L.append("| %s | %s%s | %s | %s | %s | %s | %s | %s%s | %s%s |" % (
                an, lo, fm(g), fm(lat), fm(tok), fm(sim, 1), pct(r14), itxt,
                lo if gm != "—" else "", gm, lo if gi != "—" else "", gi))
    L.append("")
    L.append("† 丢片说明：m-ind 读数里「丢片」= 交付片从未同步进任何包、无法打分，按未过计（032 b16 17 段、b4 5 段、vlm-locked 11 段，所以 b16 的 m-ind 低于 b8 主要是丢片，不是质量；034 的 vlm-locked / free / sim_only 为 9 / 12 / 4 段，A-locked 与 replan_stop 已重渲补测，为 0）；比较不同臂的 m-ind 前先看这一栏。\n† EXP-032 / EXP-034 没有 m-alt-v2 读数（034 只有 m-alt-v1 且无逐臂 json 通过率），表里用 m-ind-v1.1 作可得的独立尺，仅单现象子集（032 为 240 题，034 为 120 题，分母不同于 m0.1.4 的全体题），**不当作 m-alt-v2**。EXP-052 的 m-alt-v2 为全体 300 题；m-ind-v1.1 为 240 题（见 json）。")
    L.append("")
    L.append("## 四、读法与注意")
    for t in [
        "事后描述分析（D-276 N2），不进 PROTOCOL 判定，不追认成确认性实验。",
        "共享前缀不能归给任何一臂：根程序规划（所有臂共用）；EXP-052 另有受控臂共用的首片缓存（臂内 bill 记 0，成本在缓存局）。表二是「臂内」，表三是「含前缀」。EXP-052 的 A-locked 有 %d / %d 局靠缓存首片就达标（bill.turns = 0，没有 agent 回合），臂内成本因此显得很低，看含前缀那栏。" % (
            sum(1 for r in res["splits"]["EXP-052"]["arms"]["A_locked (agent, b8)"]["episodes"]
                if str(r.get("planner_tokens_source", "")).startswith("bill.turns")),
            res["splits"]["EXP-052"]["arms"]["A_locked (agent, b8)"]["n_episodes"]),
        "EXP-052 另有 9 题根程序不过 S1（root_not_s1），两臂都没跑、通过率分母仍为 300 记失败；成本表按有跑的局（291）取均值，按 300 题摊的均值在 json 的 `mean_over_all_tasks`。这 9 题的根规划成本不在前缀统计里。",
        "规划成本只有 token，没有规划 GPU 时：规划器是并发共享的 vLLM 服务（Qwen3.5-397B），逐局 GPU 时没有日志，不折算。EXP-052 的根规划 token 没记录，故其含前缀 token 缺。",
        "交付延迟是墙钟，含 GPU 作业排队和 LLM 排队，且各 run 的并发度不同（EXP-052 并发 12，10-24 00:17Z 起 32；EXP-032 A-locked b8 单独跑、b4/b16/vlm 并行；EXP-002 老臂是另一批机器），跨臂不可直接比。有 resume 的局延迟含回收停机（EXP-034 A-locked 46/150 局、free 50/150 局有 resume，均值 4557 s 对 resume_n=0 子集 1987 s；json 里 `latency_s_clean_no_resume` 给该子集，但它偏向没被打断的较短局，两种都不是干净的延迟）。平台等待以「每个实际执行的渲染片：调用墙钟减 worker 墙钟」的均值单列，上界（含等素材）；EXP-052 缓存首片达标的局没有执行渲染，不进该列；不计入有效计算。",
        "被回收挪走重跑的尝试（rerun_archive_* / episodes_aside_*）的 GPU 秒不在任何臂的总计里，json `reclaim_waste` 给 state 里记录到的秒数（只含有落盘 state 的局）。",
        "T2V×8：渲染 GPU 秒取自渲染日志每片 gpu_s；测量取 meas_*.log 每片 wall_s（整片墙钟，口径略宽于 gpu_s）；门是批量 vLLM 阶段、没有逐片计时，故 T2V 的门 GPU 和延迟缺，GPU 合计为不含门的下界。EXP-032 的 T2V×8 来自 16 片池，成本为「8 片 × 池内该题每片均值」的期望，不是逐局；其中 15 题测量日志缺（n=285）。T2V×8 + VLM 挑选的 VLM token 未记录，没列成本行（通过率见 json）。",
        "S_best8_m（EXP-052）= sim_only 臂的规划/仿真/渲染 + 对其整池 8 片离线重测 m0.1.4 的 wall_s（代替 sim_only 自带的交付片测量，缓存首片的测量不重复加）；门：离线 g0.1 对整池批量跑、无逐片计时，记缺（不沿用 sim_only 的单片门），GPU 合计为不含门的下界；离线挑选无交付延迟日志。离线 m-alt-v2 / m-ind 打分属评价，不算臂成本。",
        "EXP-034 replan_stop（034b）：GPU 来自 bill/state；每次渲染前的规划器没有 agent_meta，token 与延迟不可核，标缺；仿真墙钟含 plan 目录里各规划器的 t_sim；plan 目录 375 个规划器局的 state.json GPU 秒全为 0（已核），但 finish 时被取消的预取素材任务在任何日志里都没有记录。",
        "EXP-034 的 A-locked m-ind 0.6417 是 10-26 丢片重渲后的数（replan_test2/readout.json）；其余臂的 m-ind 来自 both_pass/readout.json（10-23 版，丢片按未过）。",
        "外壳版本不同：EXP-002 老臂（free / sim_only / vlm_video）<RUN_COMMIT>，A-locked <RUN_COMMIT>，EXP-052 <RUN_COMMIT>；渲染 GPU 秒受共卡、offload（EXP-052 PV36G 并排渲染开 offload，慢约 8%）影响，不同切分间的绝对秒数只作量级对照。",
        "自检：EXP-032 A-locked b8 的 GPU 合计 632.2 s（渲染 433.8 / 素材 164.4 / 测量 29.9 / 门 4.2）与 `EXP-032/main/supp_extras_032.json` 的 state 口径逐项一致；EXP-002 free b8 821.2 s 也一致。",
    ]:
        L.append("- " + t)
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- assemble
def finalize(S, arms, prefix, keep_rows=True):
    out = dict(S)
    out["arms"] = {}
    out["shared_prefix_per_task_stats"] = {
        "root_sim_wall_s": stats([p.get("root_sim_wall_s") for p in prefix.values()]),
        "root_latency_s": stats([p.get("root_latency_s") for p in prefix.values()]),
        "root_tokens": stats([p.get("root_tokens") for p in prefix.values()]),
        "cache_gpu_render_s": stats([p.get("cache_gpu_render_s") for p in prefix.values()]) if any("cache_gpu_render_s" in p for p in prefix.values()) else "n/a (no cached first clip in this split)",
        "cache_gpu_assets_s": stats([p.get("cache_gpu_assets_s") for p in prefix.values()]) if any("cache_gpu_assets_s" in p for p in prefix.values()) else "n/a",
        "cache_gpu_measure_s": stats([p.get("cache_gpu_measure_s") for p in prefix.values()]) if any("cache_gpu_measure_s" in p for p in prefix.values()) else "n/a",
        "cache_gpu_gate_s": stats([p.get("cache_gpu_gate_s") for p in prefix.values()]) if any("cache_gpu_gate_s" in p for p in prefix.values()) else "n/a",
        "cache_latency_s": stats([p.get("cache_latency_s") for p in prefix.values()]) if any("cache_latency_s" in p for p in prefix.values()) else "n/a",
    }
    for name, a in arms.items():
        rows = a["rows"]
        entry = {"pass_rate": a["pass"], "n_episodes": len(rows)}
        for k in ("m014_on_240_single_event", "expected_value_flag", "note", "mind_lost_clips_counted_as_fail"):
            if k in a:
                entry[k] = a[k]
        entry.update(summarize(rows))
        for m_, s_ in entry["components"].items():
            s_["mean_over_all_tasks"] = (round(s_["sum"] / S["n_tasks"], 3)
                                         if (s_["sum"] is not None and s_["n_missing"] == 0) else None)
        if a["prefix"]:
            inc = with_prefix(rows, prefix)
            entry["with_shared_prefix"] = summarize_incl(inc)
        else:
            entry["with_shared_prefix"] = "n/a (no shared prefix)"
        if keep_rows:
            entry["episodes"] = rows
        out["arms"][name] = entry
    out["shared_prefix_per_task"] = prefix
    return out


def main():
    t0 = time.time()
    res = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "script": "readouts/readouts/n2_cost_frontier.py",
           "decision": "D-276 N2 (post-hoc, descriptive; not a confirmatory experiment, not in PROTOCOL)",
           "definitions": {
               "gen_calls": "bill.calls_used (T2V: clips in the pool/draw)",
               "gpu_render_s": "state.gpu_s.render (Wan2.2-Fun-Control or Cosmos worker GPU seconds); EXP-052 cached first clip is 0 in the arm and sits in the shared prefix",
               "gpu_assets_state_s": "state.gpu_s.assets: Blender control-video GPU seconds incl. prefetched-but-unused (EXP-002 section 3 caliber, supp_extras_032.json rule_gpu)",
               "gpu_assets_bill_s": "bill.gpu_s.assets: used-only caliber",
               "gpu_measure_s": "state.gpu_s.measure (GroundingDINO+SAM2.1+CoTracker3 worker GPU s; T2V: meas_*.log wall_s per clip)",
               "gpu_gate_s": "state.gpu_s.gate (Qwen3-VL consistency gate g0.1); T2V gate ran as a batch stage with no per-clip timing -> missing",
               "sim_wall_s": "sum of traj t_sim wall_s over preview=sketch calls (in-process PyBullet + sketch, single thread; wall of the call incl. CPU contention, not process CPU time). preview=render calls (sim_only arm) block on the Blender preview job, so their wall is NOT simulator time: counted in n_sim_render_preview / sim_render_preview_wall_s, and sim_wall_s is then a lower bound",
               "planner_*_tokens": "agent_meta.usage of the arm's own LLM calls (Qwen3.5-397B); shared root planning is in the prefix; planner GPU time is not logged per episode",
               "latency_s": "bill.wall_s = state t_end - t_start (includes GPU job-queue wait, LLM queueing, and any reclaim outage when resume_n>0)",
               "render_call_wait_mean_s": "per t_render call: (traj call wall_s - state.videos worker wall_s of that call's clip), averaged over the episode's calls: queue + wait-for-assets + transfer, upper bound; reported, never counted as compute. Per-call (not summed) because parallel submissions (sim_only) overlap",
               "measure_gate_call_wait_mean_s": "per t_measure/t_gate call: (traj call wall_s - gpu measure/gate s) averaged: queue + model load overhead",
               "nontool_wall_s (rows only)": "latency_s - sum(all traj tool wall_s); meaningful only for sequential-tool arms, negative when renders overlap; not summarised",
               "gpu_total_state_s": "render + assets(state) + measure + gate",
               "with_shared_prefix": "arm + shared root planning (+ EXP-052 cached first clip), per task; never attributed to a single arm"}}
    splits = {}
    for key, fn in (("EXP-052", build_052), ("EXP-032", build_032), ("EXP-034", build_034)):
        S, arms, prefix = fn()
        splits[key] = finalize(S, arms, prefix)
        print("done", key, "arms:", len(arms), "t=%.0fs" % (time.time() - t0), file=sys.stderr)
    res["splits"] = splits
    res["bad_traj_lines"] = dict(BAD_TRAJ_LINES)
    atomic_write(OUT_DIR + "/n2_cost_frontier.json", json.dumps(res, ensure_ascii=False, indent=1))
    atomic_write(OUT_DIR + "/n2_cost_frontier.md", write_md(res))
    print("wrote json + md", file=sys.stderr)


if __name__ == "__main__":
    main()
