#!/usr/bin/env python3
"""EXP-031e test-low readout, m0.1.4 (10-28; numbers only; spec exp/queue/EXP-031e.md "readout rules"): main = meas-hard-E - sft27_v0 on the frozen test-low list
(CK/EXP-031d/testlow/tasks_testlow.txt); 031d context = {meas,sim,vlm}-A - sft27_v0; secondary = meas-E - meas-A, meas-E - sim-E, sim-E - sft27_v0, sim-E - sim-A (+ meas-E - rft31_meas_hard as extra); each also split C3 / P5.
vlm-E (meas-E - vlm-E) waits for the vlm-E arm. Runs: e31e-testlow-rft31e_{meas,sim}_hard_E, comparators e31d-testlow-{sft27_v0,rft31d_{meas,sim,vlm}_hard_A,rft31_meas_hard}, all as they are
(shell, b8, 20-step, temperature 0; E runs infra-scanned clean: exp/results/EXP-031e/scan_infra_testlow_E.json). Pairing / bootstrap = tools/exp004/e4e_readout.py (task-paired, 10,000, seed 0, 95 % percentile).
Writes exp/results/EXP-031e/testlow_readout_m014.json. usage: python tools/exp031e/e31e_testlow_readout.py"""
import importlib.util, json, sys
REPO = __import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = __import__("os").environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>"); EP = f"{CK}/EXP-004"
sys.path.insert(0, f"{REPO}")
spec = importlib.util.spec_from_file_location("e8e2_readout", f"{REPO}/tools/exp008e/e8e2_readout.py")
E2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(E2)
E4E = E2.E4E
assert E4E.N_BOOT == 10000 and E4E.SEED == 0
T = E4E.task_list(f"{CK}/EXP-031d/testlow/tasks_testlow.txt"); assert len(T) == 200
RUNS = {"meas_E": "e31e-testlow-rft31e_meas_hard_E", "sim_E": "e31e-testlow-rft31e_sim_hard_E", "sft27_v0": "e31d-testlow-sft27_v0", "meas_A": "e31d-testlow-rft31d_meas_hard_A",
        "sim_A": "e31d-testlow-rft31d_sim_hard_A", "vlm_A": "e31d-testlow-rft31d_vlm_hard_A", "rft31_meas": "e31d-testlow-rft31_meas_hard"}
A = {k: E4E.load_arm([(f"{EP}/{v}", None)], T) for k, v in RUNS.items()}
S = lambda L: {"n": L["structural"]["n_tasks_scored"], "pass": L["n_pass"], "rate": round(L["n_pass"] / 200, 4), "mean_generator_calls_per_task": L["per_turn"]["mean_generator_calls_per_task"],  # noqa: E731
               "delivered": L["per_turn"]["delivered"], "structural_problems": L["structural"]["problems"]}
P = lambda a, b: {"all": E4E.paired(A[a], A[b], T), **{p: E4E.paired(A[a], A[b], [t for t in T if t.startswith(p + "-")]) for p in ("C3", "P5")}}  # noqa: E731
PAIRS = [("meas_A", "sft27_v0"), ("sim_A", "sft27_v0"), ("vlm_A", "sft27_v0"), ("meas_E", "sft27_v0"), ("meas_E", "meas_A"), ("meas_E", "sim_E"), ("sim_E", "sft27_v0"), ("sim_E", "sim_A"), ("meas_E", "rft31_meas")]
res = {"label": "EXP-031e test-low readout, m0.1.4 (numbers only)", "runs": RUNS, "arms": {k: S(v) for k, v in A.items()}, "paired": {f"{a} - {b}": P(a, b) for a, b in PAIRS},
       "task_counts": {p: sum(1 for t in T if t.startswith(p + "-")) for p in ("C3", "P5")}}
E2.atomic(f"{REPO}/exp/results/EXP-031e/testlow_readout_m014.json", json.dumps(res, indent=1, default=str) + "\n")
print(json.dumps({k: (v["pass"], v["delivered"], v["mean_generator_calls_per_task"], v["structural_problems"]) for k, v in res["arms"].items()}, default=str), res["task_counts"])
for k, v in res["paired"].items():
    print(k, {p: (x["n"], x["pass_arm"], x["pass_sft"], x["diff"], x["ci95"]) for p, x in v.items()})
