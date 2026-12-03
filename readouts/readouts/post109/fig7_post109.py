#!/usr/bin/env python3
"""Fig. 7 selection before / after the 109b + 109c reruns. Runs the qualifying + choosing logic of main_fig/select.py unchanged:
the source text between its `T100 =` line and its `# ---- measured values per cell` marker is exec'd as is (OLD), and again with exactly two path
literals pointed at merged copies written here (NEW). select.py itself is not run (it renders sheets and writes candidates.jsonl) and not modified.
Merged copies: per_task_v1b_merged.jsonl (old rows, the 12 EXP-109b subset rerun rows substituted), pa081b_per_task_merged.jsonl (old EXP-081b table,
the 20 EXP-109c A rerun tasks' P1 and P1-b8 rows substituted). OLD must reproduce the supplement ("Eight tasks qualify ... leaves six") and
candidates.jsonl's task ids before NEW is run. usage: python3 -I fig7_post109.py"""
import collections, glob, hashlib, json, os, sys, tarfile

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
HERE = f"{PV}/readouts/readouts/post109"
SEL = f"{PV}/readouts/readouts/main_fig/select.py"
sys.dont_write_bytecode = True
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY  # noqa: E402

jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
FAIL = []


def need(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}{(' : ' + str(detail)) if not ok else ''}")
    if not ok:
        FAIL.append(name)


def aw(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


src = open(SEL).read()
a, b = src.index("T100 = sorted("), src.index("# ---- measured values per cell")
SEG = src[a:b]
assert src.count("T100 = sorted(") == 1 and src.count("# ---- measured values per cell") == 1 and a < b
print(f"select.py qualifying/choosing segment: {len(SEG.splitlines())} lines, sha16 {hashlib.sha256(SEG.encode()).hexdigest()[:16]}")
P_VC, P_PA = 'f"{CK}/EXP-078/v1score/per_task_v1b.jsonl"', 'f"{PV}/exp/results/EXP-081b/table/per_task.jsonl"'
assert SEG.count(P_VC) == 1 and SEG.count(P_PA) == 1


def run(seg):
    g = dict(collections=collections, glob=glob, json=json, os=os, sys=sys, tarfile=tarfile, PV=PV, CK=CK, jl=jl, PRIMARY=PRIMARY)
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(seg, SEL + "#segment", "exec"), g)
    return g["cand"], g["chosen"], dict(g["drop"]), buf.getvalue()


print("== OLD")
c0, ch0, d0, o0 = run(SEG)
print("  " + o0.strip().replace("\n", "\n  "))
need("OLD: 8 tasks qualify (supplement)", len(c0) == 8, len(c0))
need("OLD: at most two per event leaves six (supplement)", len(ch0) == 6, len(ch0))
need("OLD: chosen ids = main_fig/candidates.jsonl", [c["task"] for c in ch0] == [json.loads(l)["task"] for l in open(f"{PV}/readouts/readouts/main_fig/candidates.jsonl")],
     [c["task"] for c in ch0])
shown = ("C3-test-0040", "P5-test-0021", "P2-test-0014", "P1-test-0024")
need("OLD: the four shown tasks are among the chosen six", set(shown) <= {c["task"] for c in ch0})
if FAIL:
    print("STOP: OLD does not reproduce", FAIL)
    sys.exit(1)

# merged inputs
vc_old = jl(f"{CK}/EXP-078/v1score/per_task_v1b.jsonl")
vc_new = {r["task"]: r for r in jl(f"{PV}/exp/results/EXP-109b/per_task_subset100.jsonl")}
need("109b subset rows are old no-clip rows", all(next(o for o in vc_old if o["task"] == t)["m014_status"].startswith("draft_fail") for t in vc_new) and len(vc_new) == 12)
vc_m = [vc_new.get(r["task"], r) for r in vc_old]
pa_old = jl(f"{PV}/exp/results/EXP-081b/table/per_task.jsonl")
pa_new = {(r["task"], r["arm"]): r for r in jl(f"{PV}/exp/results/EXP-109c/table_A_subset100/per_task.jsonl")}
need("109c rows: 20 tasks x arms P1, P1-b8", len(pa_new) == 40 and {k[1] for k in pa_new} == {"P1", "P1-b8"})
need("109c rerun rows replace old crash rows", all(next(o for o in pa_old if (o["task"], o["arm"]) == k)["kind"] != "ok" for k in pa_new if k[1] == "P1-b8"))
pa_m = [pa_new.get((r["task"], r["arm"]), r) for r in pa_old]
need("merged tables keep their row counts", len(vc_m) == len(vc_old) and len(pa_m) == len(pa_old))
if FAIL:
    sys.exit(1)
VCM, PAM = f"{HERE}/per_task_v1b_merged.jsonl", f"{HERE}/pa081b_per_task_merged.jsonl"
aw(VCM, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in vc_m))
aw(PAM, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pa_m))
print("== NEW")
c1, ch1, d1, o1 = run(SEG.replace(P_VC, repr(VCM)).replace(P_PA, repr(PAM)))
print("  " + o1.strip().replace("\n", "\n  "))
ids = lambda L: [c["task"] for c in L]
res = dict(old=dict(qualify=len(c0), qualify_ids=ids(c0), chosen=len(ch0), chosen_ids=ids(ch0), dropped=d0),
           new=dict(qualify=len(c1), qualify_ids=ids(c1), chosen=len(ch1), chosen_ids=ids(ch1), dropped=d1),
           qualify_added=sorted(set(ids(c1)) - set(ids(c0))), qualify_removed=sorted(set(ids(c0)) - set(ids(c1))),
           chosen_added=sorted(set(ids(ch1)) - set(ids(ch0))), chosen_removed=sorted(set(ids(ch0)) - set(ids(ch1))),
           shown_four_still_chosen=set(shown) <= set(ids(ch1)), shown_four=list(shown),
           rerun_tasks_now_qualifying=sorted(set(ids(c1)) & ({t for t in vc_new} | {k[0] for k in pa_new})),
           new_qualifier_detail=[c for c in c1 if c["task"] not in set(ids(c0))])
aw(f"{HERE}/fig7_post109_out.json", json.dumps(res, indent=1, ensure_ascii=False))
print(f"\nqualify {len(c0)} -> {len(c1)}; chosen {len(ch0)} -> {len(ch1)}")
print("qualify added", res["qualify_added"], "removed", res["qualify_removed"])
print("chosen added", res["chosen_added"], "removed", res["chosen_removed"])
print("the four shown tasks still chosen:", res["shown_four_still_chosen"])
print("dropped old", d0, "\ndropped new", d1)
print(f"wrote {HERE}/fig7_post109_out.json, per_task_v1b_merged.jsonl, pa081b_per_task_merged.jsonl")
