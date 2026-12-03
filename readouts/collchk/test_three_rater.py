#!/usr/bin/env python3
# 2026-11-12 research session: tests read_three_rater.py before the formal read. No collision-check answer is opened except the 11-06 return's, which was read on 11-06.
# Part 1, synthetic exports made from the key in TMPDIR (formal answers = measurer diameter / 1.02 and the measurer's contact frame; anchors = simulation truth): one clean read; every check made to FAIL at least once;
#   DRY prints no planted value and writes nothing; a crash injected after the read began (numpy.median raises, via a runpy wrapper; the script itself unchanged) still blocks a rerun; the registered drop rules on the registered block.
# Part 2, regression: the 11-06 return (sha256 0fe97ec6, annotators 1 and 3 only) with COLLCHK_RATERS=1,3 must print the numbers of out_20261106_2210/read_two.txt.
# Run: TMPDIR=<scratch dir> nice -n 10 python3 -I -B test_three_rater.py. Writes only under TMPDIR; the read's default output directory must not exist before or after.
import copy, hashlib, json, math, os, re, subprocess, sys, tempfile
HERE = (os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + "/readouts/readouts/collchk"); PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
if not os.path.exists(PV + "/exp/results/COLLCHECK/key_research_only.json"): print("SKIPPED: this package does not include the run data or the hidden answer key that this test reads"); sys.exit(3)
S = os.path.realpath(os.environ["TMPDIR"]); assert os.path.isdir(S) and not S.startswith(os.path.realpath(PV)), S
DEFAULT_OUT = HERE + "/out_20261112_three"; assert not os.path.exists(DEFAULT_OUT), "the formal read's output directory exists: stop"
READ_1106 = "0fe97ec6acad8694f5fef5230e0998e2cf910ee8b33ec9ef41988029408137b7"; OLD_IN = HERE + "/out_20261106_2210/submissions.jsonl"; OLD_OUT = HERE + "/out_20261106_2210"
K = json.load(open(PV + "/exp/results/COLLCHECK/key_research_only.json"))["keys"]; ASG = json.load(open(PV + "/exp/results/COLLCHECK/assignment.json")); A = {int(a): v for a, v in ASG["assignment"].items()}
VER = {1: "collchk1-dd60658", 2: "collchk1-cb0d508", 3: "collchk1-7ca808e"}; AT = {1: "2026-11-06T14:05:36+08:00", 2: "2026-11-07T19:20:00+08:00", 3: "2026-11-06T20:30:00+08:00"}
PLANT_X = 123.4567; PLANT_S = 987.65     # distinctive values DRY must never print
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
canon = lambda r: hashlib.sha256(json.dumps({k: r.get(k) for k in ("item_code", "answer", "answered_at", "page_ver")}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
PAIR = {c: tuple(a for a in (1, 2, 3) if c in A[a]) for c, v in K.items() if v["kind"] == "formal"}; ANCH = sorted(c for c, v in K.items() if v["kind"] == "anchor")
def pts(d):
    return {"top": [PLANT_X, 100.0], "bottom": [PLANT_X, 100.0 + d]}
def answer(c, a, r=1.02):
    k = K[c]; kind = k["kind"]
    if kind == "practice": return {"balls": [{"frames": {f: pts(50.0) for f in "AB"}} for _ in range(2)], "frames": {}, "contact_frame": 10, "contact_unclear": False, "gap_throughout": False, "zoom_used": False, "practice": True, "item_code": c, "page_ver": VER[a], "seconds": PLANT_S}
    sm = k["simulation"]; order = sm["ball_order_page"]
    if kind == "anchor": dia = {b: {f: sm["sim_proj_diam_px"][b][f] for f in "AB"} for b in order}; cf = sm["sim_contact_frame"]
    else: dia = {b: {f: k["measurer"]["diam_px"][b] / r for f in "AB"} for b in order}; t = k["measurer"].get("contact_t_s"); cf = None if t is None else math.ceil(t * 16)
    cf = None if cf is None else int(cf)
    tick = int(hashlib.md5(f"{c}{a}".encode()).hexdigest(), 16) % 2 == 0
    return {"balls": [{"frames": {f: pts(dia[b][f]) for f in "AB"}} for b in order], "frames": {}, "contact_frame": cf, "contact_unclear": cf is None, "gap_throughout": tick, "zoom_used": False, "practice": False, "item_code": c, "page_ver": VER[a], "seconds": PLANT_S}
def make(tweak=None):
    rows = []
    for a in (1, 2, 3):
        for c in A[a]:
            r = {"annotator": a, "task": "collchk1_practice" if K[c]["kind"] == "practice" else "collchk1", "item_code": c, "seconds": PLANT_S, "answered_at": AT[a], "first_at": AT[a], "client_ts": "2026-11-07T00:00:00Z", "page_ver": VER[a], "chunk_id": f"c{a}", "void": False, "unassigned": False, "answer": answer(c, a)}
            if K[c]["kind"] == "anchor": r["qc"] = True
            if tweak: tweak(r)
            rows.append(r)
    return rows
CLEAN = make(); PRIOR = S + "/prior_1106_synthetic.jsonl"; BASE = S + "/base_1805_synthetic.json"
open(PRIOR, "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in CLEAN if r["annotator"] in (1, 3)))
json.dump({r["item_code"]: canon(r) for r in CLEAN if r["annotator"] == 1 and r["task"] == "collchk1"}, open(BASE, "w"))
SCRIPT = HERE + "/read_three_rater.py"
def run(rows=None, dry=False, ret=None, out=None, crash_ok=False, wrap=None, **env):
    if ret is None:
        ret = S + "/export_synthetic.jsonl"; open(ret, "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    assert dry or os.path.realpath(ret).startswith(S + "/") or sha(ret) == READ_1106, ret     # a real read only on synthetic data or on the already-read 11-06 return
    out = out or tempfile.mkdtemp(dir=S) + "/out"
    E = {"PATH": os.environ["PATH"], "TMPDIR": S, "COLL_VOID_OK": "1", "COLL_RETURN": ret, "COLL_BASE": BASE, "COLLCHK_PRIOR": PRIOR, "COLLCHK_PRIOR_SHA": sha(PRIOR), "COLLCHK_OUT": out, **({"COLLCHK_DRY": "1"} if dry else {}), **env}
    e = subprocess.run([sys.executable, "-I", "-B"] + (["-c", wrap] if wrap else [SCRIPT]), env={k: v for k, v in E.items() if v is not None}, capture_output=True, text=True, cwd=S)
    if e.returncode not in (0, 3) and not crash_ok: print(e.stdout[-2000:], e.stderr[-2000:]); raise SystemExit("crash")
    return e.returncode, e.stdout, out
BEGUN = "everything below uses answer values"
def fails_with(label, rows, out=None, dry=False, ret=None, **env):
    rc, o, d = run(rows, out=out, dry=dry, ret=ret, **env)
    assert rc == 3 and f"FAIL {label}" in o and "STOP before any score" in o and BEGUN not in o and "r = measurer" not in o, (label, o[-2500:])
    assert out or not os.path.exists(d), ("wrote on a FAIL", label)
    return o
def tw(cond, f):     # tweak the rows matching cond(r) with f(r)
    def g(r):
        if cond(r): f(r)
    return make(g)
N = {"fail": 0}
def seen(label):
    N["fail"] += 1; print("  FAIL seen:", label)

# ---------------- part 1: synthetic
rc, out, o = run(CLEAN); assert rc == 0 and "READ_THREE_RATER_DONE" in out and "FAIL" not in out, out[-2500:]
CLEAN_OUT = out     # the key has one formal clip without a measurer contact time: there both synthetic raters answer cannot tell
reg = out[out.index("registered, two dispatched raters per segment: 30 segments"):out.index("descriptive blocks")]
assert "median 1.020" in reg and re.search(r"95 % [0-9.]+ to [0-9.]+, line met", reg) and "= 100.0%, line met" in reg and "n 30" in reg, reg
desc = out[out.index("descriptive blocks"):out.index("D-455 groups")]; assert "line met" not in desc and "line not met" not in desc and desc.count("segments") == 4, desc
assert "NOT the registered 30 x 2 read (raters (1, 2, 3), overrides ['COLLCHK_OUT', 'COLLCHK_PRIOR', 'COLLCHK_PRIOR_SHA', 'COLL_BASE'])" in out and sorted(re.findall(r"\((\d), (\d)\): (\d+)", re.search(r"pairs (\{[^}]*\})", out).group(1))) == [("1", "2", "10"), ("1", "3", "10"), ("2", "3", "10")], out[-1500:]
F1 = o + "/read_three.txt"; assert open(F1).read() == out and not os.path.exists(F1 + ".tmp"), "output file is not the printed log"
res = json.loads(next(l for l in out.splitlines() if l.startswith("RESULT "))[7:]); assert res["r"] is True and res["d"] is True and res["segments"] == 30 and res["registered_30x2"] is False, res
print("clean read OK: 30 segments, r median 1.020, both lines met, output file = printed log")
h = sha(F1); rc, out2, _ = run(CLEAN, out=o); assert rc == 3 and "FAIL read once: the output file does not exist yet" in out2 and BEGUN not in out2 and sha(F1) == h, out2[-800:]; seen("existing output file (second run of the clean read)")

rc, out, o = run(CLEAN, dry=True); assert rc == 0 and "DRY_DONE" in out and not os.path.exists(o), out[-800:]
for w in (repr(PLANT_X), repr(PLANT_S), "median", " met", "qualified", "delta", "r = ", "tick", "RESULT", "approach_speed", "cannot tell", "anchors qualified", "seconds median"): assert w not in out, ("DRY leaks", w)
assert "both answers valid on 10" in out and out.count("valid from [") == 30, out
print("DRY OK: structure printed, no planted value, no verdict word, nothing written")
rows = [r for r in CLEAN if not (r["annotator"] == 2 and r["item_code"] == sorted(c for c in PAIR if PAIR[c] == (1, 2))[0])]
rc, out, o = run(rows, dry=True); assert rc == 3 and "FAIL each of the 30 segments has two valid answers" in out and "MISSING [2]" in out and not os.path.exists(o), out[-800:]; seen("one valid answer, in DRY")

c12 = sorted(c for c in PAIR if PAIR[c] == (1, 2)); c23 = sorted(c for c in PAIR if PAIR[c] == (2, 3)); r2 = lambda c: (lambda r: r["annotator"] == 2 and r["item_code"] == c)
for v in ("collchk1-9a98653", "collchk1-zzz1234", "collchk1-cb0d508-dirty", "h300-v3-cb0d508", None):
    o_ = fails_with("page version collchk1-<deploy at or after dd60658; collision page unchanged>", tw(r2(c12[0]), lambda r: r.__setitem__("page_ver", v))); assert "FAIL each of the 30 segments has two valid answers" in o_; seen(f"page version {v}")
x = copy.deepcopy(next(r for r in CLEAN if r["annotator"] == 2 and r["item_code"] == c23[0])); x.update(annotator=1, page_ver=VER[1], answered_at=AT[1], first_at=AT[1]); x["answer"]["page_ver"] = VER[1]
fails_with("every answer is on a clip dispatched to that rater", CLEAN + [x]); seen("a clip judged by a rater it was not dispatched to")
fails_with("each of the 30 segments has two valid answers", [r for r in CLEAN if not r2(c12[0])(r)]); seen("one valid answer (row missing)")
for name, f in (("no void marks", lambda r: r.__setitem__("void", True)), ("no void marks", lambda r: r.__setitem__("record_void", 1)), ("no unassigned marks", lambda r: r.__setitem__("unassigned", True))):
    o_ = fails_with(name, tw(r2(c12[1]), f)); assert "FAIL each of the 30 segments has two valid answers" in o_; seen(f"{name} -> one valid answer")
fails_with("no duplicate answers (task, annotator, item)", CLEAN + [copy.deepcopy(next(r for r in CLEAN if r2(c12[0])(r)))]); seen("duplicate answers")
fails_with("answer fields present", tw(r2(c12[0]), lambda r: r["answer"].pop("gap_throughout"))); seen("missing field")
y = copy.deepcopy(next(r for r in CLEAN if r2(c12[0])(r))); y["annotator"] = 4; fails_with("every row is from annotator 1, 2 or 3", CLEAN + [y]); seen("annotator outside the dispatch")
for name, f in (("before its page version went live", lambda r: r.update(answered_at="2026-11-06T21:00:00+08:00")), ("after the deadline", lambda r: r.update(answered_at="2026-11-14T09:00:00+08:00")),
                ("no UTC offset", lambda r: r.update(answered_at="2026-11-07T19:20:00")), ("before the v1.1 split", lambda r: r.update(page_ver=VER[1], answered_at="2026-11-05T21:59:03+08:00"))):
    fails_with("answered after the v1.1 split, after its page version went live, before the deadline", tw(r2(c12[0]), f)); seen(f"time: {name}")
pr = sorted(c for c, v in K.items() if v["kind"] == "practice" and c in A[2])[0]
fails_with("item codes match the key and the task", tw(lambda r: r["annotator"] == 2 and r["item_code"] == pr, lambda r: r.update(task="collchk1"))); seen("practice item under task collchk1")
fails_with("rows are collchk1 or collchk1_practice", tw(r2(c12[0]), lambda r: r.update(task="collchk1_selftest"))); seen("unknown collchk1 task")
c13 = sorted(c for c in PAIR if PAIR[c] == (1, 3))
fails_with("annotators [1, 3]: rows equal the ones read on 11-06", tw(lambda r: r["annotator"] == 3 and r["item_code"] == c13[0], lambda r: r["answer"].__setitem__("zoom_used", True))); seen("annotator 3 changed since 11-06")
o_ = fails_with("annotator 1's rows equal the first export", tw(lambda r: r["annotator"] == 1 and r["item_code"] == c13[0], lambda r: r["answer"].__setitem__("zoom_used", True))); assert "FAIL annotators [1, 3]" in o_; seen("annotator 1 changed")
fails_with("the site's qc flag is on exactly the 4 anchors", tw(lambda r: r["annotator"] == 2 and r["item_code"] == ANCH[0], lambda r: r.pop("qc"))); seen("qc flag")
fails_with("export sha256 is the one named", CLEAN, COLLCHK_EXPECT_SHA256="0" * 64); seen("export sha256")
fails_with("raters (1, 3): a pair only for the regression on the 11-06 return", CLEAN, COLLCHK_RATERS="1,3"); seen("rater subset on another export")
fails_with("void report in (COLL_VOID_OK=1)", CLEAN, COLL_VOID_OK=None); seen("no void report")
before = sorted(os.listdir(OLD_OUT)); fails_with("output in a new directory, not the 11-06 one", CLEAN, out=OLD_OUT); assert sorted(os.listdir(OLD_OUT)) == before; seen("output in the 11-06 directory")
d = tempfile.mkdtemp(dir=S); open(d + "/read_three.txt", "w").write("x"); fails_with("read once: the output file does not exist yet", CLEAN, out=d); assert open(d + "/read_three.txt").read() == "x"; seen("existing output file (planted)")
o_ = fails_with("not the 11-06 return (it has no annotator 2)", None, ret=OLD_IN); assert "FAIL annotator 2: 20 formal + 4 anchors" in o_; seen("the 11-06 return in a full read")
bad_asg = copy.deepcopy(ASG); mv = c12[0]; bad_asg["assignment"]["2"].remove(mv); bad_asg["assignment"]["3"].append(mv); json.dump(bad_asg, open(S + "/assignment_bad.json", "w"))
fails_with("dispatch: per rater 20 formal", CLEAN, COLLCHK_ASSIGN=S + "/assignment_bad.json"); seen("dispatch file inconsistent")
fails_with("annotators [1, 3]: rows equal the ones read on 11-06", CLEAN, COLLCHK_PRIOR_SHA="0" * 64); seen("the 11-06 return's sha256 is not the one read")
OLD1824 = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/ANNOT-returns/20261106/submissions.jsonl.superseded_20261106T143002Z"); assert sha(OLD1824).startswith("fe257f2f")
fails_with("not the 18:24 copy of 11-06", None, ret=OLD1824, dry=True); seen("the 18:24 copy (in DRY)")
SH = "answer shapes as on the 11-06 rows"
for name, cond, f in (("a pixel that is not a number", r2(c12[2]), lambda r: r["answer"]["balls"][0]["frames"]["A"].__setitem__("top", ["x", "y"])), ("one ball on a formal clip", r2(c12[2]), lambda r: r["answer"].__setitem__("balls", r["answer"]["balls"][:1])),
                      ("one ball on an anchor (the anchor rule would not see it)", lambda r: r["annotator"] == 2 and r["item_code"] == ANCH[1], lambda r: r["answer"].__setitem__("balls", r["answer"]["balls"][:1])),
                      ("frame B missing", r2(c12[2]), lambda r: r["answer"]["balls"][1]["frames"].pop("B")), ("contact frame a float", r2(dd0 := [c for c in c12 if K[c]["measurer"].get("contact_t_s") is not None][0]), lambda r: r["answer"].__setitem__("contact_frame", float(r["answer"]["contact_frame"]))),
                      ("tick not a boolean", r2(c12[2]), lambda r: r["answer"].__setitem__("gap_throughout", "yes")), ("seconds a string", r2(c12[2]), lambda r: r.__setitem__("seconds", "60"))):
    fails_with(SH, tw(cond, f)); seen(f"shape: {name}")

# QC: the anchors are judged after the read began, so a QC stop leaves the output file (read once)
for name, f in (("contact 3 frames off", lambda r: r["answer"].__setitem__("contact_frame", r["answer"]["contact_frame"] + 3)),
                ("diameter 6 % off", lambda r: [bl["frames"]["A"]["bottom"].__setitem__(1, 100.0 + (bl["frames"]["A"]["bottom"][1] - 100.0) * 1.06) for bl in r["answer"]["balls"]]), ("cannot tell", lambda r: r["answer"].update(contact_unclear=True, contact_frame=None))):
    rows = tw(lambda r: r["annotator"] == 2 and r["item_code"] == ANCH[1], f); rc, o_, d = run(rows)
    assert rc == 3 and "FAIL annotator 2 anchors qualified" in o_ and "ok   annotator 1 anchors qualified" in o_ and "STOP before any score" in o_ and "r = measurer" not in o_, (name, o_[-1500:])
    assert open(d + "/read_three.txt").read() == o_; rc, o2, _ = run(rows, out=d); assert rc == 3 and "FAIL read once" in o2; seen(f"QC: annotator 2 anchor {name} (output kept, rerun refused)")
# a crash after the read began: the traceback goes into the output file and a rerun is refused
WRAP = f"import numpy, runpy\ndef boom(*a, **k): raise RuntimeError('injected by the test')\nnumpy.median = boom\nrunpy.run_path({SCRIPT!r}, run_name='__main__')"
rc, o_, d = run(CLEAN, crash_ok=True, wrap=WRAP); L = open(d + "/read_three.txt").read()
assert rc == 1 and BEGUN in L and "Traceback" in L and "injected by the test" in L and "READ_THREE_RATER_DONE" not in L, (rc, o_[-800:]); rc, o2, _ = run(CLEAN, out=d); assert rc == 3 and "FAIL read once" in o2; print("crash injected after the read began: log + traceback kept, rerun refused")

# registered drop rules (on annotator 2, so the rows read on 11-06 stay as they were)
dd = [c for c in c12 + c23 if K[c]["measurer"].get("contact_t_s") is not None]
def scale(r, k):
    for bl in r["answer"]["balls"]:
        for f in "AB": bl["frames"][f]["bottom"][1] = 100.0 + (bl["frames"][f]["bottom"][1] - 100.0) * k
def tws(*pairs):
    def g(r):
        for c, f in pairs:
            if r2(c)(r): f(r)
    return make(g)
REGB = lambda o: o[o.index("registered, two dispatched raters per segment"):o.index("descriptive blocks")]
rc, o_, _ = run(tws((dd[0], lambda r: scale(r, 1.2)), (dd[1], lambda r: r["answer"].__setitem__("contact_frame", r["answer"]["contact_frame"] + 3)))); b = REGB(o_)
assert rc == 0 and "raters differ over 10 %': 1" in b and "raters differ over 2 frames': 1" in b and "n 29" in b, b; print("drop: rater gap over 10 % and over 2 frames OK")
rc, o_, _ = run(tws((dd[0], lambda r: r["answer"].__setitem__("contact_frame", r["answer"]["contact_frame"] + 1)))); assert "(-1, 1)" in REGB(o_), REGB(o_); print("half up OK")
rc, o_, _ = run(tws((dd[0], lambda r: r["answer"].update(contact_unclear=True, contact_frame=None)))); un = o_[o_.index("union, two raters where there are two"):o_.index("annotator 1 alone")]
UN = lambda o: o[o.index("union, two raters where there are two"):o.index("annotator 1 alone")]
assert "'cannot tell': 1}" in REGB(CLEAN_OUT) and "'cannot tell': 2}" in REGB(o_) and un == UN(CLEAN_OUT), (REGB(o_), un); print("cannot tell: dropped on the registered block (1 -> 2), union unchanged OK")
rc, o_, _ = run(tws((dd[0], lambda r: [r["answer"]["balls"][1]["frames"][f].update(top=None, bottom=None) for f in "AB"]))); assert rc == 0 and "(one ball only 1)" in REGB(o_), REGB(o_); print("one ball (the other unreadable: top / bottom null, as on the 11-06 rows) OK")
print(f"part 1 OK: {N['fail']} FAIL cases seen")

# ---------------- part 2: regression on the 11-06 return (already read); default prior and base, no override
assert sha(OLD_IN) == READ_1106
od = tempfile.mkdtemp(dir=S) + "/out"
e = subprocess.run([sys.executable, "-I", "-B", SCRIPT], env={"PATH": os.environ["PATH"], "TMPDIR": S, "COLL_VOID_OK": "1", "COLL_RETURN": OLD_IN, "COLLCHK_RATERS": "1,3", "COLLCHK_OUT": od}, capture_output=True, text=True, cwd=S)
assert e.returncode == 0 and "READ_THREE_RATER_DONE" in e.stdout and "FAIL" not in e.stdout and "NOT the registered 30 x 2 read (raters (1, 3), overrides ['COLLCHK_OUT'])" in e.stdout, e.stdout[-2500:] + e.stderr[-1500:]
new = e.stdout.splitlines(); old = open(OLD_OUT + "/read_two.txt").read().splitlines(); n = 0
def sect(lines, head):
    i = next(k for k, l in enumerate(lines) if l.startswith(head)); o = []
    for l in lines[i + 1:]:
        if not l.strip(): break
        o.append(l)
    return o
strip = lambda l: l.replace(", line met", "").replace(", line not met", "")
for oh, nh, desc_ in (("overlap, both raters, registered aggregation: 10 segments", "registered, two dispatched raters per segment: 10 segments", False), ("union, two raters where there are two: 30 segments",) * 2 + (True,),
                      ("annotator 1 alone: 20 segments",) * 2 + (True,), ("annotator 3 alone: 20 segments",) * 2 + (True,), ("D-455 groups on the overlap", "D-455 groups on the registered block", False),
                      ("D-455 line:", "D-455 line:", False)):
    a_, b_ = [strip(l) if desc_ else l.replace("overlap, both ticked", "registered, both ticked") for l in sect(old, oh)], sect(new, nh)
    assert a_ == b_, (oh, a_, b_); n += len(a_)
a_, b_ = sect(old, "ticks"), sect(new, "ticks"); assert all(l in b_ for l in a_), (a_, b_); n += len(a_)
gl = next(l for l in old if l.startswith("raters on the overlap")).replace("raters on the overlap", "raters on the registered block"); assert gl in new, gl; n += 1
for a, k in re.findall(r"annotator (\d) anchors: qualified, failing \{\}; ticked on anchors (\d) of 4", "\n".join(old)):
    assert f"ok   annotator {a} anchors qualified" in e.stdout and f"annotator {a} anchors (true collisions, the D-455 baseline): ticked {k} of 4" in e.stdout, a; n += 1
for a, t0, t1, s in re.findall(r"annotator (\d): answered (\S+) to (\S+), after the deadline \d+ of \d+, seconds median ([0-9.]+)", "\n".join(old)):
    assert f"annotator {a}: answered {t0} to {t1}, seconds median {s}," in e.stdout, a; n += 1
dm = re.search(r"\(arms (\{.*?\}), kinds (\{.*?\})\)", next(l for l in old if l.startswith("design"))); assert f"arms {dm.group(1)}, kinds {dm.group(2)}" in e.stdout; n += 1
lm = re.search(r"overlap \{'r': (\w+), 'd': (\w+)\}", next(l for l in old if l.startswith("lines, registered"))); assert f"10 segments: r {lm.group(1)}, delta {lm.group(2)}" in e.stdout; n += 1
assert open(od + "/read_three.txt").read() == e.stdout
print(f"regression OK: {n} lines of out_20261106_2210/read_two.txt reproduced (registered block = the 11-06 overlap block, union, each rater alone, D-455 groups, ticks, 10 % line, frame gaps, anchors, times)")
print("regression output:", od + "/read_three.txt")
assert not os.path.exists(DEFAULT_OUT) and not os.path.exists(HERE + "/__pycache__"), "default output or __pycache__ appeared"
print("TEST_THREE_RATER_OK")
