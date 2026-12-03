#!/usr/bin/env python3
# 2026-11-12 research session (D-563 addendum 7): the registered read of collision check v1.1, 30 segments x 2 raters. Annotators 1, 2, 3 paired per the dispatch (1+2, 1+3, 2+3, 10 segments each). Read once.
# A copy of read_two_rater.py (11-06), changed only for three raters, the 11-12 export fields, the page versions after dd60658, and read-once. Written and tested before any answer of annotator 2 was read.
# Rules: docs/annotation/COLLISION_CHECK_v1_1105.md section 4 (D-371), D-455 (+ addendum 1), D-563 (+ addenda 3, 4, 7). Statistic, aggregation and thresholds as registered and as D-563 fixed them before the 11-06 read; nothing changed because of the 11-06 numbers.
# Same anchor rule as tools/annot_pack/daily_qc_collcheck.py. A rater who fails it stays out (spec section 4), so the 30 x 2 read cannot be made: FAIL and stop (D-563 addendum 3: report to the authors). Ticking every clip is not a reason to exclude, and an anchor tick is not an error (D-455).
# Not computed: how many m0.1.4 verdicts flip after correcting approach_speed by r (spec section 4, descriptive), which needs the measurer's internals.
# Run: NOTES_three_rater.md. Every check prints ok / FAIL. A FAIL before the anchors: exit 3, nothing written. COLLCHK_DRY=1: structure only, no answer value, nothing written. Test: test_three_rater.py.
import datetime as dt, hashlib, os, sys, atexit, traceback
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "4")
HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
class Tee:     # everything printed also goes into the output file of the read
    def __init__(s, f): s.f, s.buf = f, []
    def write(s, x): s.buf.append(x); return s.f.write(x)
    def flush(s): s.f.flush()
sys.stdout = TEE = Tee(sys.stdout)
exec(compile(open(HERE + "/read_one_rater.py").read().split("G = {c: gap(v)")[0], HERE + "/read_one_rater.py", "exec"))     # imports, key, m0.1.4 flags, tracks, gap()
OLD_EXPORT = "fe257f2f88cf7ddf9ce2c790d1d85f63811c5039d70d7e5d80d320ee19d70a2c"     # the 18:24 copy, no annotator 3
READ_1106 = "0fe97ec6acad8694f5fef5230e0998e2cf910ee8b33ec9ef41988029408137b7"     # the 11-06 22:30 return, read on 11-06 (D-563 addenda 5, 6): annotators 1 and 3, no annotator 2
ALL = (1, 2, 3); FIELDS = ["balls", "frames", "contact_frame", "contact_unclear", "gap_throughout", "zoom_used", "practice"]
RATERS = tuple(sorted(int(x) for x in os.environ.get("COLLCHK_RATERS", "1,2,3").split(",")))     # a pair only for the regression on the 11-06 return (checked below)
DRYRUN = os.environ.get("COLLCHK_DRY") == "1"
# page versions of the annotation site accepted by this read; each was checked against the site's deploy record
# The collision page is the same under all of them. Row 0 is the page before v1.1 (D-455) and is not here; a stamp not in this table cannot be shown to be the same page.
LIVE = {k: dt.datetime.fromisoformat(v) for k, v in (("dd60658", "2026-11-05T21:59:02+08:00"), ("7ca808e", "2026-11-06T18:19:58+08:00"), ("28e8824", "2026-11-06T20:20:03+08:00"), ("cb0d508", "2026-11-06T22:12:02+08:00"), ("d68d9bc", "2026-11-08T08:42:16+08:00"),
                                                     ("239a625", "2026-11-09T13:05:46+08:00"), ("e2ef2b0", "2026-11-10T12:00:37+08:00"), ("35398c2", "2026-11-11T12:46:03+08:00"), ("5208397", "2026-11-12T01:12:18+08:00"))}
V11 = dt.datetime.fromisoformat("2026-11-05T13:59:04+00:00")     # D-455 addendum 1: the v1.1 split; earlier answers are not read
ASSIGN_PATH = os.environ.get("COLLCHK_ASSIGN", PV + "/exp/results/COLLCHECK/assignment.json")     # the dispatch; overridden only by the synthetic test of the dispatch check
ASSIGN = {int(a): set(v) for a, v in json.load(open(ASSIGN_PATH))["assignment"].items()}
DEADLINE = dt.datetime.fromisoformat("2026-11-13T18:00:00+08:00")     # D-455's 11-06 18:00, moved by D-563 addendum 3. answered_at carries +08:00, so it is parsed, not compared as text
OUT = os.path.abspath(os.environ.get("COLLCHK_OUT", HERE + "/out_20261112_three")); OUTF = OUT + "/read_three.txt"
PRIOR = os.environ.get("COLLCHK_PRIOR", CK + "/ANNOT-returns/20261106/submissions.jsonl"); PRIOR_SHA = os.environ.get("COLLCHK_PRIOR_SHA", READ_1106)     # overridden only by the synthetic test
OVR = sorted(k for k in ("COLLCHK_OUT", "COLLCHK_PRIOR", "COLLCHK_PRIOR_SHA", "COLLCHK_ASSIGN", "COLL_BASE") if k in os.environ)     # a run with any of these set is never the registered read (tests, regression, a second output path)
fails = []
def check(name, ok, detail=""):
    print(f"{'ok' if ok else 'FAIL':<4} {name}" + (f": {detail}" if detail not in ("", None, {}, []) else "")); ok or fails.append(name); return ok
def stop(msg):
    print("STOP before any score:", msg); sys.exit(3)
sha256 = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
RET = os.environ["COLL_RETURN"]; sha = sha256(RET)
print("return", RET, "sha256", sha, "| mode", "DRY, structure only" if DRYRUN else "read", "| raters", RATERS, f"| OVERRIDES {OVR}" if OVR else "")
print("sha256[:16]: this script", sha256(os.path.abspath(__file__))[:16], "read_one_rater.py", sha256(HERE + "/read_one_rater.py")[:16], "key", sha256(PV + "/exp/results/COLLCHECK/key_research_only.json")[:16], "assignment", sha256(ASSIGN_PATH)[:16] + ("" if ASSIGN_PATH == PV + "/exp/results/COLLCHECK/assignment.json" else " OVERRIDDEN " + ASSIGN_PATH), "m0.1.4 flags", sha256(PV + "/exp/results/EXP-083/per_clip_m014.jsonl")[:16])
canon = lambda r: hashlib.sha256(json.dumps({k: r.get(k) for k in ("item_code", "answer", "answered_at", "page_ver")}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

# ---- checks: structure only, no answer value is printed or used here
print("\nchecks")
check("void report in (COLL_VOID_OK=1)", os.environ.get("COLL_VOID_OK") == "1")
check("not the 18:24 copy of 11-06", sha != OLD_EXPORT)
if RATERS == ALL: check("not the 11-06 return (it has no annotator 2)", sha != READ_1106)
else: check(f"raters {RATERS}: a pair only for the regression on the 11-06 return", sha == READ_1106 and len(RATERS) == 2 and set(RATERS) <= set(ALL), "" if sha == READ_1106 else "this export is not the 11-06 return")
if os.environ.get("COLLCHK_EXPECT_SHA256"): check("export sha256 is the one named in COLLCHK_EXPECT_SHA256", sha == os.environ["COLLCHK_EXPECT_SHA256"], os.environ["COLLCHK_EXPECT_SHA256"][:16])
if DRYRUN: print(f"     DRY: the read would write {OUTF}; exists now: {os.path.exists(OUTF)}")
else:
    check("output in a new directory, not the 11-06 one", os.path.realpath(OUT) != os.path.realpath(HERE + "/out_20261106_2210"), OUT)
    check("read once: the output file does not exist yet", not os.path.exists(OUTF), OUTF)
WHO = json.load(open(ASSIGN_PATH))["persons"]; KB = json.load(open(PV + "/exp/results/COLLCHECK/key_research_only.json"))["assignment_by_block"]["persons"]
PAIR = {c: tuple(a for a in ALL if c in ASSIGN[a]) for c in F}; form = lambda a: ASSIGN[a] & set(F)
check("dispatch: per rater 20 formal (= the key's list) + 4 anchors + 2 practice; every formal clip on 2 lists; 10 clips per pair",
      set(ASSIGN) == set(ALL) and all(len(ASSIGN[a]) == 26 and len(form(a)) == 20 and set(ANC) <= ASSIGN[a] and form(a) == set(KB[WHO[str(a)]]) for a in ALL) and sorted(collections.Counter(PAIR.values()).items()) == [((1, 2), 10), ((1, 3), 10), ((2, 3), 10)],
      dict(collections.Counter(PAIR.values())))
rows = {a: {} for a in RATERS}; prac = collections.Counter(); bad = collections.defaultdict(list); n = collections.Counter(); vers = collections.Counter(); notread = collections.Counter(); answered = collections.defaultdict(set); reans = collections.Counter()
for l in open(RET):
    r = json.loads(l)
    if not str(r.get("task")).startswith("collchk1"): continue
    a = r.get("annotator"); ans = r.get("answer") or {}; t = r.get("task"); c = r.get("item_code"); pv = str(r.get("page_ver")); why = []
    n[(t, a, c)] += 1; vers[(t, a, pv)] += 1; reans[a] += r.get("first_at") != r.get("answered_at")
    if t not in ("collchk1", "collchk1_practice"): why.append("task")
    if a in ALL: answered[a].add(c)
    else: why.append("annotator")
    if not (pv.startswith("collchk1-") and pv[9:] in LIVE): why.append("page version")
    try:
        ts = dt.datetime.fromisoformat(str(r.get("answered_at")))
        if not (V11 <= ts <= DEADLINE and (pv[9:] not in LIVE or ts >= LIVE[pv[9:]])): why.append("time")
    except (ValueError, TypeError): why.append("time")
    if r.get("void") not in (None, False) or any("void" in str(k).lower() for k in [k for k in r if k != "void"] + list(ans)): why.append("void")     # the 11-12 export has void: false on every row; the 11-06 one has no such key
    if r.get("unassigned") not in (None, False): why.append("unassigned")
    if any(f not in ans for f in FIELDS): why.append("fields")
    kind = K.get(c, {}).get("kind")
    if (t == "collchk1" and kind not in ("formal", "anchor")) or (t == "collchk1_practice" and kind != "practice"): why.append("item code")
    for w in why: bad[w].append((a, c))
    if why: continue
    if a not in RATERS: notread[a] += 1; continue
    if ans.get("practice") or t == "collchk1_practice": prac[a] += 1; continue
    rows[a][c] = r
for w, name in (("task", "rows are collchk1 or collchk1_practice"), ("annotator", "every row is from annotator 1, 2 or 3"), ("page version", "page version collchk1-<deploy at or after dd60658; collision page unchanged>"),
                ("time", "answered after the v1.1 split, after its page version went live, before the deadline"), ("void", "no void marks"), ("unassigned", "no unassigned marks"), ("fields", f"answer fields present {FIELDS}"), ("item code", "item codes match the key and the task")):
    check(name, not bad[w], f"{len(bad[w])} rows {sorted(bad[w], key=str)[:12]}" if bad[w] else "")
dup = {k: v for k, v in n.items() if v > 1}; check("no duplicate answers (task, annotator, item)", not dup, dup)
off = {a: sorted(answered[a] - ASSIGN[a]) for a in ALL if answered[a] - ASSIGN[a]}; check("every answer is on a clip dispatched to that rater", not off, off)
for a in RATERS:
    miss = sorted((form(a) | set(ANC)) - set(rows[a])); extra = sorted(set(rows[a]) - form(a) - set(ANC))
    check(f"annotator {a}: 20 formal + 4 anchors, all valid", not miss and not extra, {"missing or not valid": miss, "extra": extra} if miss or extra else "")
REG = sorted(c for c in F if set(PAIR[c]) <= set(RATERS)); have = {c: [a for a in PAIR[c] if c in rows[a]] for c in REG}
check(f"each of the {len(REG)} segments has two valid answers, from its two dispatched raters", all(len(v) == 2 for v in have.values()), {c: f"pair {PAIR[c]}, valid {v}" for c, v in have.items() if len(v) != 2})
num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool); pt = lambda p: p is None or (isinstance(p, list) and len(p) == 2 and all(num(v) for v in p))
def shape_ok(c, r):
    """types only, the shapes of the 11-06 rows that the unchanged functions ran on, so a row cannot crash the read after it began. Prints nothing about values."""
    ans = r["answer"]; bl = ans.get("balls"); cf = ans.get("contact_frame")
    return (isinstance(bl, list) and len(bl) == len(K[c]["simulation"]["ball_order_page"]) and all(isinstance(b, dict) and isinstance(b.get("frames"), dict) and all(isinstance(b["frames"].get(f), dict) and pt(b["frames"][f].get("top")) and pt(b["frames"][f].get("bottom")) for f in "AB") for b in bl)
            and (cf is None or (isinstance(cf, int) and not isinstance(cf, bool))) and all(isinstance(ans.get(k), bool) for k in ("contact_unclear", "gap_throughout", "practice")) and (r.get("seconds") is None or num(r["seconds"])))
bshape = sorted((a, c) for a in RATERS for c, r in rows[a].items() if not shape_ok(c, r))
check("answer shapes as on the 11-06 rows (types only: 2 balls, frames A and B, top / bottom null or two numbers, contact frame null or an integer, flags boolean, seconds a number)", not bshape, bshape)
qcf = {a: sorted(c for c, r in rows[a].items() if r.get("qc")) for a in RATERS}
check("the site's qc flag is on exactly the 4 anchors", all(set(v) == set(ANC) for v in qcf.values()), {a: v for a, v in qcf.items() if set(v) != set(ANC)})
pa = [a for a in RATERS if a in (1, 3)]; prior = {a: {} for a in pa}; psha = sha256(PRIOR)
if psha == PRIOR_SHA:
    for l in open(PRIOR):
        r = json.loads(l)
        if r.get("task") == "collchk1" and r.get("annotator") in pa: prior[r["annotator"]][r["item_code"]] = canon(r)
dif = {a: sorted(c for c in set(prior[a]) | set(rows[a]) if c not in rows[a] or c not in prior[a] or canon(rows[a][c]) != prior[a][c]) for a in pa}
if pa: check(f"annotators {pa}: rows equal the ones read on 11-06 (return {PRIOR_SHA[:16]}{', OVERRIDDEN' if PRIOR_SHA != READ_1106 else ''})", psha == PRIOR_SHA and all(len(prior[a]) == 24 for a in pa) and not any(dif.values()),
             "" if psha == PRIOR_SHA and not any(dif.values()) else (f"prior file sha256 {psha[:16]}" if psha != PRIOR_SHA else {a: v for a, v in dif.items() if v}))
base = json.load(open(os.environ.get("COLL_BASE", HERE + "/collchk1_rows_sha_1805.json")))
if 1 in RATERS:
    changed = sorted(c for c, h in base.items() if c not in rows[1] or canon(rows[1][c]) != h)
    check(f"annotator 1's rows equal the first export ({len(base)} hashes)", not changed, changed)

print("\nstructure (no answer value)")
print("  rows by task, annotator, page_ver:", sorted(vers.items(), key=str))
for a in RATERS:
    t = sorted(str(r.get("answered_at")) for r in rows[a].values())
    print(f"  annotator {a}: formal {len(set(rows[a]) & set(F))} of 20, anchors {len(set(rows[a]) & set(ANC))} of 4, practice {prac[a]}; rows with first_at != answered_at (answered again) {reans[a]}; answered {t[0] if t else None} to {t[-1] if t else None}")
if notread: print("  rows of annotators outside this read, not read:", dict(notread))
for p in sorted({PAIR[c] for c in REG}):
    cs = [c for c in REG if PAIR[c] == p]; print(f"  pair {p[0]}+{p[1]}: {len(cs)} segments, both answers valid on {sum(len(have[c]) == 2 for c in cs)}")
    for c in cs: print(f"    {c} {F[c]['task_id']}: valid from {have[c]}" + (f", MISSING {[a for a in p if a not in have[c]]}" if len(have[c]) < 2 else ""))
print(f"  QC bookkeeping: anchors with a valid row {({a: len(set(rows[a]) & set(ANC)) for a in RATERS})} of 4; site qc flag on {({a: len(v) for a, v in qcf.items()})}; the anchor rule is evaluated only in the read (it needs answer values)")
if fails: stop(f"{len(fails)} check(s) failed: {fails}")
if DRYRUN: print("DRY_DONE: structure only, nothing written"); sys.exit(0)

# ---- read once: the output file is created before any answer value is used; a stop or a crash after this line leaves it, so the read cannot run twice
os.makedirs(OUT, exist_ok=True)
try: fd = os.open(OUTF, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
except FileExistsError: stop(f"{OUTF} appeared during the checks")
os.write(fd, f"STARTED {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} return sha256 {sha}. If this is the only line, the read stopped half way: do not rerun, report.\n".encode()); os.close(fd)
def write_out():
    with open(OUTF + ".tmp", "w") as f: f.write("".join(TEE.buf)); f.flush(); os.fsync(f.fileno())
    os.replace(OUTF + ".tmp", OUTF)
sys.excepthook = lambda *e: traceback.print_exception(*e, file=sys.stdout); atexit.register(write_out)
print(f"\nread once: {OUTF} created; everything below uses answer values")
for a in RATERS:
    t = sorted(str(r.get("answered_at")) for r in rows[a].values()); s = [x["seconds"] for x in rows[a].values() if x.get("seconds") is not None]
    print(f"annotator {a}: answered {t[0]} to {t[-1]}, seconds median {np.median(s):.1f}, page_ver {sorted({x['page_ver'] for x in rows[a].values()})}")

# ---- anchors, same rule as daily_qc_collcheck.py
def diam(p):
    return None if not p or not p.get("top") or not p.get("bottom") else float(np.hypot(p["top"][0] - p["bottom"][0], p["top"][1] - p["bottom"][1]))
def anchor_check(code, ans):
    sm = K[code]["simulation"]; fc = sm["sim_contact_frame"]; order = sm["ball_order_page"]; why = []; cf = ans.get("contact_frame")
    if ans.get("contact_unclear") or cf is None: why.append("contact cannot tell")
    elif abs(cf - fc) > 1: why.append(f"contact {cf} vs sim {fc}")
    for b, bl in enumerate(ans.get("balls") or []):
        for f in ("A", "B"):
            d = diam((bl.get("frames") or {}).get(f)); truth = sm["sim_proj_diam_px"][order[b]][f]
            if d is None: why.append(f"ball {b + 1} frame {f} missing")
            elif abs(d / truth - 1) > 0.05: why.append(f"ball {b + 1} frame {f} off {100 * abs(d / truth - 1):.1f}%")
    return why
qual = {}
for a in RATERS:
    W = {c: anchor_check(c, rows[a][c]["answer"]) for c in ANC}; qual[a] = not any(W.values())
    check(f"annotator {a} anchors qualified (contact within 1 frame of the simulation, each diameter within 5 %, a missing item fails)", qual[a], {c: w for c, w in W.items() if w} or "")
if not all(qual.values()): stop(f"annotator(s) {[a for a in RATERS if not qual[a]]} not qualified on the registered anchor rule: answers not used (spec section 4), so the registered 30 x 2 read cannot be made (D-563 addendum 3: report to the authors)")

# ---- per rater, per segment
def seg(c, ans):
    order = K[c]["simulation"]["ball_order_page"]; d = {}
    for k, bl in enumerate(ans.get("balls") or []):
        v = [x for x in (diam((bl.get("frames") or {}).get(f)) for f in ("A", "B")) if x]
        if v: d[order[k]] = float(np.mean(v))
    return {"d": d, "cf": None if ans.get("contact_unclear") or ans.get("contact_frame") is None else int(ans["contact_frame"]), "tick": bool(ans.get("gap_throughout"))}
SEG = {a: {c: seg(c, rows[a][c]["answer"]) for c in rows[a] if c in F} for a in RATERS}
G = {c: gap(v) for c, v in F.items()}
known = lambda c: bool(G[c]) and G[c]["above"] is not None
above = lambda c: known(c) and G[c]["above"]
passed = lambda c: bool(pc.get(F[c]["video_id"], {}).get("m014_pass"))
def read_seg(c, who, need_both):
    """Registered aggregation: two raters are averaged, a diameter gap over 10 % or a frame gap over 2 drops that item. need_both=True: an item without both raters drops too."""
    S = [SEG[a][c] for a in who]; m = F[c]["measurer"]; sim = F[c]["simulation"]; o = {"r": None, "r_why": None, "d": None, "d_why": None, "one_ball": False, "sim_r": None, "sim_d": None, "tc_d": None, "kc_d": None}; rs = []; srs = []
    for b, md in m["diam_px"].items():
        ds = [s["d"][b] for s in S if b in s["d"]]
        if not ds or (need_both and len(ds) < 2): o["one_ball"] = True; continue
        if len(ds) == 2 and abs(ds[0] - ds[1]) / np.mean(ds) > 0.10: o["r_why"] = "raters differ over 10 %"; rs = []; break
        rs.append(md / np.mean(ds)); srs.append(sim["sim_proj_diam_px"][b]["median"] / np.mean(ds))
    if rs: o["r"] = float(np.mean(rs)); o["sim_r"] = float(np.mean(srs)); o["one_ball"] = o["one_ball"] and len(rs) == 1
    elif not o["r_why"]: o["r_why"] = "no ball readable"
    cf = [s["cf"] for s in S if s["cf"] is not None]; t = m.get("contact_t_s")
    if not cf or (need_both and len(cf) < 2): o["d_why"] = "cannot tell"
    elif len(cf) == 2 and abs(cf[0] - cf[1]) > 2: o["d_why"] = "raters differ over 2 frames"
    else:
        h = math.floor(float(np.mean(cf)) + 0.5); o["sim_d"] = sim["sim_contact_frame"] - h     # rounded half up
        if t is None: o["d_why"] = "measurer has no contact time"
        else:
            o["d"] = math.ceil(t * 16) - h; o["tc_d"] = t * 16 - h
            if m.get("kc_first_displaced_frame_derived") is not None: o["kc_d"] = m["kc_first_displaced_frame_derived"] - h
    return o
def ci_median(x):
    x = np.array(x, float); m = np.median(x[np.random.default_rng(0).integers(0, len(x), (10000, len(x)))], axis=1); return np.percentile(m, [2.5, 97.5])
def block(name, codes, need_both=False, judged=False):
    """judged=True only for the registered block: the line verdict is printed there and nowhere else."""
    O = {c: read_seg(c, [a for a in RATERS if c in SEG[a]], need_both) for c in codes}
    R = [o["r"] for o in O.values() if o["r"] is not None]; D = [o["d"] for o in O.values() if o["d"] is not None]
    wr = collections.Counter(o["r_why"] for o in O.values() if o["r"] is None); wd = collections.Counter(o["d_why"] for o in O.values() if o["d"] is None); res = {"r": None, "d": None}
    print(f"\n{name}: {len(codes)} segments")
    if R:
        lo, hi = ci_median(R); med = float(np.median(R)); res["r"] = bool(0.97 <= med <= 1.03 and lo >= 0.95 and hi <= 1.05); res.update(n_r=len(R), r_median=med, r_lo=float(lo), r_hi=float(hi))
        print(f"  r = measurer / human, n {len(R)} (one ball only {sum(o['one_ball'] for o in O.values())}), median {med:.3f}, 95 % {lo:.3f} to {hi:.3f}" + (f", line {'met' if res['r'] else 'not met'}" if judged else "") + f"; approach_speed bias 1/r - 1 = {100 * (1 / med - 1):+.1f}%; dropped {dict(wr)}")
        print(f"  simulation / human diameter, median {np.median([o['sim_r'] for o in O.values() if o['sim_r'] is not None]):.3f}")
    else: print(f"  r: none, dropped {dict(wr)}")
    if D:
        ok = 100 * float(np.mean(np.abs(D) <= 1)); res["d"] = ok >= 80; res.update(n_d=len(D), d_within1_pct=ok)
        print(f"  delta = measurer - human frame, n {len(D)}, median {np.median(D):g}, |delta| <= 1: {sum(abs(x) <= 1 for x in D)} of {len(D)} = {ok:.1f}%" + (f", line {'met' if res['d'] else 'not met'}" if judged else "") + f"; values {sorted(collections.Counter(D).items())}; dropped {dict(wd)}")
        print(f"  tc x 16 - human median {np.median([o['tc_d'] for o in O.values() if o['tc_d'] is not None]):.2f}; simulation frame - human median {np.median([o['sim_d'] for o in O.values() if o['sim_d'] is not None]):g}; kc - human n {sum(o['kc_d'] is not None for o in O.values())}")
    else: print(f"  delta: none, dropped {dict(wd)}")
    return O, res
def group(name, O, codes):
    R = [O[c]["r"] for c in codes if O[c]["r"] is not None]; D = [O[c]["d"] for c in codes if O[c]["d"] is not None]; ok = 100 * float(np.mean(np.abs(D) <= 1)) if D else float("nan")
    print(f"  {name}: {len(codes)} segments; r median {np.median(R) if R else float('nan'):.3f} (n {len(R)}); delta median {np.median(D) if D else float('nan'):g}, |delta| <= 1 {ok:.1f}% (n {len(D)})" + ("; at least 10 segments and under 80 %: this group cannot say no bias detected" if len(codes) >= 10 and D and ok < 80 else ""))
def red(name, num_codes, den_codes):
    n = [c for c in num_codes if above(c)]; u = [c for c in num_codes if not known(c)]; d = len(den_codes); hit = d and (len(n) + len(u)) / d >= 0.10
    print(f"  {name}: {len(n)} of {d} passed = {100 * len(n) / max(d, 1):.1f}%; gap unknown {len(u)}, upper bound {100 * (len(n) + len(u)) / max(d, 1):.1f}%" + (" <-- AT THE 10 % LINE, tell the authors" if hit else "") + f"; clips {[F[c]['video_id'] for c in n]}, unknown {[F[c]['video_id'] for c in u]}")
    return bool(hit)

union = sorted(set().union(*[set(SEG[a]) for a in RATERS])); only = {a: sorted(SEG[a]) for a in RATERS}
print(f"\ndesign 30 segments x 2 raters; here: registered block {len(REG)} (arms {dict(collections.Counter(F[c]['arm'] for c in REG))}, kinds {dict(collections.Counter(F[c]['phenomenon'] for c in REG))}, pairs {dict(collections.Counter(PAIR[c] for c in REG))}), union {len(union)}")
print("\nthe registered read: each segment by its two dispatched raters (spec section 4, D-563); the lines are judged here and only here")
reg, reg_res = block("registered, two dispatched raters per segment", REG, need_both=True, judged=True)
print("\ndescriptive blocks, no line judged on them")
block("union, two raters where there are two", union)
for a in RATERS: block(f"annotator {a} alone", only[a])
print("\nD-455 groups on the registered block (r and delta from that block)")
tk = lambda c: [SEG[a][c]["tick"] for a in PAIR[c]]
bb = [c for c in REG if all(tk(c))]; nn = [c for c in REG if not any(tk(c))]; sp = [c for c in REG if any(tk(c)) and not all(tk(c))]
group("both ticked", reg, bb); group("neither ticked", reg, nn); group("one ticked", reg, sp)
print("each rater alone, ticked or not (the frame means a different thing in each, so kept apart)")
for a in RATERS:
    O = {c: read_seg(c, [a], False) for c in only[a]}; group(f"annotator {a} ticked", O, [c for c in only[a] if SEG[a][c]["tick"]]); group(f"annotator {a} not ticked", O, [c for c in only[a] if not SEG[a][c]["tick"]])
print("\nticks")
for a in RATERS:
    sel = only[a]; tk_ = [c for c in sel if SEG[a][c]["tick"]]; print(f"  annotator {a}: {len(tk_)} of {len(sel)}; passed m0.1.4 {sum(passed(c) for c in tk_)} of {sum(passed(c) for c in sel)}; did not pass {sum(not passed(c) for c in tk_)} of {sum(not passed(c) for c in sel)}" + ("  (ticked everything: the tick does not separate one segment from another)" if len(tk_) == len(sel) else ""))
for a in RATERS: print(f"  annotator {a} anchors (true collisions, the D-455 baseline): ticked {sum(bool(rows[a][c]['answer'].get('gap_throughout')) for c in ANC)} of 4")
print("\nD-455 line: ticked, passed m0.1.4, closest-frame gap above one frame's motion. Line 10 % of passed segments")
P = lambda codes: [c for c in codes if passed(c)]
hits = [red("registered, both ticked", P(bb), P(REG))] + [red(f"annotator {a} alone", P([c for c in only[a] if SEG[a][c]["tick"]]), P(only[a])) for a in RATERS] + [red("union, either ticked", P([c for c in union if any(c in SEG[a] and SEG[a][c]["tick"] for a in RATERS)]), P(union))]
red("no rater, tracks only (the ceiling for any tick pattern)", P(sorted(F)), P(sorted(F)))
print("  reading that reached the line:", any(hits))
print("\nraters on the registered block: frame gap", sorted(collections.Counter(abs(SEG[PAIR[c][0]][c]["cf"] - SEG[PAIR[c][1]][c]["cf"]) for c in REG if SEG[PAIR[c][0]][c]["cf"] is not None and SEG[PAIR[c][1]][c]["cf"] is not None).items()), "; contact cannot tell", {a: sum(SEG[a][c]["cf"] is None for c in only[a]) for a in RATERS})
full = len(REG) == 30 and RATERS == ALL and not OVR
print(f"\nlines, registered thresholds, {len(REG)} segments: r {reg_res['r']}, delta {reg_res['d']}" + ("; this is the registered 30 x 2 read" if full else f"; NOT the registered 30 x 2 read (raters {RATERS}" + (f", overrides {OVR}" if OVR else "") + ")"))
print("RESULT", json.dumps({"return_sha256": sha, "segments": len(REG), "registered_30x2": full, **reg_res, "d455_line_reached": any(hits)}, sort_keys=True))
print("READ_THREE_RATER_DONE")
