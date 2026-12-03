#!/usr/bin/env python3
"""read111.py: EXP-111 (showcase tasks) reader. Validates the runner's per-task table against the raw files,
recomputes the text-to-video pick, and filters the tasks that may be shown., 2026-11-12.

Rules = exp/queue/EXP-111.md sec. 3 (approved before the run; not changed here):
  3.2  ours may be shown only if m014_pass, gate and pass_e are all true on the delivered clip. No rerun, no reseed.
  3.3  text-to-video: only the clip the rule picks (highest judge score among k = 1..8, real ties -> lowest k).
       A missing / null / out-of-range score is a failure of the task's pick, never a default.
  3.6  no comparison, no test. Counts go to the supplement only (3.5).

Usage (cwd anywhere):
  E111_DRY=1 python3 -I -B read111.py   self-test on stored EXP-052 Unseen records (EXP-083, EXP-052 t2v, EXP-106)
  python3 -I -B read111.py              real: exp/results/EXP-111/per_task.jsonl + CK/EXP-111 raw files
  E111_OUT=<dir> overrides the output directory (default: out/ next to this file; dry: out_dry/).
Writes: eligible.jsonl, manifest.jsonl (input of sheets111.py), read111.txt.  Exit 0 ok, 2 validation failures.

Per-task row expected from the runner (one json per line):
  {"task_id", "phenomenon",
   "ours": {"episode", "video": <delivered video id | null>, "calls": int,
            "m014_pass": bool|null, "gate": bool|null, "pass_e": bool|null, "pass_e_category": str|null,
            "bill": [{"quantity", "prompt", "sim", "measured"}, ...]},
   "t2v":  {"scores": {"1": int, ..., "8": int}, "pick": "<task>__t2v<k>", "pick_score": int, "n_tied": int,
            "pick_meas": <measurement row of the picked clip | null>}}
"""
import collections, glob, json, os, re, sys, tarfile

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
HERE = os.path.dirname(os.path.abspath(__file__))
DRY = os.environ.get("E111_DRY") == "1"
OUT = os.environ.get("E111_OUT") or os.path.join(HERE, "out_dry" if DRY else "out")
SMIN, SMAX, K = 1, 10, 8          # judge scale of selector_vlm.md (0 or null = failure, D-199 add.)
FAM = {"free_fall": "free fall", "projectile": "projectile", "bounce": "bounce", "pendulum": "pendulum",
       "collision": "collision", "collision_then_fall": "collision then fall"}


class Bad(Exception):
    pass


def pick_t2v(task, rows):
    """rows: [{video_id, vlm_score, error?}] of one task -> (picked video id, score, number tied, {k: score})."""
    by_k = {}
    for r in rows:
        m = re.fullmatch(re.escape(task) + r"__t2v(\d+)", str(r.get("video_id")))
        if not m:
            raise Bad(f"{task}: video id {r.get('video_id')!r} is not <task>__t2v<k>")
        k = int(m.group(1))
        if k in by_k:
            raise Bad(f"{task}: k = {k} scored twice")
        s = r.get("vlm_score")
        if r.get("error"):
            raise Bad(f"{task}: k = {k} has an error field: {str(r['error'])[:80]}")
        if isinstance(s, bool) or not isinstance(s, int) or not (SMIN <= s <= SMAX):
            raise Bad(f"{task}: k = {k} score {s!r} is not an integer in {SMIN}..{SMAX}")
        by_k[k] = s
    if sorted(by_k) != list(range(1, K + 1)):
        raise Bad(f"{task}: scored k = {sorted(by_k)}, expected 1..{K}")
    top = max(by_k.values())
    tied = sorted(k for k, s in by_k.items() if s == top)
    return f"{task}__t2v{tied[0]}", top, len(tied), by_k


def three(o):
    """ours block -> (eligible, reason). Flags must be real booleans once a clip was delivered."""
    if o.get("video") is None:
        return False, "no delivered clip"
    miss = [f for f in ("m014_pass", "gate", "pass_e") if not isinstance(o.get(f), bool)]
    if miss:
        raise Bad(f"delivered clip {o['video']} has non-boolean {miss}")
    failed = [f for f in ("m014_pass", "gate", "pass_e") if not o[f]]
    return (not failed), ("all three pass" if not failed else "fails " + ", ".join(failed))


def check_rows(rows, ids, raw_scores, phen, verify, errs):
    """Shared by dry and real. Returns the per-task result list; appends every problem to errs."""
    got = [r.get("task_id") for r in rows]
    if len(got) != len(set(got)):
        errs.append(f"duplicate task ids in the per-task table: {[t for t, n in collections.Counter(got).items() if n > 1][:5]}")
    if set(got) != set(ids):
        errs.append(f"task ids differ from the task list: missing {sorted(set(ids) - set(got))[:5]}, extra {sorted(set(got) - set(ids))[:5]}")
    res = []
    for r in rows:
        t = r.get("task_id"); o = r.get("ours") or {}; v = r.get("t2v") or {}
        d = {"task": t, "phenomenon": r.get("phenomenon"), "ours_video": o.get("video"), "calls": o.get("calls"),
             "ours_file": os.path.basename(o.get("clip_file") or "") or None,  # 2026-11-12: delivered file name (first_cache-* on calls=1)
             "eligible": False, "why": None, "t2v_pick": None, "t2v_score": None, "t2v_tied": None, "t2v_ok": False}
        if t in phen and r.get("phenomenon") != phen[t]:
            errs.append(f"{t}: phenomenon {r.get('phenomenon')!r} differs from the task file ({phen[t]!r})")
        try:
            d["eligible"], d["why"] = three(o)
        except Bad as e:
            errs.append(f"{t}: {e}"); d["why"] = "invalid row"
        if o.get("video") is not None:
            c = o.get("calls")
            if isinstance(c, bool) or not isinstance(c, int) or not (1 <= c <= 8):
                errs.append(f"{t}: calls {c!r} is not an integer in 1..8")
            if not str(o["video"]).startswith(str(t) + "-"):
                errs.append(f"{t}: delivered video id {o['video']!r} does not belong to this task")
            if verify is not None:                       # join on the delivered video id, never on the task
                vr = verify.get(o["video"])
                if vr is None:
                    errs.append(f"{t}: delivered video {o['video']} has no verified row")
                elif vr.get("pass_e") is not o.get("pass_e"):
                    errs.append(f"{t}: pass_e {o.get('pass_e')!r} differs from the verified row ({vr.get('pass_e')!r}) for {o['video']}")
        try:
            raw = raw_scores.get(t)
            if raw is None:
                raise Bad(f"{t}: no raw judge rows")
            pk, top, ntied, by_k = pick_t2v(t, raw)
            d.update(t2v_pick=pk, t2v_score=top, t2v_tied=ntied, t2v_ok=True, t2v_scores=[by_k[k] for k in range(1, K + 1)])
            rep = {int(k): s for k, s in (v.get("scores") or {}).items()}
            if rep != by_k:
                errs.append(f"{t}: scores in the per-task table differ from the raw judge rows")
            rp = v.get("pick")
            if isinstance(rp, int) and not isinstance(rp, bool):
                rp = f"{t}__t2v{rp}"  # writes the pick as the integer k (2026-11-12, format only)
            if rp != pk:
                errs.append(f"{t}: reported pick {v.get('pick')!r} differs from the rule's pick {pk}")
            if v.get("n_tied") not in (None, ntied):
                errs.append(f"{t}: reported n_tied {v.get('n_tied')!r} differs from {ntied}")
            pm = v.get("pick_meas")
            if pm is not None and pm.get("video_id") != pk:
                errs.append(f"{t}: pick_meas is the row of {pm.get('video_id')!r}, not of the pick {pk}")
            d["t2v_meas"] = pm
        except Bad as e:
            errs.append(str(e))
        d["bill"] = o.get("bill")
        res.append(d)
    return res


def write_out(res, errs, srcs, extra_lines):
    os.makedirs(OUT, exist_ok=True)
    fam = lambda d: FAM.get(d["phenomenon"], str(d["phenomenon"]))
    lines = [f"read111 {'DRY (EXP-052 Unseen records, self-test)' if DRY else 'EXP-111 showcase tasks'}", ""]
    lines.append(f"{'phenomenon':22s} {'tasks':>5s} {'deliv':>5s} {'m014':>5s} {'gate':>5s} {'verif':>5s} {'all 3':>5s} {'t2v ok':>6s}")
    by = collections.defaultdict(list)
    for d in res:
        by[fam(d)].append(d)
    tot = collections.Counter()
    for f in sorted(by):
        ds = by[f]
        row = {"tasks": len(ds), "deliv": sum(d["ours_video"] is not None for d in ds),
               "m014": sum(bool(d.get("_m014")) for d in ds), "gate": sum(bool(d.get("_gate")) for d in ds),
               "verif": sum(bool(d.get("_pe")) for d in ds), "all3": sum(d["eligible"] for d in ds), "t2v": sum(d["t2v_ok"] for d in ds)}
        tot.update(row)
        lines.append(f"{f:22s} {row['tasks']:5d} {row['deliv']:5d} {row['m014']:5d} {row['gate']:5d} {row['verif']:5d} {row['all3']:5d} {row['t2v']:6d}")
    lines.append(f"{'all':22s} {tot['tasks']:5d} {tot['deliv']:5d} {tot['m014']:5d} {tot['gate']:5d} {tot['verif']:5d} {tot['all3']:5d} {tot['t2v']:6d}")
    show = [d for d in res if d["eligible"] and d["t2v_ok"]]
    lines += ["", f"may be shown (ours passes all three and the text-to-video pick is valid): {len(show)} of {len(res)}",
              f"judge score of the picked text-to-video clip: {dict(sorted(collections.Counter(d['t2v_score'] for d in res if d['t2v_ok']).items()))}",
              f"picks decided by the tie rule (two or more clips at the top score): {sum(1 for d in res if d['t2v_ok'] and d['t2v_tied'] > 1)}",
              ""] + extra_lines + ["", f"validation problems: {len(errs)}"] + ["  " + e for e in errs[:200]]
    with open(os.path.join(OUT, "eligible.jsonl.tmp"), "w") as f:
        for d in show:
            f.write(json.dumps({k: v for k, v in d.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
    os.replace(os.path.join(OUT, "eligible.jsonl.tmp"), os.path.join(OUT, "eligible.jsonl"))
    with open(os.path.join(OUT, "manifest.jsonl.tmp"), "w") as f:
        for d in show:
            f.write(json.dumps({"task": d["task"], "family": fam(d), "ours_member": d.get("ours_file") or d["ours_video"] + ".mp4", "ours_tars": srcs["ours"],
                                "t2v_member": f"videos/{d['t2v_pick']}.mp4", "t2v_tars": srcs["t2v"], "t2v_score": d["t2v_score"],
                                "t2v_tied": d["t2v_tied"], "calls": d["calls"], "min_px": d.get("min_px")}, ensure_ascii=False) + "\n")
    os.replace(os.path.join(OUT, "manifest.jsonl.tmp"), os.path.join(OUT, "manifest.jsonl"))
    txt = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "read111.txt.tmp"), "w") as f:
        f.write(txt)
    os.replace(os.path.join(OUT, "read111.txt.tmp"), os.path.join(OUT, "read111.txt"))
    print(txt)
    print("wrote", OUT)


def self_test():
    """The reader must refuse what the spec refuses. Run in both modes before anything is read."""
    T = "X-show-0000"
    ok = [{"video_id": f"{T}__t2v{k}", "vlm_score": s} for k, s in zip(range(1, 9), [2, 5, 1, 5, 3, 1, 1, 4])]
    assert pick_t2v(T, ok)[:3] == (f"{T}__t2v2", 5, 2), "tie must go to the lowest k"
    for name, rows in [("7 clips", ok[:7]), ("null score", ok[:7] + [{"video_id": f"{T}__t2v8", "vlm_score": None}]),
                       ("score 0", ok[:7] + [{"video_id": f"{T}__t2v8", "vlm_score": 0}]),
                       ("score 11", ok[:7] + [{"video_id": f"{T}__t2v8", "vlm_score": 11}]),
                       ("bool score", ok[:7] + [{"video_id": f"{T}__t2v8", "vlm_score": True}]),
                       ("duplicate k", ok[:7] + [{"video_id": f"{T}__t2v7", "vlm_score": 3}]),
                       ("error field", ok[:7] + [{"video_id": f"{T}__t2v8", "vlm_score": 3, "error": "timeout"}]),
                       ("other task", ok[:7] + [{"video_id": "Y-show-0001__t2v8", "vlm_score": 3}])]:
        try:
            pick_t2v(T, rows)
        except Bad:
            continue
        raise AssertionError(f"pick_t2v accepted: {name}")
    assert three({"video": None}) == (False, "no delivered clip")
    assert three({"video": "v", "m014_pass": True, "gate": True, "pass_e": True})[0] is True
    assert three({"video": "v", "m014_pass": True, "gate": True, "pass_e": False}) == (False, "fails pass_e")
    for o in ({"video": "v", "m014_pass": True, "gate": True}, {"video": "v", "m014_pass": 1, "gate": True, "pass_e": True},
              {"video": "v", "m014_pass": True, "gate": None, "pass_e": True}):
        try:
            three(o)
        except Bad:
            continue
        raise AssertionError(f"three() accepted {o}")
    # the table checker must flag a wrong reported pick, a swapped verified row and a missing task
    raw = {T: ok}
    good = {"task_id": T, "phenomenon": "bounce", "ours": {"video": f"{T}-ep-v01", "calls": 2, "m014_pass": True, "gate": True, "pass_e": True},
            "t2v": {"scores": {str(k): r["vlm_score"] for k, r in zip(range(1, 9), ok)}, "pick": f"{T}__t2v2", "n_tied": 2}}
    e = []; check_rows([good], [T], raw, {T: "bounce"}, {f"{T}-ep-v01": {"pass_e": True}}, e); assert not e, e
    r = json.loads(json.dumps(good)); r["t2v"]["pick"] = 2; e = []
    check_rows([r], [T], raw, {T: "bounce"}, {f"{T}-ep-v01": {"pass_e": True}}, e); assert not e, e
    for name, mut, ver in [("wrong pick", lambda r: r["t2v"].update(pick=f"{T}__t2v4"), {f"{T}-ep-v01": {"pass_e": True}}),
                           ("wrong integer pick", lambda r: r["t2v"].update(pick=4), {f"{T}-ep-v01": {"pass_e": True}}),
                           ("verified row differs", lambda r: None, {f"{T}-ep-v01": {"pass_e": False}}),
                           ("verified row of another clip only", lambda r: None, {f"{T}-ep-v02": {"pass_e": True}}),
                           ("scores differ", lambda r: r["t2v"]["scores"].update({"3": 9}), {f"{T}-ep-v01": {"pass_e": True}}),
                           ("calls 9", lambda r: r["ours"].update(calls=9), {f"{T}-ep-v01": {"pass_e": True}}),
                           ("phenomenon", lambda r: r.update(phenomenon="pendulum"), {f"{T}-ep-v01": {"pass_e": True}})]:
        r = json.loads(json.dumps(good)); mut(r); e = []
        check_rows([r], [T], raw, {T: "bounce"}, ver, e)
        assert e, f"check_rows missed: {name}"
    e = []; check_rows([good], [T, "Z-show-0001"], raw, {T: "bounce"}, None, e); assert e, "missing task not flagged"
    print("self-test ok (pick rule, three-check rule, table checks)")


def dry():
    """Build per-task rows from stored Unseen records and push them through the same checks."""
    ours = {}
    for l in open(f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl"):
        r = json.loads(l)
        if r.get("row") == "Reconciliation (Unseen)":
            assert r["task"] not in ours, r["task"]
            ours[r["task"]] = r
    raw = collections.defaultdict(list)
    for l in open(f"{CK}/EXP-052/t2v/vlm_scores.jsonl"):
        r = json.loads(l); raw[r["task_id"]].append(r)
    rec = {json.loads(l)["task_id"]: json.loads(l) for l in open(f"{PV}/exp/results/EXP-106/t2v_test3_picks.jsonl")}
    P = {"P1": "free_fall", "P2": "projectile", "P3": "bounce", "P4": "pendulum", "P5": "collision", "C3": "collision_then_fall"}
    ids = sorted(ours)
    rows = []
    for t in ids:
        r = ours[t]
        pk = rec.get(t, {}).get("vlm_pick") or [None]
        sc = {str(int(x["video_id"].rsplit("__t2v", 1)[1])): x["vlm_score"] for x in raw.get(t, [])}
        rows.append({"task_id": t, "phenomenon": P[t.split("-")[0]],
                     "ours": {"episode": r.get("episode"), "video": r.get("video"), "calls": int(str(r["video"]).rsplit("-v", 1)[1]) if r.get("video") else None,
                              "m014_pass": r.get("m014_pass"), "gate": r.get("gate"), "pass_e": r.get("pass_e"), "bill": None},
                     "t2v": {"scores": sc, "pick": pk[0], "n_tied": len(pk), "pick_meas": None}})
    errs = []
    res = check_rows(rows, ids, raw, {t: P[t.split("-")[0]] for t in ids}, None, errs)
    by = {d["task"]: d for d in res}
    for d, r in zip(res, rows):
        d["_m014"], d["_gate"], d["_pe"] = (r["ours"].get(k) for k in ("m014_pass", "gate", "pass_e"))
    a, b = by["P3-test3-0043"], by["P4-test3-0025"]
    assert a["eligible"] is False and a["why"] == "fails pass_e", a
    assert b["eligible"] is True, b
    extra = [f"known cases: P3-test3-0043 -> {a['why']} (expected: fails pass_e); P4-test3-0025 -> {b['why']}, pick {b['t2v_pick']} score {b['t2v_score']}",
             f"picks recomputed from the raw judge rows equal EXP-106's stored first pick on {sum(1 for d in res if d['t2v_ok'])} tasks (mismatches are listed as problems)"]
    write_out(res, errs, {"ours": [f"{CK}/EXP-083/stage_unseen/clips.tar"], "t2v": [f"{CK}/EXP-052/t2v/t2v_*_videos.tar"]}, extra)
    return 2 if errs else 0


def real():
    E = f"{CK}/EXP-111"
    tl = [json.loads(l) for l in open(f"{PV}/data/physspec/showcase_v1/task_list.jsonl")]
    ids = [t["task_id"] for t in tl]
    assert len(ids) == 60 and len(set(ids)) == 60, len(ids)
    phen = {}
    for t in ids:
        v = json.load(open(f"{PV}/data/physspec/showcase_v1/visible/showcase_v1/{t}.json"))
        phen[t] = v["phenomenon"]
    raw = collections.defaultdict(list)
    files = sorted(glob.glob(f"{E}/t2v/vlm_scores_[0-9].jsonl"))
    if len(files) != 3:
        sys.exit(f"expected 3 judge score files, found {len(files)}")
    seen = set()
    for f in files:
        for l in open(f):
            r = json.loads(l)
            if r["video_id"] in seen:
                sys.exit(f"video {r['video_id']} scored in two files")
            seen.add(r["video_id"]); raw[r["task_id"]].append(r)
    items = {json.loads(l)["video_id"] for l in open(f"{E}/t2v/t2v_show_items.jsonl")}
    errs = []
    if seen != items:
        errs.append(f"judge rows cover {len(seen)} clips, the item list has {len(items)}; missing {sorted(items - seen)[:5]}")
    verify = {}
    for f in sorted(glob.glob(f"{E}/verify/*.jsonl")):
        for l in open(f):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if "pass_e" in r and r.get("video"):
                if r["video"] in verify and verify[r["video"]].get("pass_e") is not r.get("pass_e"):
                    errs.append(f"video {r['video']} has two verified rows that disagree ({os.path.basename(f)})")
                verify[r["video"]] = r
    if not verify:
        sys.exit("no verified rows under CK/EXP-111/verify/: the three-check filter cannot be confirmed; not reading")
    rows = [json.loads(l) for l in open(f"{PV}/exp/results/EXP-111/per_task.jsonl")]
    res = check_rows(rows, ids, raw, phen, verify, errs)
    mp = {t["task_id"]: t.get("min_px") for t in tl}
    for d, r in zip(res, rows):
        o = r.get("ours") or {}
        d["_m014"], d["_gate"], d["_pe"] = o.get("m014_pass"), o.get("gate"), o.get("pass_e")
        d["min_px"] = mp.get(d["task"])
    extra = [f"judge files: {[os.path.basename(f) for f in files]}; verified rows: {len(verify)} videos"]
    write_out(res, errs, {"ours": [f"{E}/sync/*.tar"], "t2v": [f"{E}/t2v/t2v_*_videos.tar"]}, extra)
    return 2 if errs else 0


if __name__ == "__main__":
    self_test()
    sys.exit(dry() if DRY else real())
