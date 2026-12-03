#!/usr/bin/env python3
"""EXP-037b post-hoc semantic audit (exploratory, not a registered readout).

Read-only over exp/results/EXP-037b/final and <RUNS_ROOT>/EXP-037b episodes.
Writes only into this script's directory.

  python3 -I semantic_audit.py extract   -> extract.json + extract_dump.txt (for hand labelling)
  python3 -I semantic_audit.py build     -> audit.jsonl + semantic_audit.md (merges labels.json)
"""
import csv, json, os, re, sys

ROOT = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
FINAL = f"{ROOT}/exp/results/EXP-037b/final"
CK = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-037b")
OUT = os.path.dirname(os.path.abspath(__file__))
ARMS_EVAL = ["restricted", "sim_only_v2", "t2v8", "t2v1"]

# strings in tool returns that we count as a measurement-interface failure
MEAS_PATTERNS = [
    ("cc_radius", re.compile(r"needs a dynamic object with id '[^']+'( and a radius)?")),
    ("unmeasurable", re.compile(r'"status": "unmeasurable"')),
    ("not_measured", re.compile(r'"status": "not measured"')),
    ("found_fewer", re.compile(r"found fewer than \d+ of")),
    ("lost", re.compile(r"object lost in most frames")),
    ("empty_recon", re.compile(r'"reconciliation": \[\]')),
]
SIM_NC = re.compile(r"key quantities not computable from simulation: (\[[^\]]*\])[^\"]*")
SIM_REFUSE = re.compile(r"no measurable event in your simulation[^\"]*")
SIM_NOFIT = re.compile(r"fit problem: no fit for phenomenon")


def load_json(p):
    with open(p) as f:
        return json.load(f)


def parse_obj(text):
    try:
        return json.loads(text)
    except Exception:
        i = text.find("{")
        if i < 0:
            return None
        try:
            return json.JSONDecoder().raw_decode(text[i:])[0]
        except Exception:
            return None


def texts_of(msg):
    c = msg.get("content")
    if isinstance(c, str):
        return [c]
    return [x.get("text", "") for x in (c or []) if x.get("type") == "text"]


# ---------------------------------------------------------------- scores
def read_scores():
    sc = {a: {} for a in ARMS_EVAL}
    for a in ARMS_EVAL:
        idx = load_json(f"{FINAL}/eval/{a}/index.json")["index"]
        for bench in ("vp2", "vcon"):
            for metric in ("sa", "pc"):
                p = f"{FINAL}/eval/{a}/{bench}.{metric}.csv"
                rows = list(csv.reader(open(p)))
                if bench == "vp2":
                    hdr = rows[0]
                    for r in rows[1:]:
                        d = dict(zip(hdr, r))
                        tid = os.path.basename(d["videopath"]).replace(".mp4", "")
                        v = float(d["score"])
                        sc[a].setdefault(tid, {})[metric] = v
                        sc[a][tid][metric + "_pass"] = v >= 4
                        sc[a][tid]["bench"] = "vp2"
                else:
                    for r in rows:
                        tid = os.path.basename(r[0]).replace(".mp4", "")
                        v = float(r[2])
                        sc[a].setdefault(tid, {})[metric] = v
                        sc[a][tid][metric + "_pass"] = v >= 0.5
                        sc[a][tid]["bench"] = "vcon"
        # missing clips (sim_only_v2 none): PC = SA = 0 per D-276 add. 12
        for l in open(f"{ROOT}/exp/results/EXP-037/b/list31.jsonl"):
            t = json.loads(l)
            tid = t["caption_id"]
            if tid not in sc[a]:
                bench = "vp2" if t["source"] == "videophy2_test" else "vcon"
                sc[a][tid] = {"bench": bench, "sa": None, "pc": None,
                              "sa_pass": False, "pc_pass": False, "missing": True}
    return sc


# ---------------------------------------------------------------- programs
def r3(v):
    if isinstance(v, (list, tuple)):
        return [r3(x) for x in v]
    if isinstance(v, float):
        return round(v, 3)
    return v


def obj_sig(o):
    return {"id": o.get("id"), "shape": o.get("shape"), "query": o.get("query"),
            "size": r3(o.get("size")), "radius_top": o.get("radius"),
            "static": bool(o.get("static")), "mass": o.get("mass"),
            "appearance": o.get("appearance"),
            "pos": r3((o.get("init") or {}).get("pos")),
            "vel": r3((o.get("init") or {}).get("vel")),
            "angvel": r3((o.get("init") or {}).get("angvel")),
            "orient": r3((o.get("init") or {}).get("orient_deg"))}


def scene_summary(scene, sim=None):
    if not scene:
        return None
    s = {"objects": [obj_sig(o) for o in scene.get("objects", [])],
         "constraints": scene.get("constraints") or [],
         "prompt": scene.get("prompt"),
         "environment": (scene.get("world") or {}).get("environment"),
         "ground": ((scene.get("world") or {}).get("ground") or {}).get("material")}
    if sim:
        ev = sim.get("events") or []
        s["events"] = [(tuple(e.get("pair", [])), round(e.get("t", 0), 2)) for e in ev[:12]]
        s["n_events"] = len(ev)
        s["key_quantities"] = r3(sim.get("key_quantities"))
    return s


def shapes_of(scene):
    return tuple(sorted((o.get("id"), o.get("shape"), bool(o.get("static")))
                        for o in scene.get("objects", [])))


def dyn_shapes(scene):
    return tuple(sorted((o.get("id"), o.get("shape"))
                        for o in scene.get("objects", []) if not o.get("static")))


def episode(arm_dir, ep_id, pick_vid):
    d = f"{CK}/{arm_dir}/episodes/{ep_id}"
    task = load_json(f"{d}/task.json")
    state = load_json(f"{d}/state.json")
    bill = load_json(f"{d}/bill.json") if os.path.exists(f"{d}/bill.json") else {}
    tr = load_json(f"{d}/transcript.json")
    steps = []  # chronological tool interactions
    for i, m in enumerate(tr):
        if m["role"] == "assistant":
            j = parse_obj(m["content"]) or {}
            steps.append({"i": i, "kind": "act", "action": j.get("action"),
                          "thought": j.get("thought"), "args": j.get("args")})
        elif m["role"] == "user" and i > 1:
            txt = "\n".join(texts_of(m))
            j = parse_obj(txt) or {}
            steps.append({"i": i, "kind": "ret", "text": txt, "json": j})
    programs = []  # every scene the agent simulated or finished with
    meas_events = []  # measurement-interface failures in render returns
    sim_nc = []  # simulation-side "not computable" warnings / refusals
    sim_nofit = []  # simulation-side "no fit for phenomenon" (mapped none)
    pending = None
    for s in steps:
        if s["kind"] == "act":
            a = s["action"]
            sc = (s["args"] or {}).get("scene") if isinstance(s["args"], dict) else None
            if a in ("simulate", "finish") and sc:
                pending = {"i": s["i"], "action": a, "scene": sc, "thought": s["thought"]}
                programs.append(pending)
            else:
                pending = None
        else:
            j, txt = s["json"], s["text"]
            if pending is not None and "sim_id" in j:
                pending["sim_id"] = j["sim_id"]
            for name, pat in MEAS_PATTERNS:
                if "video_id" in j and pat.search(txt):
                    reasons = [f"{r.get('name')}:{r.get('status')}:{r.get('reason')}"
                               for r in (j.get("reconciliation") or [])
                               if r.get("status") != "ok"]
                    cc = (j.get("consistency_check") or {}).get("error")
                    meas_events.append({"i": s["i"], "video_id": j.get("video_id"),
                                        "kind": name, "reasons": reasons, "cc_error": cc})
                    break
            m1 = SIM_NC.search(txt)
            m2 = SIM_REFUSE.search(txt)
            m3 = SIM_NOFIT.search(txt) if "sim_id" in j else None
            if m1 or m2:
                sim_nc.append({"i": s["i"], "text": (m2 or m1).group(0)[:220]})
            elif m3:
                sim_nofit.append(s["i"])
    # delivered program
    deliv_scene, deliv_sim_id = None, None
    if pick_vid:
        v = state.get("videos", {}).get(pick_vid)
        if v:
            deliv_sim_id = v.get("sim_id")
    sims = {}
    for p in programs:
        sid = p.get("sim_id")
        if sid and os.path.exists(f"{d}/sims/{sid}.json"):
            sims[sid] = load_json(f"{d}/sims/{sid}.json")
    if deliv_sim_id:
        sp = f"{d}/sims/{deliv_sim_id}.json"
        if os.path.exists(sp):
            sims[deliv_sim_id] = load_json(sp)
            deliv_scene = sims[deliv_sim_id]["scene"]
    bill_scene = (bill.get("final") or {}).get("scene")
    if deliv_scene is None and bill_scene and (bill.get("final") or {}).get("video_id") == pick_vid:
        deliv_scene = bill_scene
    bill_match = (bill_scene == deliv_scene) if (bill_scene and deliv_scene) else None
    first = programs[0] if programs else None
    # first change of dynamic-object shapes, relative to the first program
    shape_seq = []
    first_change = None
    for p in programs:
        ds = dyn_shapes(p["scene"])
        if not shape_seq or shape_seq[-1][1] != ds:
            shape_seq.append((p["i"], ds))
        if first and first_change is None and ds != dyn_shapes(first["scene"]):
            first_change = p
    trig = None
    if first_change is not None:
        before = [e for e in meas_events if e["i"] < first_change["i"]]
        before_sim = [e for e in sim_nc if e["i"] < first_change["i"]]
        trig = {"change_turn": first_change["i"], "thought": first_change["thought"],
                "meas_failures_before": before, "sim_not_computable_before": before_sim[-3:]}
    deliv_turn = None
    for p in programs:
        if deliv_sim_id and p.get("sim_id") == deliv_sim_id:
            deliv_turn = p["i"]
            break
    before_deliv = None
    if deliv_turn is not None:
        mb = [e for e in meas_events if e["i"] < deliv_turn]
        before_deliv = {
            "deliv_turn": deliv_turn,
            "program_index": [k for k, p in enumerate(programs) if p["i"] == deliv_turn][0],
            "renders_before": len(mb) if mb else sum(1 for e in meas_events if e["i"] < deliv_turn),
            "render_fail_kinds": sorted(set(e["kind"] for e in mb)),
            "sim_nc_before": len([e for e in sim_nc if e["i"] < deliv_turn]),
            "sim_nofit_before": len([i for i in sim_nofit if i < deliv_turn]),
            "thoughts": [(p["i"], p["thought"]) for p in programs if p["i"] <= deliv_turn][1:],
        }
    if trig is None:
        auto_trigger = "no dyn-shape change"
    else:
        from collections import Counter as _C
        kinds = _C(e["kind"] for e in trig["meas_failures_before"])
        n_nc = len([e for e in sim_nc if e["i"] < trig["change_turn"]])
        n_nf = len([i for i in sim_nofit if i < trig["change_turn"]])
        parts = [f"render {k} x{v}" for k, v in sorted(kinds.items())]
        if n_nc:
            parts.append(f"sim not-computable x{n_nc}")
        if n_nf:
            parts.append(f"sim no-fit x{n_nf}")
        auto_trigger = "; ".join(parts) if parts else "none"
    return {
        "auto_trigger": auto_trigger, "before_delivered": before_deliv,
        "n_sim_nofit": len(sim_nofit),
        "episode_id": ep_id, "task_json": task,
        "n_programs": len(programs),
        "n_renders": len(state.get("videos", {})),
        "end_reason": bill.get("end_reason"), "finished_by": bill.get("finished_by"),
        "first": scene_summary(first["scene"], sims.get(first.get("sim_id"))) if first else None,
        "first_thought": first["thought"] if first else None,
        "delivered": scene_summary(deliv_scene, sims.get(deliv_sim_id)),
        "delivered_sim_id": deliv_sim_id, "delivered_video_id": pick_vid,
        "bill_scene_matches": bill_match,
        "dyn_shape_seq": [[i, list(map(list, ds))] for i, ds in shape_seq],
        "shape_change": trig,
        "meas_failures": meas_events, "sim_not_computable": sim_nc[:6],
        "first_sim_id": first.get("sim_id") if first else None,
        "bill_quantities": [{k: q.get(k) for k in ("name", "sim", "measured", "status", "reason")}
                            for q in bill.get("quantities", [])],
        "gate": {k: (bill.get("gate") or {}).get(k) for k in ("persist", "no_duplicate", "no_morph", "pass", "error")},
    }


def extract():
    picks = load_json(f"{FINAL}/picks.json")["picks"]
    tasks = [json.loads(l) for l in open(f"{ROOT}/exp/results/EXP-037/b/list31.jsonl")]
    mapping = {json.loads(l)["caption_id"]: json.loads(l) for l in open(f"{ROOT}/exp/results/EXP-037/b/mapping_v1.jsonl")}
    scores = read_scores()
    out = []
    for t in tasks:
        tid = t["caption_id"]
        rec = {"task_id": tid, "source": t["source"], "caption": t["caption"],
               "router_label": t.get("phenomenon"),
               "mapped_phenomenon": mapping.get(tid, {}).get("phenomenon"),
               "mapping_note": mapping.get(tid, {}).get("note"),
               "scores": {a: scores[a].get(tid) for a in ARMS_EVAL},
               "picks": {a: picks.get(a, {}).get(tid) for a in ("restricted", "sim_only_v2", "t2v8")}}
        rv = picks["restricted"][tid]
        rec["restricted"] = episode("e37b-restricted", rv.rsplit("-v", 1)[0], rv)
        sv = picks["sim_only_v2"].get(tid)
        if sv:
            rec["sim_only_v2"] = episode("e37b-sim_only", sv.rsplit("-v", 1)[0], sv)
        else:
            # no delivered clip: still describe the last program for context
            cands = sorted(x for x in os.listdir(f"{CK}/e37b-sim_only/episodes")
                           if x.startswith(tid + "-sim_only-")
                           and os.path.exists(f"{CK}/e37b-sim_only/episodes/{x}/state.json"))
            rec["sim_only_v2"] = episode("e37b-sim_only", cands[-1], None) if cands else None
            if rec["sim_only_v2"]:
                rec["sim_only_v2"]["no_clip"] = True
        out.append(rec)
    json.dump(out, open(f"{OUT}/extract.json", "w"), indent=1, default=list)
    # compact dump for reading
    L = []

    def fmt(s, ev=True):
        if not s:
            return "    (none)"
        r = []
        for o in s["objects"]:
            if o["static"]:
                r.append(f"    [S] {o['id']}: {o['shape']} {o['size']} q={o['query']!r} pos={o['pos']} or={o['orient']}")
            else:
                r.append(f"    {o['id']}: {o['shape']} size={o['size']} q={o['query']!r} app={o['appearance']!r} "
                         f"pos={o['pos']} vel={o['vel']} angvel={o['angvel']} or={o['orient']}")
        if s["constraints"]:
            r.append(f"    constraints={s['constraints']}")
        r.append(f"    prompt={s['prompt']!r}")
        if ev and "events" in s:
            r.append(f"    events(n={s['n_events']})={s['events'][:10]} kq={s['key_quantities']}")
        return "\n".join(r)

    for rec in out:
        L.append("=" * 100)
        sr, st = rec["scores"]["restricted"], rec["scores"]["t2v8"]
        ss = rec["scores"]["sim_only_v2"]
        L.append(f"{rec['task_id']} [{rec['source']}] router={rec['router_label']} mapped={rec['mapped_phenomenon']}")
        L.append(f"CAPTION: {rec['caption']}")
        L.append(f"note: {rec['mapping_note']}")
        L.append(f"SA r/s/t8 = {sr['sa']}/{ss['sa']}/{st['sa']}  PC r/s/t8 = {sr['pc']}/{ss['pc']}/{st['pc']}")
        for arm in ("restricted", "sim_only_v2"):
            e = rec[arm]
            if not e:
                L.append(f"-- {arm}: no episode")
                continue
            L.append(f"-- {arm} {e['episode_id']} progs={e['n_programs']} renders={e['n_renders']} end={e['end_reason']} "
                     f"deliv={e['delivered_video_id']} bill_match={e['bill_scene_matches']} no_clip={e.get('no_clip')} "
                     f"auto_trigger={e['auto_trigger']}")
            L.append("   dyn shapes: " + " -> ".join(f"t{i}:" + ",".join(f"{a}={b}" for a, b in ds) for i, ds in e["dyn_shape_seq"]))
            if arm == "restricted":
                L.append("   FIRST:")
                L.append(fmt(e["first"]))
            L.append("   DELIVERED:")
            L.append(fmt(e["delivered"]))
            if e["shape_change"]:
                sc = e["shape_change"]
                L.append(f"   SHAPE CHANGE at turn {sc['change_turn']}: thought={sc['thought']!r}")
                for m in sc["meas_failures_before"][-3:]:
                    L.append(f"     meas-before: t{m['i']} {m['kind']} {m['reasons'][:1]} cc={m['cc_error']}")
                for m in sc["sim_not_computable_before"][-2:]:
                    L.append(f"     simNC-before: t{m['i']} {m['text'][:130]}")
            if arm == "restricted":
                ms = e["meas_failures"]
                L.append(f"   meas fails n={len(ms)}: " + "; ".join(f"t{m['i']} {(m['reasons'] or [m['cc_error']])[0]}" for m in ms[:4]))
                L.append(f"   bill_q={[(q['name'], q['status'], q['reason']) for q in e['bill_quantities']]} gate_pass={e['gate']['pass']}")
    open(f"{OUT}/extract_dump.txt", "w").write("\n".join(L) + "\n")
    print(f"wrote {OUT}/extract.json and extract_dump.txt ({len(out)} tasks)")


# ---------------------------------------------------------------- build
LABEL_ORDER = ["shape-substituted", "object dropped or added", "action or event order changed",
               "kept", "unclear", "no clip delivered"]


def shape_sub(summary, ok):
    """List of (id, shape) where a prompt-named object uses a primitive outside its allowed set."""
    if not summary:
        return None
    objs = {o["id"]: o for o in summary["objects"]}
    bad = []
    for oid, allowed in ok.items():
        o = objs.get(oid)
        if o is None:
            bad.append((oid, "missing"))
        elif "*" not in allowed and o["shape"] not in allowed:
            bad.append((oid, o["shape"]))
    return bad


def primary(S, O, A, unclear=False):
    if unclear:
        return "unclear"
    if S:
        return "shape-substituted"
    if O:
        return "object dropped or added"
    if A:
        return "action or event order changed"
    return "kept"


def build():
    ex = load_json(f"{OUT}/extract.json")
    lab = load_json(f"{OUT}/labels.json")
    rows = []
    for rec in ex:
        tid = rec["task_id"]
        L = lab[tid]
        ok = L["ok_shapes"]
        r, so = rec["restricted"], rec["sim_only_v2"]
        r_first_S = shape_sub(r["first"], ok)
        r_deliv_S = shape_sub(r["delivered"], ok)
        s_first_S = shape_sub(so["first"], ok) if so else None
        s_no_clip = bool(so and so.get("no_clip"))
        s_deliv_S = None if s_no_clip else shape_sub(so["delivered"], ok)
        rS = bool(r_deliv_S)
        sS = bool(s_deliv_S)
        r_label = primary(rS, L["r_O"], L["r_A"], L.get("r_unclear", False))
        s_label = "no clip delivered" if s_no_clip else primary(sS, L["s_O"], L["s_A"], L.get("s_unclear", False))
        # shape-class changes of named objects anywhere in the restricted episode
        seq = r["dyn_shape_seq"]
        sr, st, ss = (rec["scores"][a] for a in ("restricted", "t2v8", "sim_only_v2"))
        row = {
            "task_id": tid, "source": rec["source"], "bench": sr["bench"], "caption": rec["caption"],
            "mapped_phenomenon": rec["mapped_phenomenon"],
            "prompt_objects": L["prompt_objects"], "prompt_action": L["prompt_action"],
            "prompt_event_order": L["prompt_event_order"],
            "allowed_shapes": ok, "shape_rule_judgment": L.get("shape_rule_judgment", False),
            "restricted": {
                "episode_id": r["episode_id"], "delivered_video_id": r["delivered_video_id"],
                "delivered_sim_id": r["delivered_sim_id"],
                "delivered_program_index": (r["before_delivered"] or {}).get("program_index"),
                "n_programs": r["n_programs"], "n_renders": r["n_renders"], "end_reason": r["end_reason"],
                "first_program": L["r_first"], "delivered_program": L["r_delivered"],
                "first_to_delivered_change": L["r_change"],
                "shape_sub_first": r_first_S, "shape_sub_delivered": r_deliv_S,
                "flags": {"S": rS, "O": L["r_O"], "A": L["r_A"]},
                "label": r_label, "label_detail": L.get("r_detail", ""),
                "judgment_call": bool(L.get("r_judgment") or (rS and L.get("shape_rule_judgment"))),
                "meas_trigger": L["r_trigger"], "trigger_evidence": L.get("r_trigger_evidence", ""),
                "auto_trigger_for_first_shape_change": r["auto_trigger"],
                "dyn_shape_sequence": seq,
                "render_meas_failures": [{"turn": m["i"], "video_id": m["video_id"], "kind": m["kind"],
                                          "reasons": m["reasons"][:2], "cc_error": m["cc_error"]}
                                         for m in r["meas_failures"]],
            },
            "sim_only_v2": {
                "episode_id": so.get("episode_id") if so else None,
                "delivered_video_id": rec["picks"]["sim_only_v2"],
                "delivered_program": L["s_delivered"],
                "shape_sub_first": s_first_S, "shape_sub_delivered": s_deliv_S,
                "flags": None if s_no_clip else {"S": sS, "O": L["s_O"], "A": L["s_A"]},
                "label": s_label, "label_detail": L.get("s_detail", ""),
                "judgment_call": bool(L.get("s_judgment") or (sS and L.get("shape_rule_judgment"))),
                "trigger": L.get("s_trigger", ""),
            },
            "scores": {a: rec["scores"][a] for a in ARMS_EVAL},
            "sa_drop_vs_t2v8": (not sr["sa_pass"]) and st["sa_pass"],
            "sa_gain_vs_t2v8": sr["sa_pass"] and (not st["sa_pass"]),
            "notes": L.get("notes", ""),
        }
        rows.append(row)
    with open(f"{OUT}/audit.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_md(rows)
    print(f"wrote audit.jsonl ({len(rows)}) and semantic_audit.md")


def fnum(v, bench):
    if v is None:
        return "none"
    return f"{v:.0f}" if bench == "vp2" else f"{v:.2f}"


def sc(s, metric, b):
    return fnum(s[metric], b) + (" ✓" if s[metric + "_pass"] else "")


def flagstr(f):
    if f is None:
        return "–"
    return "+".join(k for k in ("S", "O", "A") if f[k]) or "–"


def write_md(rows):
    from collections import Counter, defaultdict
    md = open(f"{OUT}/semantic_audit_template.md").read()
    T = ["| task | bench | prompt (short) | restricted label (flags) | first → delivered change | meas.-linked trigger | SA r / t2v8 | PC r / t2v8 | sim_only_v2 label (flags) | SA / PC s |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b, s = r["bench"], r["scores"]
        R, S_ = r["restricted"], r["sim_only_v2"]
        T.append(f"| {r['task_id']} | {b} | {r['caption'][:60]}{'…' if len(r['caption']) > 60 else ''} | "
                 f"{R['label']}{' *' if R['judgment_call'] else ''} ({flagstr(R['flags'])}) | {R['first_to_delivered_change']} | "
                 f"{R['meas_trigger']} | {sc(s['restricted'], 'sa', b)} / {sc(s['t2v8'], 'sa', b)} | "
                 f"{sc(s['restricted'], 'pc', b)} / {sc(s['t2v8'], 'pc', b)} | "
                 f"{S_['label']}{' *' if S_['judgment_call'] else ''} ({flagstr(S_['flags'])}) | "
                 f"{sc(s['sim_only_v2'], 'sa', b)} / {sc(s['sim_only_v2'], 'pc', b)} |")
    cr = Counter(r["restricted"]["label"] for r in rows)
    cs = Counter(r["sim_only_v2"]["label"] for r in rows)
    C = ["| primary label | restricted (n=31) | of which judgment calls | sim_only_v2 (n=31) | of which judgment calls |",
         "|---|---|---|---|---|"]
    for l in LABEL_ORDER:
        jr = sum(1 for r in rows if r["restricted"]["label"] == l and r["restricted"]["judgment_call"])
        js = sum(1 for r in rows if r["sim_only_v2"]["label"] == l and r["sim_only_v2"]["judgment_call"])
        C.append(f"| {l} | {cr.get(l, 0)} | {jr} | {cs.get(l, 0)} | {js} |")
    F = ["| flag (any, not only primary) | restricted delivered (n=31) | sim_only_v2 delivered (n=26 with clip) |", "|---|---|---|"]
    for k, name in (("S", "S shape-substituted"), ("O", "O object dropped/added"), ("A", "A action/event changed")):
        F.append(f"| {name} | {sum(r['restricted']['flags'][k] for r in rows)} | "
                 f"{sum(1 for r in rows if r['sim_only_v2']['flags'] and r['sim_only_v2']['flags'][k])} |")
    F.append(f"| any of S/O/A | {sum(any(r['restricted']['flags'].values()) for r in rows)} | "
             f"{sum(1 for r in rows if r['sim_only_v2']['flags'] and any(r['sim_only_v2']['flags'].values()))} |")
    # first-program shape substitution, both arms, all 31 tasks (same instructions, before arm-specific feedback)
    rf = sum(bool(r["restricted"]["shape_sub_first"]) for r in rows)
    sf = sum(bool(r["sim_only_v2"]["shape_sub_first"]) for r in rows)
    rd = sum(bool(r["restricted"]["shape_sub_delivered"]) for r in rows)
    sd = sum(bool(r["sim_only_v2"]["shape_sub_delivered"]) for r in rows if r["sim_only_v2"]["flags"])
    sf26 = sum(bool(r["sim_only_v2"]["shape_sub_first"]) for r in rows if r["sim_only_v2"]["flags"])
    rf26 = sum(bool(r["restricted"]["shape_sub_first"]) for r in rows if r["sim_only_v2"]["flags"])
    rd26 = sum(bool(r["restricted"]["shape_sub_delivered"]) for r in rows if r["sim_only_v2"]["flags"])
    FP = ["| shape rule applied to | restricted | sim_only_v2 |", "|---|---|---|",
          f"| first program, all 31 tasks | {rf}/31 | {sf}/31 |",
          f"| delivered program, all 31 tasks | {rd}/31 | {sd}/26 (5 no clip) |",
          f"| first program, 26 tasks where sim_only_v2 has a clip | {rf26}/26 | {sf26}/26 |",
          f"| delivered program, same 26 tasks | {rd26}/26 | {sd}/26 |"]
    # restricted label x scores
    X = ["| restricted label | n | restricted SA pass | t2v8 SA pass | SA drop (r fail, t2v8 pass) | SA gain (r pass, t2v8 fail) | restricted PC pass | t2v8 PC pass | trigger yes |",
         "|---|---|---|---|---|---|---|---|---|"]
    g = defaultdict(list)
    for r in rows:
        g[r["restricted"]["label"]].append(r)
    for l in LABEL_ORDER:
        rs = g.get(l, [])
        if not rs:
            continue
        X.append(f"| {l} | {len(rs)} | {sum(x['scores']['restricted']['sa_pass'] for x in rs)} | "
                 f"{sum(x['scores']['t2v8']['sa_pass'] for x in rs)} | {sum(x['sa_drop_vs_t2v8'] for x in rs)} | "
                 f"{sum(x['sa_gain_vs_t2v8'] for x in rs)} | "
                 f"{sum(x['scores']['restricted']['pc_pass'] for x in rs)} | {sum(x['scores']['t2v8']['pc_pass'] for x in rs)} | "
                 f"{sum(x['restricted']['meas_trigger'].startswith('yes') for x in rs)} |")
    X.append(f"| **all** | {len(rows)} | {sum(x['scores']['restricted']['sa_pass'] for x in rows)} | "
             f"{sum(x['scores']['t2v8']['sa_pass'] for x in rows)} | {sum(x['sa_drop_vs_t2v8'] for x in rows)} | "
             f"{sum(x['sa_gain_vs_t2v8'] for x in rows)} | "
             f"{sum(x['scores']['restricted']['pc_pass'] for x in rows)} | {sum(x['scores']['t2v8']['pc_pass'] for x in rows)} | "
             f"{sum(x['restricted']['meas_trigger'].startswith('yes') for x in rows)} |")
    # trigger tally
    TT = Counter(r["restricted"]["meas_trigger"].split(":")[0].split(" (")[0] + (" (" + r["restricted"]["meas_trigger"].split(" (")[1].split(")")[0] + ")" if " (" in r["restricted"]["meas_trigger"] else "") for r in rows)
    TR = ["| restricted trigger code | n |", "|---|---|"] + [f"| {k} | {v} |" for k, v in TT.most_common()]
    P = ["| task | bench | restricted label (flags) | trigger | SA r / t2v8 | PC r / t2v8 | sim_only_v2 label | SA s |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["sa_drop_vs_t2v8"] or r["sa_gain_vs_t2v8"]:
            b, s = r["bench"], r["scores"]
            tag = "drop" if r["sa_drop_vs_t2v8"] else "gain"
            P.append(f"| {r['task_id']} ({tag}) | {b} | {r['restricted']['label']} ({flagstr(r['restricted']['flags'])}) | "
                     f"{r['restricted']['meas_trigger']} | {sc(s['restricted'], 'sa', b)} / {sc(s['t2v8'], 'sa', b)} | "
                     f"{sc(s['restricted'], 'pc', b)} / {sc(s['t2v8'], 'pc', b)} | {r['sim_only_v2']['label']} | "
                     f"{sc(s['sim_only_v2'], 'sa', b)} |")
    A = Counter((r["restricted"]["label"], r["sim_only_v2"]["label"]) for r in rows)
    AG = ["| restricted label | sim_only_v2 label | n |", "|---|---|---|"]
    for (a, b), n in sorted(A.items(), key=lambda x: (-x[1], x[0])):
        AG.append(f"| {a} | {b} | {n} |")
    # within-episode shape-class changes (restricted)
    W = ["| task | restricted dyn-shape sequence (turn:id=shape) | in delivered? | failure messages before first change (auto) |",
         "|---|---|---|---|"]
    for r in rows:
        seq = r["restricted"]["dyn_shape_sequence"]
        if len(seq) > 1:
            ss = " → ".join(f"t{i}:" + ",".join(f"{a}={b}" for a, b in ds) for i, ds in seq)
            W.append(f"| {r['task_id']} | {ss} | {'yes' if r['restricted']['shape_sub_delivered'] or r['restricted']['flags']['O'] else 'no'} | "
                     f"{r['restricted']['auto_trigger_for_first_shape_change']} |")
    D = []
    for r in rows:
        R, S_ = r["restricted"], r["sim_only_v2"]
        D.append(f"- **{r['task_id']}** ({r['source']}, mapped `{r['mapped_phenomenon']}`): \"{r['caption']}\"  \n"
                 f"  Prompt — objects: {r['prompt_objects']}; action: {r['prompt_action']}; order: {r['prompt_event_order']}. "
                 f"Allowed primitives: {r['allowed_shapes']}{' (judgment)' if r['shape_rule_judgment'] else ''}.  \n"
                 f"  Restricted first: {R['first_program']}  \n"
                 f"  Restricted delivered ({R['delivered_video_id']}, program {R['delivered_program_index']} of {R['n_programs']}, "
                 f"end {R['end_reason']}): {R['delivered_program']}  \n"
                 f"  → {R['label']} ({flagstr(R['flags'])}){' [judgment call]' if R['judgment_call'] else ''}"
                 f"{'; ' + R['label_detail'] if R['label_detail'] else ''}. Trigger: {R['meas_trigger']}"
                 f"{' — ' + R['trigger_evidence'] if R['trigger_evidence'] else ''}  \n"
                 f"  sim_only_v2 delivered ({S_['delivered_video_id']}): {S_['delivered_program']} → {S_['label']} "
                 f"({flagstr(S_['flags'])}){' [judgment call]' if S_['judgment_call'] else ''}"
                 f"{'; ' + S_['label_detail'] if S_['label_detail'] else ''}"
                 f"{'. Trigger: ' + S_['trigger'] if S_['trigger'] else ''}."
                 + (f"  \n  Note: {r['notes']}" if r["notes"] else ""))
    for k, v in (("{{TABLE}}", T), ("{{COUNTS}}", C), ("{{FLAGS}}", F), ("{{FIRSTPROG}}", FP), ("{{XTAB}}", X),
                 ("{{TRIG}}", TR), ("{{DROPS}}", P), ("{{AGREE}}", AG), ("{{WITHIN}}", W), ("{{DETAIL}}", D)):
        md = md.replace(k, "\n".join(v))
    open(f"{OUT}/semantic_audit.md", "w").write(md)


if __name__ == "__main__":
    {"extract": extract, "build": build}[sys.argv[1]]()
