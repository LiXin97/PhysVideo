""" 11-04: EXP-083b (ii)-(v) judge: do the observed ball tracks follow the simulation? Pure CPU, no hidden refs.
Thresholds are module constants (frozen after calibration validation, EXP-083b sec. 2). Image rows v DOWN everywhere.
judge(sim, tracks, window) -> {"verdict": "follows"|"off"|"unverifiable", "reasons": [...], "detail": {...}}
 sim   : sims/<sim_id>.json dict (scene, states, events, phenomenon, key_quantities)
 tracks: {role: array(T,2) image-row convention, NaN = invalid}
 window: [w0,w1] measurer window (frames)"""
import sys, numpy as np
sys.path.insert(0, (__import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + ""))
from srm import camera
SHIFT_RULE = "residual"      # 'spec' (EXP-083b as written): shift > 0.5 diam -> unverifiable; 'residual': unverifiable only if the residual after removing the shift passes (iv)
TH = dict(med_px=2.0, p90_px=5.0, cover=0.60, shift_diam=0.5, contact_diam=0.25, land_frames=1, land_diam=0.25, ext=3, min_flight=4, centre_px=0.5)

def _obj(sim, role):
    st = sim["states"]
    if role in st: return role
    if len(st) == 1: return next(iter(st))
    return None

def _proj(sim, oid):
    cam = sim["scene"]["camera"]; pos = np.array(sim["states"][oid]["pos"], float)
    uv, _ = camera.project(pos, cam); uv = uv + TH["centre_px"]
    rad = next((o["size"]["radius"] for o in sim["scene"]["objects"] if o["id"] == oid), None)
    dia = np.array([camera.sphere_px_diameter(p, rad, cam) for p in pos]) if rad else np.full(len(pos), np.nan)
    return uv, dia

def _events(sim, oid, other):
    return sorted(e["frame"] for e in sim["events"] if e.get("type") == "contact" and set(e.get("pair", [])) == {oid, other})

def stages(sim, roles, window):
    """-> (list of (name, role, f0, f1), w1_extended, landings [(role, frame)], contact (frame, r1, r2)|None, unver reasons)"""
    ph = sim["phenomenon"]; w0, w1 = window; T = len(next(iter(sim["states"].values()))["pos"]); ext = TH["ext"]
    out = []; lands = []; contact = None; bad = []
    def landings(role, after=2):
        oid = _obj(sim, role); return [f for f in _events(sim, oid, "ground") if f > after] if oid else []
    if ph in ("freefall", "projectile"):
        L = landings(roles[0])
        if not L: out.append(("flight", roles[0], w0, w1))       # no landing inside the clip: whole window, no landing check
        else: lands.append((roles[0], L[0])); out.append(("flight", roles[0], w0, min(L[0] + ext, T - 1)))
    elif ph in ("bounce", "projectile_bounce"):
        L = landings(roles[0], 2); prev = w0
        for l in L:
            if l < w0: prev = l; continue
            if l - prev >= TH["min_flight"] and l <= w1 + ext:
                out.append((f"flight@{l}", roles[0], prev, min(l + ext, T - 1))); lands.append((roles[0], l))
            prev = l
        if not out: out.append(("flight", roles[0], w0, w1))      # no complete flight: whole window, no landing check
    elif ph == "pendulum":
        per = (sim.get("key_quantities") or {}).get("period_s")
        n = w1 - w0 + 1
        if not per or n < per * 16 * 0.999: bad.append("window shorter than one period")
        out.append(("swing", roles[0], w0, w1))
    elif ph in ("collision", "collision_projectile", "pendulum_collision"):
        o1, o2 = _obj(sim, roles[0]), _obj(sim, roles[1])
        c = _events(sim, o1, o2) if o1 and o2 else []
        if not c: bad.append("no ball-ball contact in sim")
        else:
            cf = c[0]; contact = (cf, roles[0], roles[1])
            out.append(("pre", roles[0], w0, min(cf, w1))); out.append(("post", roles[1], max(cf, w0), w1))
            if ph == "collision_projectile":
                L2 = [f for f in _events(sim, o2, "ground") if f > cf + 2]
                if L2:
                    out[-1] = ("post", roles[1], max(cf, w0), min(L2[0] + ext, T - 1)); lands.append((roles[1], L2[0]))
    else: bad.append(f"phenomenon {ph} not covered")
    w1x = max([w1] + [s[3] for s in out]) if out else w1
    return out, w1x, lands, contact, bad

def judge(sim, tracks, window):
    ph = sim["phenomenon"]
    roles = {"freefall": ["ball1"], "projectile": ["ball1"], "bounce": ["ball1"], "projectile_bounce": ["ball1"], "pendulum": ["bob"],
             "collision": ["ball1", "ball2"], "collision_projectile": ["ball1", "ball2"], "pendulum_collision": ["ball1", "ball2"]}.get(ph)
    if roles is None: return {"verdict": "unverifiable", "reasons": [f"phenomenon {ph}"], "detail": {}}
    miss = [r for r in roles if r not in tracks or tracks[r] is None or not np.isfinite(np.asarray(tracks[r], float)).any()]
    if miss: return {"verdict": "unverifiable", "reasons": [f"missing role track {miss}"], "detail": {}}      # (ii) all roles present
    st, w1x, lands, contact, bad = stages(sim, roles, window)
    if bad: return {"verdict": "unverifiable", "reasons": bad, "detail": {}}
    w0 = window[0]; proj = {r: _proj(sim, _obj(sim, r)) for r in roles}
    tr = {r: np.array(tracks[r], float) for r in roles}; T = min(len(next(iter(tr.values()))), len(proj[roles[0]][0]))
    reasons, detail = [], {}
    # (iii) stage coverage per moving ball
    for name, r, f0, f1 in st:
        f1 = min(f1, T - 1); fr = np.arange(f0, f1 + 1)
        if len(fr) == 0: reasons.append(("U", f"empty stage {name}")); continue
        cov = np.isfinite(tr[r][fr]).all(axis=1).mean(); detail[f"cover:{name}:{r}"] = round(float(cov), 3)
        if cov < TH["cover"]: reasons.append(("U", f"coverage {cov:.2f} < {TH['cover']} in stage {name}"))
    if any(k == "U" for k, _ in reasons): return {"verdict": "unverifiable", "reasons": [m for _, m in reasons], "detail": detail}
    # common shift: median of per-frame deviation over all balls, all valid frames in the (extended) window
    dev = {}
    for r in roles:
        d = tr[r][:T] - proj[r][0][:T]; dev[r] = d
    allfr = []
    for name, r, f0, f1 in st:
        sel = np.arange(f0, min(f1, T - 1) + 1); v = np.isfinite(dev[r][sel]).all(axis=1); allfr.append(dev[r][sel][v])
    allfr = np.concatenate(allfr) if allfr else np.zeros((0, 2))
    shift = np.median(allfr, axis=0) if len(allfr) else np.zeros(2)
    ball_d = {r: float(np.nanmedian(proj[r][1][max(window[0], 0):window[1] + 1])) for r in roles}
    detail["common_shift_px"] = [round(float(shift[0]), 2), round(float(shift[1]), 2)]
    # (v) recognisable
    sd = float(np.hypot(*shift)); dmax = max(ball_d.values())
    detail["shift_over_diam"] = round(sd / dmax, 3)
    big_shift = sd > TH["shift_diam"] * dmax
    if big_shift and SHIFT_RULE == "spec": return {"verdict": "unverifiable", "reasons": [f"common shift {sd:.1f}px > {TH['shift_diam']} ball diameters"], "detail": detail}
    # (iv) per ball per stage
    for name, r, f0, f1 in st:
        sel = np.arange(f0, min(f1, T - 1) + 1); e = np.hypot(*(dev[r][sel] - shift).T); e = e[np.isfinite(e)]
        med, p90 = float(np.median(e)), float(np.percentile(e, 90)); detail[f"dev:{name}:{r}"] = [round(med, 2), round(p90, 2)]
        if med > TH["med_px"] or p90 > TH["p90_px"]: reasons.append(("O", f"{r} {name}: median {med:.1f}px p90 {p90:.1f}px"))
    # contact centre-distance (collision)
    if contact:
        cf, r1, r2 = contact; sel = [f for f in (cf - 1, cf, cf + 1) if 0 <= f < T and np.isfinite(tr[r1][f]).all() and np.isfinite(tr[r2][f]).all()]
        if not sel: return {"verdict": "unverifiable", "reasons": ["contact frame has no valid centres"], "detail": detail}
        dm = np.median([np.hypot(*(tr[r1][f] - tr[r2][f])) for f in sel]); ds = np.median([np.hypot(*(proj[r1][0][f] - proj[r2][0][f])) for f in sel])
        detail["contact_dist_px"] = [round(float(dm), 1), round(float(ds), 1)]
        if abs(dm - ds) > TH["contact_diam"] * ball_d[r1]: reasons.append(("O", f"contact centre distance {dm:.1f} vs sim {ds:.1f}px"))
    # landing frame / height (landing phenomena)
    def land_of(y, ok, dia):      # (first frame within 0.1 diameter of the lowest point, lowest y); same rule for sim and observation
        ymax = float(np.nanmax(np.where(ok, y, -np.inf))); near = np.where(ok & (y >= ymax - 0.1 * dia))[0]
        return int(near[0]), ymax
    for r, L in lands:
        lo, hi = max(L - 4, 0), min(L + ext_(), T - 1)
        yy = tr[r][lo:hi + 1, 1] - shift[1]; ok = np.isfinite(yy)
        if ok.sum() < 3: return {"verdict": "unverifiable", "reasons": [f"{r}: landing {L} not observable"], "detail": detail}
        ys = proj[r][0][lo:hi + 1, 1]
        fl, ymax = land_of(yy, ok, ball_d[r]); fs, ysmax = land_of(ys, np.ones(len(ys), bool), ball_d[r])
        hdiff = abs(ymax - ysmax); fl += lo; fs += lo
        detail[f"landing:{r}@{L}"] = [fl, fs, round(hdiff, 1)]
        if abs(fl - fs) > TH["land_frames"]: reasons.append(("O", f"{r} landing frame {fl} vs sim {fs}"))
        if hdiff > TH["land_diam"] * ball_d[r]: reasons.append(("O", f"{r} landing height off by {hdiff:.1f}px"))
    if reasons: return {"verdict": "off", "subtype": ("shift_exceeded" if big_shift else "deviation"), "reasons": [m for _, m in reasons], "detail": detail}   # EXP-083b add. 2 (a): residual fail with shift > 0.5 diam is its own sub-class
    if big_shift: return {"verdict": "unverifiable", "reasons": [f"common shift {sd:.1f}px > {TH['shift_diam']} ball diameters"], "detail": detail}
    return {"verdict": "follows", "reasons": [], "detail": detail}

def ext_(): return TH["ext"]
