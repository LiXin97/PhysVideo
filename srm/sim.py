"""T-sim (PLAN §1.2): SceneSpec -> PyBullet -> 81 frames @16 fps of object states, contact events, key quantities
(via srm.fits, the same fits the measurer uses) and visibility. Rendering of control assets is separate
(srm.render_blender) so that the physics can run on CPU anywhere.

PyBullet notes (handled here, see PLAN §1.1):
- Bullet combines per-body coefficients: restitution = r_a*r_b, friction = f_a*f_b. SceneSpec gives per-PAIR values,
  so per-body values are solved in log space by least squares over the listed pairs; any listed pair whose target
  cannot be met within 0.5% is reported in `warnings` (and in `errors` if restitution is off by >1%).
- Linear / angular damping are set to 0 (PyBullet default is 0.04).
"""
import hashlib
import json

import numpy as np
import pybullet as p

from . import backdrop, fits
from .camera import basis, init_euler, project, sphere_px_diameter
from .consts import DT_FRAME, FPS, FRAMES, HEIGHT, PRIMARY, SIM_HZ, VIS_WARN_PX, WIDTH

DEFAULT_PAIR = {"restitution": 0.5, "friction": 0.5, "rolling_friction": 0.001}
SUBSTEPS = 8           # Bullet internal substeps per 1/240 s step (effective 1920 Hz); see analytic tests
SOLVER_ITERS = 100
EPS_ZERO = {"restitution": 1e-5, "friction": 1e-6}


def scene_hash(scene):
    return hashlib.sha1(json.dumps(scene, sort_keys=True).encode()).hexdigest()[:16]


def validate(scene):
    errs = []
    ids = set()
    for o in scene.get("objects", []):
        oid = o.get("id")
        if not oid or oid in ids or oid == "ground":
            errs.append(f"object id missing/duplicate/reserved: {oid!r}")
        ids.add(oid)
        sh, sz = o.get("shape"), o.get("size", {})
        need = {"sphere": ["radius"], "box": ["x", "y", "z"], "cylinder": ["radius", "height"]}.get(sh)
        if need is None:
            errs.append(f"{oid}: unknown shape {sh!r}")
        elif any(k not in sz or not (sz[k] > 0) for k in need):
            errs.append(f"{oid}: size needs positive {need}")
        if not o.get("static") and not (o.get("mass", 0) > 0):
            errs.append(f"{oid}: dynamic object needs mass > 0")
        if len(o.get("init", {}).get("pos", [])) != 3:
            errs.append(f"{oid}: init.pos must be [x,y,z]")
        od = o.get("init", {}).get("orient_deg")
        if od is not None and (len(od) != 3 or not all(isinstance(a, (int, float)) for a in od)):
            errs.append(f"{oid}: init.orient_deg must be [roll, pitch, yaw] in degrees")
    for c in scene.get("contacts", []):
        a, b = c.get("pair", [None, None])
        for x in (a, b):
            if x not in ids and x != "ground":
                errs.append(f"contact pair references unknown object {x!r}")
        if not (0 <= c.get("restitution", 0.5) <= 1):
            errs.append(f"restitution of {a}-{b} must be in [0,1]")
    for k in scene.get("constraints", []):
        if k.get("type") != "pendulum":
            errs.append(f"unknown constraint type {k.get('type')!r}")
        elif k.get("object") not in ids:
            errs.append(f"pendulum object {k.get('object')!r} not found")
        elif "rod_mass" in k:      # EXP-026 (e), D-146 add. 9: optional uniform rod of that mass, pivot -> object centre
            rm, o = k["rod_mass"], next(x for x in scene["objects"] if x.get("id") == k["object"])
            if isinstance(rm, bool) or not isinstance(rm, (int, float)) or not 0 < rm < 1e4:
                errs.append(f"pendulum rod_mass must be a positive number of kg, got {rm!r}")
            elif o.get("shape") != "sphere" or o.get("static"):
                errs.append(f"rod_mass needs a dynamic sphere as the pendulum object ({k['object']!r})")
            elif len(k.get("pivot", [])) != 3 or np.linalg.norm(np.subtract(k["pivot"], o["init"]["pos"])) <= 0:
                errs.append("rod_mass needs a pivot away from the object centre")
    for k in scene.get("constraints", []):      # D-208 add. 3 C (#748 Morpheus): a pendulum shorter than its ball radius is a program error (Morpheus: 9 of 17 pendulum programs)
        if k.get("type") == "pendulum" and len(k.get("pivot", [])) == 3:
            o = next((x for x in scene.get("objects", []) if x.get("id") == k.get("object")), None)
            r_ = (o or {}).get("size", {}).get("radius") if (o or {}).get("shape") == "sphere" else None
            pos = (o or {}).get("init", {}).get("pos", [])
            if isinstance(r_, (int, float)) and len(pos) == 3:
                L_ = float(np.linalg.norm(np.subtract(k["pivot"], pos)))
                if L_ < r_:
                    errs.append(f"pendulum length {L_:.3f} m (pivot to the centre of {k.get('object')!r}) is shorter than the ball radius {r_:.3f} m: lengthen the pendulum")
    g = scene.get("world", {}).get("gravity", 9.81)
    if not (0 < g < 100):
        errs.append("gravity must be a positive scalar (m/s^2)")
    r = scene.get("render", {})
    if r and (r.get("fps", FPS) != FPS or r.get("frames", FRAMES) != FRAMES
              or list(r.get("resolution", [WIDTH, HEIGHT])) != [WIDTH, HEIGHT]):
        errs.append(f"render must be {FPS} fps, {FRAMES} frames, {WIDTH}x{HEIGHT}")
    return errs


def _solve_coeffs(names, pairs, key):
    """per-body coefficient c_i so that c_a*c_b ~= target for listed pairs (log-space least squares)."""
    n = len(names)
    ix = {nm: i for i, nm in enumerate(names)}
    rows, rhs = [], []
    for a, b, tgt in pairs:
        r = np.zeros(n)
        r[ix[a]] += 1
        r[ix[b]] += 1
        rows.append(r)
        rhs.append(np.log(max(tgt, EPS_ZERO[key])))
    prior = 0.5 * np.log(DEFAULT_PAIR[key])
    lam = 1e-4
    for i in range(n):
        r = np.zeros(n)
        r[i] = lam
        rows.append(r)
        rhs.append(lam * prior)
    x = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    return {nm: float(np.exp(x[ix[nm]])) for nm in names}


def _shape(o, kw):
    sh, sz = o["shape"], o["size"]
    if sh == "sphere":
        return p.createCollisionShape(p.GEOM_SPHERE, radius=sz["radius"], **kw)
    if sh == "box":
        return p.createCollisionShape(p.GEOM_BOX, halfExtents=[sz["x"] / 2, sz["y"] / 2, sz["z"] / 2], **kw)
    return p.createCollisionShape(p.GEOM_CYLINDER, radius=sz["radius"], height=sz["height"], **kw)


def _rot(q):
    return np.array(p.getMatrixFromQuaternion(q)).reshape(3, 3)


def _rod_inertia(o, m_r, piv, orn):
    """EXP-026 (e): a sphere (mass m_b, radius r) rigidly joined to a uniform thin rod of mass m_r running from the pivot
    to the sphere centre, as one body. Returns, in the link frame (origin = sphere centre, orientation orn): the COM
    position, the orientation of the principal frame (its z along the rod) and the principal moments
    [I_perp, I_perp, I_axis] about the COM."""
    m_b, r = float(o["mass"]), float(o["size"]["radius"])
    u = _rot(orn).T @ (np.asarray(piv, float) - np.asarray(o["init"]["pos"], float))   # centre -> pivot, link frame
    L = float(np.linalg.norm(u))
    uh, M = u / L, m_b + m_r
    s = m_r / (2 * M) * u                                    # centre -> COM
    a_b, a_r = m_r * L / (2 * M), L / 2 - m_r * L / (2 * M)  # COM -> sphere centre / rod centre distances (along uh)
    i_axis = 0.4 * m_b * r * r
    i_perp = i_axis + m_b * a_b ** 2 + m_r * L * L / 12 + m_r * a_r ** 2
    ax = np.cross([0.0, 0.0, 1.0], uh)
    sn, cs = float(np.linalg.norm(ax)), float(uh[2])
    if sn < 1e-12:
        lq = (0.0, 0.0, 0.0, 1.0) if cs > 0 else (1.0, 0.0, 0.0, 0.0)
    else:
        h = 0.5 * float(np.arctan2(sn, cs))
        lq = tuple((ax / sn * np.sin(h)).tolist()) + (float(np.cos(h)),)
    return s.tolist(), lq, [i_perp, i_perp, i_axis]


def _centre_state(pq, vv, lp, lq):
    """Bullet reports a base's COM frame: -> sphere-centre (link frame) pose and velocity."""
    q = p.multiplyTransforms([0, 0, 0], pq[1], [0, 0, 0], p.invertTransform([0, 0, 0], lq)[1])[1]
    off = _rot(q) @ lp                                       # centre -> COM, world
    return ((np.asarray(pq[0]) - off).tolist(), q), ((np.asarray(vv[0]) - np.cross(vv[1], off)).tolist(), vv[1])


def default_roles(scene, phenomenon):
    dyn = [o["id"] for o in scene["objects"] if not o.get("static")]
    if phenomenon == "pendulum_collision":
        pend = [k["object"] for k in scene.get("constraints", []) if k.get("type") == "pendulum"]
        other = [d for d in dyn if d not in pend]
        return {"ball1": pend[0], "ball2": other[0]} if pend and other else {}
    if phenomenon in ("collision", "collision_projectile"):
        return {"ball1": dyn[0], "ball2": dyn[1]} if len(dyn) >= 2 else {}
    if phenomenon == "ramp_box":         # E1: the rolling ball and the box (the ramp is static)
        balls = [d for d in dyn if next(o for o in scene["objects"] if o["id"] == d)["shape"] == "sphere"]
        boxes = [d for d in dyn if next(o for o in scene["objects"] if o["id"] == d)["shape"] == "box"]
        return {"ball1": balls[0], "box1": boxes[0]} if balls and boxes else {}
    if phenomenon == "ball_chain":       # E2: listed order = ball1 (incoming), ball2, ball3
        return {f"ball{i + 1}": d for i, d in enumerate(dyn[:3])} if len(dyn) >= 3 else {}
    if phenomenon == "pendulum":
        pend = [k["object"] for k in scene.get("constraints", []) if k.get("type") == "pendulum"]
        return {"bob": pend[0]} if pend else {}
    return {"ball1": dyn[0]} if dyn else {}


def simulate(scene, phenomenon=None, roles=None, substeps=SUBSTEPS, sim_hz=SIM_HZ, frames=FRAMES, full_state=False,
             fps=FPS):
    """full_state: also record per-frame angular velocity and orientation quaternion of dynamic objects (the task
    generator's rolling / tipping checks, EXP-005); off by default so existing outputs are unchanged.
    fps (EXP-009 / D-094 truth check only; default consts.FPS): states are recorded at k / fps and the key quantities
    use fits.fit(fps=fps). The SceneSpec render-block validation is unchanged (it still requires 16 fps / 81 frames /
    832x480 in a spec that has a render block); callers that want another rate pass fps / frames here."""
    out = {"sim_id": scene_hash(scene), "ok": False, "errors": validate(scene), "warnings": []}
    if out["errors"]:
        return out
    cid = p.connect(p.DIRECT)
    try:
        return _run(scene, phenomenon, roles, substeps, sim_hz, frames, cid, out, full_state, fps)
    finally:
        p.disconnect(cid)


def _run(scene, phenomenon, roles, substeps, sim_hz, frames, cid, out, full_state=False, fps=FPS):
    kw = {"physicsClientId": cid}
    g = float(scene.get("world", {}).get("gravity", 9.81))
    p.setGravity(0, 0, -g, **kw)
    # step at sim_hz*substeps directly (not Bullet numSubSteps) so contacts are seen at every internal step
    p.setTimeStep(1.0 / (sim_hz * substeps), **kw)
    p.setPhysicsEngineParameter(numSubSteps=1, numSolverIterations=SOLVER_ITERS,
                                restitutionVelocityThreshold=1e-3, contactERP=0.0, frictionERP=0.0, **kw)
    body, names = {}, []
    if scene.get("world", {}).get("ground", {}).get("present", True):
        body["ground"] = p.createMultiBody(0, p.createCollisionShape(p.GEOM_PLANE, **kw), **kw)
        names.append("ground")
    objs = {o["id"]: o for o in scene["objects"]}
    rods = {k["object"]: float(k["rod_mass"]) for k in scene.get("constraints", [])
            if k.get("type") == "pendulum" and "rod_mass" in k}
    rodfr = {}     # oid -> (inertial frame position, orientation) in the link frame, for rod_mass pendulum bodies
    for oid, o in objs.items():
        mass = 0.0 if o.get("static") else float(o["mass"])
        col = _shape(o, kw)
        orn = p.getQuaternionFromEuler(init_euler(o.get("init")))
        if oid in rods:
            piv = next(np.asarray(k["pivot"], float) for k in scene["constraints"] if k.get("object") == oid)
            lp, lq, diag = _rod_inertia(o, rods[oid], piv, orn)
            body[oid] = p.createMultiBody(mass + rods[oid], col, basePosition=o["init"]["pos"], baseOrientation=orn,
                                          baseInertialFramePosition=lp, baseInertialFrameOrientation=lq, **kw)
            p.changeDynamics(body[oid], -1, localInertiaDiagonal=diag, **kw)
            rodfr[oid] = (np.asarray(lp, float), lq)
        else:
            body[oid] = p.createMultiBody(mass, col, basePosition=o["init"]["pos"], baseOrientation=orn, **kw)
        names.append(oid)
    # contact coefficients
    listed = {}
    for c in scene.get("contacts", []):
        a, b = c["pair"]
        listed[tuple(sorted((a, b)))] = {**DEFAULT_PAIR, **{k: v for k, v in c.items() if k != "pair"}}
    coef = {}
    for key in ("restitution", "friction"):
        prs = [(a, b, v[key]) for (a, b), v in listed.items()]
        coef[key] = _solve_coeffs(names, prs, key)
    achieved = {}
    for (a, b), v in listed.items():
        for key in ("restitution", "friction"):
            got = coef[key][a] * coef[key][b]
            tgt = v[key]
            achieved[f"{a}-{b}.{key}"] = got
            err = abs(got - tgt) / max(tgt, 0.1)
            if err > 0.005:
                msg = f"pair {a}-{b}: {key} target {tgt:.4g}, achievable {got:.4g} (Bullet multiplies per-body values)"
                (out["errors"] if key == "restitution" and err > 0.01 else out["warnings"]).append(msg)
    # rolling friction: Bullet combines rolling_a*f_b + rolling_b*f_a; give each body the value its listed pairs need
    roll = {nm: 0.0 for nm in names}
    for nm in names:
        need = [v["rolling_friction"] / (2 * coef["friction"][b if a == nm else a])
                for (a, b), v in listed.items() if nm in (a, b) and coef["friction"][b if a == nm else a] > 1e-6]
        roll[nm] = float(np.mean(need)) if need else DEFAULT_PAIR["rolling_friction"]
    for nm in names:
        p.changeDynamics(body[nm], -1, restitution=coef["restitution"][nm], lateralFriction=coef["friction"][nm],
                         rollingFriction=roll[nm], spinningFriction=0.0, linearDamping=0.0, angularDamping=0.0,
                         contactProcessingThreshold=0.0, **kw)
    for oid, o in objs.items():
        if not o.get("static"):
            ini = o.get("init", {})
            if oid in rodfr:    # Bullet's base velocity is that of the COM: v_com = v_centre + w x (com - centre)
                w = np.asarray(ini.get("angvel", [0, 0, 0]), float)
                off = np.asarray(p.getBasePositionAndOrientation(body[oid], **kw)[0]) - np.asarray(ini["pos"], float)
                p.resetBaseVelocity(body[oid], (np.asarray(ini.get("vel", [0, 0, 0]), float) + np.cross(w, off)).tolist(),
                                    w.tolist(), **kw)
                continue
            p.resetBaseVelocity(body[oid], ini.get("vel", [0, 0, 0]), ini.get("angvel", [0, 0, 0]), **kw)
    for k in scene.get("constraints", []):
        oid = k["object"]
        piv = np.asarray(k["pivot"], float)
        rel = (piv - np.asarray(objs[oid]["init"]["pos"], float)).tolist()
        if oid in rodfr:        # the joint frame of a base is given in its COM (inertial) frame
            cpos, corn = p.getBasePositionAndOrientation(body[oid], **kw)
            rel = (_rot(corn).T @ (piv - np.asarray(cpos))).tolist()
        cst = p.createConstraint(body[oid], -1, -1, -1, p.JOINT_POINT2POINT, [0, 0, 0], rel, piv.tolist(), **kw)
        p.changeConstraint(cst, maxForce=1e9, erp=0.8, **kw)
    if out["errors"]:
        return out

    sim_hz = sim_hz * substeps
    if fps != FPS:
        if int(fps) != fps or sim_hz % int(fps):
            raise ValueError(f"fps {fps} must divide the internal step rate {sim_hz} Hz")
        fps = int(fps)
    steps_per_frame = sim_hz // fps
    dyn = [oid for oid, o in objs.items() if not o.get("static")]
    pos = {oid: np.zeros((frames, 3)) for oid in dyn}
    vel = {oid: np.zeros((frames, 3)) for oid in dyn}
    angv = {oid: np.zeros((frames, 3)) for oid in dyn}
    orn_ = {oid: np.zeros((frames, 4)) for oid in dyn}
    rev = {body[n]: n for n in names}
    events, in_contact, last_t = [], set(), {}
    step = 0
    for f in range(frames):
        for oid in dyn:
            pq = p.getBasePositionAndOrientation(body[oid], **kw)
            vv = p.getBaseVelocity(body[oid], **kw)
            if oid in rodfr:
                pq, vv = _centre_state(pq, vv, *rodfr[oid])
            pos[oid][f], vel[oid][f] = pq[0], vv[0]
            if full_state:
                orn_[oid][f], angv[oid][f] = pq[1], vv[1]
        if f == frames - 1:
            break
        for _ in range(steps_per_frame):
            p.stepSimulation(**kw)
            step += 1
            now = set()
            for cp in p.getContactPoints(**kw):
                a, b = rev.get(cp[1]), rev.get(cp[2])
                if a and b and cp[8] < 1e-3:
                    now.add(tuple(sorted((a, b))))
            ts = step / sim_hz
            for pr in now - in_contact:
                if ts - last_t.get(pr, -1) > 4.0 / sim_hz:
                    events.append({"type": "contact", "pair": list(pr), "t": round(ts, 4), "frame": int(round(ts * fps))})
                last_t[pr] = ts
            for pr in now:
                last_t[pr] = ts
            in_contact = now
    out["states"] = {oid: {"pos": np.round(pos[oid], 5).tolist(), "vel": np.round(vel[oid], 5).tolist()} for oid in dyn}
    if full_state:
        for oid in dyn:
            out["states"][oid].update({"angvel": np.round(angv[oid], 5).tolist(), "orn": np.round(orn_[oid], 6).tolist()})
    out["events"] = events[:50]
    out["coefficients"] = {"per_body": coef, "rolling": roll, "achieved_pairs": achieved}
    out["ok"] = True
    # key quantities with the measurer's fits (u = world x, v = world z, metres)
    if phenomenon:
        rl = roles or default_roles(scene, phenomenon)
        tt = np.arange(frames) * DT_FRAME if fps == FPS else np.arange(frames) / fps
        tracks = {r: pos[oid][:, [0, 2]] for r, oid in rl.items()}
        diam = {r: 2 * objs[oid]["size"]["radius"] if "radius" in objs[oid]["size"] else objs[oid]["size"].get("x", 0)
                for r, oid in rl.items()}      # a box role (E1) uses its x size as the reference length
        res = fits.fit(phenomenon, tt, tracks, scale=1.0, diam=diam, fps=fps)
        out["key_quantities"] = res["quantities"]
        out["key_quantities_secondary"] = res["secondary"]
        out["fit"] = {"status": res["status"], "reason": res["reason"], "r2": res["r2"], "window": res.get("window")}
        missing = [q for q in PRIMARY[phenomenon] if q not in res["quantities"]]
        if missing:
            out["warnings"].append(f"key quantities not computable from simulation: {missing} ({res['reason']})")
    cam = scene.get("camera")
    if cam:
        out["visibility"] = visibility(scene, pos, cam, (out.get("fit") or {}).get("window"))
    out["summary_for_agent"] = summary(out, scene, phenomenon)
    return out


def visibility(scene, pos, cam, window=None):
    """in_frame_ratio / min_px_diameter over all frames; *_window over the phenomenon's fit window [i0, i1] (the window
    fits.py returns, as T-measure uses it), None without a window (PLAN v0.2.4).
    unoccluded_ratio_window (PLAN v0.2.6, D-025): over the window frames, rays from the camera to the object centre and
    4 edge points (centre +- 0.9 r along the camera's right / up) tested against the rendered set (backdrop.py); the
    share not blocked by it. Other scene objects are not occluders here."""
    vis, tris = {}, None
    for oid, P in pos.items():
        o = next(x for x in scene["objects"] if x["id"] == oid)
        rad = o["size"].get("radius") or 0.5 * max(o["size"].get(k, 0) for k in ("x", "y", "z"))
        uv, z = project(P, cam)
        dpx = sphere_px_diameter(P, rad, cam)
        inside = (z > 0) & (uv[:, 0] - dpx / 2 >= 0) & (uv[:, 0] + dpx / 2 <= WIDTH) & \
                 (uv[:, 1] - dpx / 2 >= 0) & (uv[:, 1] + dpx / 2 <= HEIGHT)
        vis[oid] = {"in_frame_ratio": round(float(inside.mean()), 3),
                    "min_px_diameter": round(float(dpx[inside].min()) if inside.any() else 0.0, 1),
                    "in_frame_ratio_window": None, "min_px_diameter_window": None, "unoccluded_ratio_window": None}
        if window:
            w = slice(int(window[0]), int(window[1]) + 1)
            iw, dw = inside[w], dpx[w]
            vis[oid]["in_frame_ratio_window"] = round(float(iw.mean()), 3) if len(iw) else None
            vis[oid]["min_px_diameter_window"] = round(float(dw[iw].min()), 1) if iw.any() else 0.0
            Pw = np.asarray(P, float)[w]
            if len(Pw):
                if tris is None:
                    tris = backdrop.backdrop_triangles(scene, {k: {"pos": v} for k, v in pos.items()})
                _, right, up = basis(np.asarray(cam["pos"], float), cam["look_at"])
                off = 0.9 * rad * np.array([[0, 0, 0], right, -right, up, -up])
                ok = backdrop.unoccluded(scene, None, cam, (Pw[:, None, :] + off[None]).reshape(-1, 3), tris)
                vis[oid]["unoccluded_ratio_window"] = round(float(ok.mean()), 3)
            else:
                vis[oid]["unoccluded_ratio_window"] = None
    return vis


def summary(out, scene, phenomenon):
    parts = [f"sim {out['sim_id']}: {'ok' if out['ok'] else 'FAILED'}."]
    if out.get("errors"):
        parts.append("errors: " + "; ".join(out["errors"][:3]))
    if out.get("key_quantities"):
        parts.append("key quantities: " + ", ".join(f"{k}={v:.4g}" for k, v in out["key_quantities"].items()))
    if out.get("fit", {}).get("status") == "unmeasurable":
        parts.append(f"fit problem: {out['fit']['reason']}")
    ev = out.get("events", [])
    if ev:
        parts.append("contacts: " + ", ".join(f"{'-'.join(e['pair'])}@{e['t']:.2f}s" for e in ev[:6]))
    for oid, v in out.get("visibility", {}).items():     # warn on the fit window only (PLAN v0.2.4)
        if v.get("in_frame_ratio_window") is not None:
            if v["in_frame_ratio_window"] < 1 or v["min_px_diameter_window"] < VIS_WARN_PX:
                parts.append(f"visibility {oid} in the measured window: in frame {v['in_frame_ratio_window']:.0%}, "
                             f"min diameter {v['min_px_diameter_window']} px")
        elif v["in_frame_ratio"] < 1 or v["min_px_diameter"] < VIS_WARN_PX:
            parts.append(f"visibility {oid}: in frame {v['in_frame_ratio']:.0%}, min diameter {v['min_px_diameter']} px")
        if v.get("unoccluded_ratio_window") is not None and v["unoccluded_ratio_window"] < 1:   # PLAN v0.2.6
            parts.append(f"occlusion {oid}: hidden behind the set (backdrop / floor / props) in the measured window, "
                         f"unoccluded {v['unoccluded_ratio_window']:.0%}")
    if out.get("warnings"):
        parts.append("warnings: " + "; ".join(out["warnings"][:3]))
    return " ".join(parts)
