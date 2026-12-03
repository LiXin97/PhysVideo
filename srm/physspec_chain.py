"""PhysSpec-Chain task generator (PLAN v0.2.8 §2.6, EXP-005): E1 ramp -> roll -> box, E2 three-ball chain.

python -m srm.physspec_chain --out <data/physspec/chain-v1> [--workers 32] [--n E1=300,E2=300] [--splits ...]
Writes visible/<split>/<id>.json, hidden/<split>/<id>.json, MANIFEST.json, report/{rejections.json, param_dist.json}.
Split tokens carry no hyphen (task ids are parsed as <code>-<split>-<idx> by the scorer): chaintrain (calibration
domain, bins 1/4), chaindev (select domain, bins 2/5), chaintest (test domain, bins 3/6). chaintest is generated
(simulated for the hidden reference and the rejection rules) but never written into the parameter-distribution
report (EXP-005: no distribution plots of the event-chain test set before 10-30).

Rules (EXP-005, task section; implementation-side choices are marked 'implementation note' and recorded):
- binned parameter: E1 box-ground friction mu in [0.2, 0.6], E2 restitution e in [0.5, 0.95]; 6 equal bins, the split's
  two bins alternate per task index; every other parameter over its full range.
- E1: ramp angle 15-35 deg, foot-to-box distance D in D_RANGE, ball-box restitution 0.3-0.8, m_box/m_ball 1-4 (log),
  t_hit 1.5-3.0 s, box at rest by 4.5 s, d_box 0.3-1.5 m, no second ball-box contact before the box stops, pure
  rolling on the ramp (contact-point slip), box does not tip, side view.
- E2: e (binned), m2/m1 and m3/m2 0.5-2 (log), v1 0.6-1.8 m/s, gap G23 0.4-1.5 m (surface to surface), first contact
  0.8-1.6 s, dt12 1.0-2.0 s, ball3 moves >= 16 frames after the 2nd contact, ball1 does not hit ball2 again before the
  2nd contact, ball2 does not hit ball3 again before ball3's fit window ends, all balls in frame and >= 20 px.
- colours: E2 three different colours, E1 ball and box different colours, from {red, blue, yellow, green, white,
  black} (+ brown for boxes, implementation note); written into the text, the object query, the appearance and the renderer-only
  object field `color` (textured materials take it as their base colour).
- implementation note: dense balls capped at 20 kg (diameter <= (6 * 20 / (pi rho))^(1/3)) so that 1-4x box masses stay plausible;
  box sizes per noun (BOXES); ramp = static box 0.06 m thick, tilted with init.orient_deg [0, theta, 0], its top face
  through the foot point (0, 0, 0); E2 on a long smooth table (as C3), sliding balls (friction 0, as P5 / C3).
"""
import argparse
import hashlib
import json
import math
import os
from multiprocessing import Pool

import numpy as np

from .camera import frame_side_view
from .consts import FPS, FRAMES, HEIGHT, MIN_BALL_PX, PRIMARY, TOLERANCE, WIDTH
from .physspec import BALLS, BINS, ENVS, PLANETS, base_scene, cap, fmt3, git_commit, sig3, where_phrase
from .sim import simulate, visibility

VERSION = "physspec-chain-v1.0"
SPLITS = {"chaintrain": "calib", "chaindev": "select", "chaintest": "test"}
SEED = {"chaintrain": 6006, "chaindev": 7007, "chaintest": 8008}      # x100000 + class*10000 + idx; disjoint from v1's
COUNTS = {"chaintrain": {"E1": 300, "E2": 300}, "chaindev": {"E1": 24, "E2": 24}, "chaintest": {"E1": 50, "E2": 50}}
PHEN = {"E1": "ramp_box", "E2": "ball_chain"}
KEY_RANGE = {"E1": (0.2, 0.6), "E2": (0.5, 0.95)}
COLORS = ["red", "blue", "yellow", "green", "white", "black"]
BOX_COLORS = COLORS + ["brown"]
BOXES = {  # implementation note: noun, x / y / z size ranges (m), z <= x enforced
    "calib": ("cardboard box", (0.30, 0.50), (0.30, 0.50), (0.25, 0.45)),
    "select": ("wooden crate", (0.35, 0.55), (0.35, 0.55), (0.30, 0.40)),   # implementation note: height capped (tipping)
    "test": ("plastic storage bin", (0.40, 0.60), (0.30, 0.45), (0.25, 0.40)),
}
RAMPS = {"calib": "wooden plank ramp", "select": "metal ramp", "test": "concrete ramp"}
TABLE = "long smooth wooden table"
MAX_BALL_KG = 20.0
RAMP_T = 0.06
D_RANGE = (0.5, 3.0)       # E1 foot-to-box distance: EXP-005 says 0.5-1.5; 3.0 per EXP-005b (draft, 2026-10-12)
MIN_PX = MIN_BALL_PX
CAND_KEYS = ("t_hit_design", "d_ball", "theta_deg", "D", "g", "release_s")
T_BUCKETS = (1.55, 1.8, 2.05, 2.3, 2.55, 2.95)


class Reject(Exception):
    def __init__(self, msg, info=None):
        super().__init__(msg)
        self.info = info          # design values of the rejected candidate, if drawn already (E1 candidate log)


def draw_bin(rng, cls, domain, kb):
    lo, hi = KEY_RANGE[cls]
    w = (hi - lo) / 6
    return kb, lo + w * (kb + rng.random())


def ball_dia_range(ball):
    """noun's plausible diameter range, capped so that the ball weighs <= MAX_BALL_KG."""
    dmin, dmax = ball[3]
    dcap = (6 * MAX_BALL_KG / (math.pi * ball[2])) ** (1 / 3)
    return dmin, min(dmax, dcap)


def mass_of(ball, d):
    return ball[2] * math.pi / 6 * d ** 3


def dia_for_mass(ball, m):
    return (6 * m / (math.pi * ball[2])) ** (1 / 3)


def env_g(rng, env):
    return 9.81 if env["id"] != "planet" else float(rng.choice([3.71, 1.62]))


def sphere(oid, d, m, app, color, pos, vel=(0, 0, 0)):
    return {"id": oid, "shape": "sphere", "size": {"radius": round(d / 2, 4)}, "mass": round(m, 4),
            "appearance": app, "color": color, "static": False,
            "init": {"pos": [round(v, 5) for v in pos], "vel": [round(v, 5) for v in vel], "angvel": [0, 0, 0]}}


def contact(a, b, e=0.0, f=0.0, rf=0.0):
    return {"pair": [a, b], "restitution": round(e, 4), "friction": round(f, 4), "rolling_friction": rf}


# ----------------------------------------------------------------------------------------------------- E1
def gen_e1(rng, domain, env, kb):
    b, mu = draw_bin(rng, "E1", domain, kb)
    ball = BALLS[domain][int(rng.integers(3))]
    lo, hi = ball_dia_range(ball)
    if lo > hi:
        raise Reject("ball size")
    d = float(rng.uniform(lo, hi))
    r = d / 2
    m = mass_of(ball, d)
    th = float(rng.uniform(15.0, 35.0))
    e = float(rng.uniform(0.3, 0.8))
    R = math.exp(rng.uniform(math.log(1.0), math.log(4.0)))
    g = env_g(rng, env)
    bn, bx_r, by_r, bz_r = BOXES[domain]
    bx, by, bz = (float(rng.uniform(*x)) for x in (bx_r, by_r, bz_r))
    bz = min(bz, bx)
    if r > 0.8 * bz:
        raise Reject("ball taller than box")
    # release distance s along the slope from a target d_box (rolling solid sphere, kink keeps v cos(theta),
    # 1-D impact): d = ((1+e)/(1+R))^2 (5/7) s sin(theta) cos^2(theta) / mu
    dt = float(rng.uniform(0.35, 1.4))
    f = (1 + e) / (1 + R)
    t = math.radians(th)
    s = dt * mu / (f * f * (5 / 7) * math.sin(t) * math.cos(t) ** 2)
    if not 0.15 <= s <= 2.6:
        raise Reject("release distance out of range")
    a_r = 5 / 7 * g * math.sin(t)
    v_g = math.sqrt(2 * a_r * s) * math.cos(t)
    # implementation note: D is solved from a target t_hit drawn uniformly over the rule's range (a uniform D left t_hit bunched
    # at its lower bound, found 2026-10-12); the draw is kept only if D falls inside D_RANGE
    t_tgt = float(rng.uniform(1.55, 2.95))
    D = (t_tgt - math.sqrt(2 * s / a_r)) * v_g
    if not D_RANGE[0] <= D <= D_RANGE[1]:
        raise Reject("D for the target t_hit out of range", {"t_hit_design": round(t_tgt, 3), "d_ball": round(d, 4),
                                                             "theta_deg": round(th, 3), "D": round(D, 4), "g": g,
                                                             "release_s": round(s, 4)})
    cb, cx = rng.choice(len(COLORS)), None
    bcol = COLORS[int(cb)]
    cx = str(rng.choice([c for c in BOX_COLORS if c != bcol]))
    noun = ball[0]
    app = f"{bcol} {noun}"
    bapp = f"{cx} {bn}"
    u = np.array([-math.cos(t), 0.0, math.sin(t)])          # up the slope
    n = np.array([math.sin(t), 0.0, math.cos(t)])           # slope normal
    c0 = u * s + n * r                                       # ball centre at release
    Lr = s + r + 0.35 + 0.1                                  # ramp length along the slope (0.1 m below the foot)
    rc = u * (Lr / 2 - 0.1) - n * (RAMP_T / 2)
    where, _ = where_phrase(env, g, with_g=False)
    ramp_app = RAMPS[domain]
    prompt = (f"A {app} rolls down a {ramp_app} in {env['prompt']}, rolls across the floor and knocks into a {bapp}, "
              f"which slides a short distance and stops. Static camera, side view, realistic.")
    sc = base_scene(g, env, prompt)
    sc["objects"] += [
        sphere("ball1", d, m, app, bcol, tuple(c0)),
        {"id": "box1", "shape": "box", "size": {"x": round(bx, 4), "y": round(by, 4), "z": round(bz, 4)},
         "mass": round(R * m, 4), "appearance": bapp, "color": cx, "static": False,
         "init": {"pos": [round(D + bx / 2, 5), 0, round(bz / 2, 5)], "vel": [0, 0, 0], "angvel": [0, 0, 0]}},
        {"id": "ramp", "shape": "box", "size": {"x": round(Lr, 4), "y": round(max(0.5, d + 0.2), 4), "z": RAMP_T},
         "mass": 0, "appearance": ramp_app, "static": True,
         "init": {"pos": [round(v, 5) for v in rc], "orient_deg": [0, round(th, 4), 0], "vel": [0, 0, 0],
                  "angvel": [0, 0, 0]}}]
    sc["contacts"] += [contact("ball1", "ramp", 0.0, 0.9, 0.0005), contact("ball1", "ground", 0.0, 0.6, 0.0005),
                       contact("ball1", "box1", e, 0.3, 0.0), contact("box1", "ground", 0.0, mu, 0.0)]
    top = u * (Lr - 0.1)
    frame_pts = [(top[0] - 0.1, 0, top[2] + d + 0.1), (D + bx + 1.5 * dt + 0.3, 0, 0), (0, 0, max(bz, d) + 0.1)]
    params = {"mu_box_ground": round(mu, 4), "e_ball_box": round(e, 4), "mass_ratio_box_ball": round(R, 4),
              "theta_deg": round(th, 3), "D": round(D, 4), "t_hit_design": round(t_tgt, 3), "release_s": round(s, 4), "d_ball": round(d, 4),
              "m_ball": round(m, 4), "box_size": [round(bx, 4), round(by, 4), round(bz, 4)], "m_box": round(R * m, 4),
              "g": g, "d_box_design": round(dt, 3)}
    v = {"noun": noun, "color": bcol, "d": d, "m": m, "box": bn, "bcolor": cx, "bsize": (bx, by, bz), "mb": R * m,
         "th": th, "D": D, "ramp": ramp_app, "where": where}
    return b, params, sc, frame_pts, v


def check_e1(sim, sc, params):
    st = sim["states"]
    ev = [x for x in sim["events"] if sorted(x["pair"]) == ["ball1", "box1"]]
    if not ev:
        raise Reject("no ball-box contact")
    vb = np.asarray(st["box1"]["vel"])
    sp = np.linalg.norm(vb[:, :2], axis=1)
    moving = np.where(sp > 1e-3)[0]
    if not len(moving):
        raise Reject("box never moves")
    t_stop = (moving[-1] + 1) / FPS
    if t_stop > 4.5:
        raise Reject("box not at rest by 4.5 s")
    if any(x["t"] > ev[0]["t"] + 0.15 and x["t"] < t_stop for x in ev[1:]):
        raise Reject("second ball-box contact before the box stops")
    q = np.asarray(st["box1"]["orn"])                      # (x, y, z, w); tilt of the box's z axis
    zx = 2 * (q[:, 0] * q[:, 2] + q[:, 3] * q[:, 1])
    zy = 2 * (q[:, 1] * q[:, 2] - q[:, 3] * q[:, 0])
    zz = 1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2)
    tilt = np.degrees(np.arccos(np.clip(zz / np.sqrt(zx ** 2 + zy ** 2 + zz ** 2), -1, 1)))
    if tilt.max() > 3.0:
        raise Reject("box tips")
    # pure rolling on the ramp: contact-point velocity v + w x (-r n) small while the ball is on the slope
    t = math.radians(params["theta_deg"])
    n = np.array([math.sin(t), 0.0, math.cos(t)])
    r = params["d_ball"] / 2
    P, V, W = (np.asarray(st["ball1"][k]) for k in ("pos", "vel", "angvel"))
    on = [k for k in range(1, len(P)) if P[k, 0] < -r * math.sin(t) - 0.02]
    if on:
        slip = np.linalg.norm(V[on] + np.cross(W[on], -r * n), axis=1)
        if (slip > 0.02 * np.linalg.norm(V[on], axis=1) + 2e-3).any():
            raise Reject("ball slips on the ramp")
    ach = sim["coefficients"]["achieved_pairs"]
    if abs(ach["box1-ground.friction"] - params["mu_box_ground"]) > 0.01 * params["mu_box_ground"]:
        raise Reject("box-ground friction not achieved")
    if abs(ach["ball1-box1.restitution"] - params["e_ball_box"]) > 0.01 * params["e_ball_box"]:
        raise Reject("ball-box restitution not achieved")
    kq = sim["key_quantities"]
    if not 1.5 <= kq["t_hit_s"] <= 3.0:
        raise Reject("t_hit out of range")
    if not 0.3 <= kq["d_box_m"] <= 1.5:
        raise Reject("d_box out of range")


# ----------------------------------------------------------------------------------------------------- E2
def gen_e2(rng, domain, env, kb):
    b, e = draw_bin(rng, "E2", domain, kb)
    q12 = math.exp(rng.uniform(math.log(0.5), math.log(2.0)))
    q23 = math.exp(rng.uniform(math.log(0.5), math.log(2.0)))
    v1 = float(rng.uniform(0.6, 1.8))
    G23 = float(rng.uniform(0.4, 1.5))
    tc1 = float(rng.uniform(0.85, 1.55))
    g = env_g(rng, env)
    group = BALLS[domain]
    b1 = group[int(rng.integers(3))]
    lo, hi = ball_dia_range(b1)
    if lo > hi:
        raise Reject("ball size")
    d1 = float(rng.uniform(lo, hi))
    m1 = mass_of(b1, d1)
    balls, ds, ms = [b1], [d1], [m1]
    for q in (q12, q23):
        m = ms[-1] * q
        ok = []
        for bb in group:
            dd = dia_for_mass(bb, m)
            lo, hi = ball_dia_range(bb)
            if lo <= dd <= hi:
                ok.append((bb, dd))
        if not ok:
            raise Reject("no noun fits the mass ratio")
        bb, dd = ok[int(rng.integers(len(ok)))]
        balls.append(bb), ds.append(dd), ms.append(m)
    if min(abs(ds[i] - ds[j]) for i in range(3) for j in range(i + 1, 3)) < 0.02:
        raise Reject("ball sizes too similar")
    v2 = (1 + e) * ms[0] / (ms[0] + ms[1]) * v1
    v3 = (1 + e) * ms[1] / (ms[1] + ms[2]) * v2
    dt12 = G23 / v2
    if not 0.95 <= dt12 <= 2.05:
        raise Reject("dt12 estimate out of range")
    if tc1 + dt12 + 1.0 > 4.9:
        raise Reject("ball3 not visible long enough")
    cols = [str(c) for c in rng.choice(COLORS, 3, replace=False)]
    Ht = float(rng.uniform(0.75, 1.0))
    r = [x / 2 for x in ds]
    x1 = 0.0
    x2 = x1 + r[0] + v1 * tc1 + r[1]
    x3 = x2 + r[1] + G23 + r[2]
    end3 = x3 + v3 * (5.0 - tc1 - dt12) + r[2]
    apps = [f"{c} {bb[0]}" for c, bb in zip(cols, balls)]
    where, _ = where_phrase(env, g, with_g=False)
    prompt = (f"Three balls in a row on a {TABLE} in {env['prompt']}: a {apps[0]} rolls into a resting {apps[1]}, "
              f"which rolls on and knocks a resting {apps[2]}. Static camera, side view, realistic.")
    sc = base_scene(g, env, prompt)
    sc["objects"] += [sphere("ball1", ds[0], ms[0], apps[0], cols[0], (x1, 0, Ht + r[0]), (v1, 0, 0)),
                      sphere("ball2", ds[1], ms[1], apps[1], cols[1], (x2, 0, Ht + r[1])),
                      sphere("ball3", ds[2], ms[2], apps[2], cols[2], (x3, 0, Ht + r[2]))]
    tl = end3 + 1.0 - (x1 - r[0] - 0.4)
    sc["objects"].append({"id": "table", "shape": "box", "size": {"x": round(tl, 4), "y": 0.8, "z": round(Ht, 4)},
                          "mass": 0, "appearance": TABLE, "static": True,
                          "init": {"pos": [round(x1 - r[0] - 0.4 + tl / 2, 4), 0, round(Ht / 2, 4)], "vel": [0, 0, 0],
                                   "angvel": [0, 0, 0]}})
    sc["contacts"] += [contact("ball1", "ball2", e), contact("ball2", "ball3", e), contact("ball1", "ball3", e)] + \
        [contact(x, y) for x in ("ball1", "ball2", "ball3") for y in ("table", "ground")]
    x_fit_end = x3 + v3 * 1.0 + r[2]
    frame_pts = [(x1 - r[0] - 0.2, 0, Ht), (x_fit_end + 0.3, 0, Ht), (0, 0, Ht + 2 * max(r) + 0.15), (0, 0, Ht - 0.3)]
    params = {"e": round(e, 4), "m_ratio_21": round(q12, 4), "m_ratio_32": round(q23, 4), "v1": round(v1, 4),
              "G23": round(G23, 4), "t_c1_nominal": round(tc1, 3), "table_height": round(Ht, 3), "g": g,
              "d": [round(x, 4) for x in ds], "m": [round(x, 4) for x in ms]}
    v = {"balls": [bb[0] for bb in balls], "colors": cols, "d": ds, "m": ms, "G23": G23, "where": where}
    return b, params, sc, frame_pts, v


def check_e2(sim, sc, params):
    ev = sim["events"]
    pairs = [tuple(sorted(x["pair"])) for x in ev if "table" not in x["pair"] and "ground" not in x["pair"]]
    tev = [x["t"] for x in ev if "table" not in x["pair"] and "ground" not in x["pair"]]
    if len(pairs) < 2 or pairs[0] != ("ball1", "ball2") or pairs[1] != ("ball2", "ball3"):
        raise Reject("contacts out of order")
    tc1, tc2 = tev[0], tev[1]
    if not 0.8 <= tc1 <= 1.6:
        raise Reject("first contact out of range")
    fit_end = tc2 + (2 + 10) / FPS
    for p_, t_ in zip(pairs[2:], tev[2:]):
        if t_ < fit_end:
            raise Reject("extra contact before ball3's fit window ends")
    if tc2 + 1.0 > (FRAMES - 1) / FPS:
        raise Reject("ball3 moves < 16 frames after the 2nd contact")
    ach = sim["coefficients"]["achieved_pairs"]
    for k in ("ball1-ball2.restitution", "ball2-ball3.restitution"):
        if abs(ach[k] - params["e"]) > 0.01 * params["e"]:
            raise Reject("restitution not achieved")
    kq = sim["key_quantities"]
    if not 1.0 <= kq["dt12_s"] <= 2.0:
        raise Reject("dt12 out of range")


# ----------------------------------------------------------------------------------------------------- text
def text_e1(tpl, v, tg):
    T, Db = fmt3(tg["t_hit_s"]), fmt3(tg["d_box_m"])
    ball = f"{v['color']} {v['noun']} ({v['d']:.2f} m across, {v['m']:.2f} kg)"
    x, y, z = v["bsize"]
    box = f"{v['bcolor']} {v['box']} ({x:.2f} m long, {y:.2f} m wide, {z:.2f} m tall, {v['mb']:.2f} kg)"
    th, D = f"{v['th']:.0f}", f"{v['D']:.2f}"
    return [f"{cap(v['where'])}, a {ball} is released from rest on a {v['ramp']} inclined at {th}°. It rolls down, "
            f"rolls across the floor and hits a {box} that stands {D} m from the foot of the ramp. The ball should "
            f"reach the box {T} s after it is released, and the box should slide {Db} m before it stops.",
            f"Put a {v['ramp']} at {th}° {v['where']} and place a {box} on the floor {D} m beyond the foot of the "
            f"ramp. Let a {ball} roll down from rest. Impact on the box at t = {T} s after release; the box then "
            f"slides {Db} m and comes to rest.",
            f"Ramp and box {v['where']}: ramp = {v['ramp']}, incline {th}°; ball = {ball}, starts at rest on the "
            f"ramp; box = {box}, {D} m from the ramp's foot. Time from release to impact {T} s; distance the box "
            f"slides {Db} m.",
            f"Show a {ball} rolling down a {v['ramp']} tilted {th}° {v['where']} and knocking a {box} placed {D} m "
            f"past the bottom of the ramp. It should hit the box {T} s after being let go, pushing the box {Db} m "
            f"along the floor."][tpl]


def text_e2(tpl, v, tg):
    R, dt = fmt3(tg["v3_over_v1"]), fmt3(tg["dt12_s"])
    b = [f"{c} {n} ({d:.2f} m across, {m:.2f} kg)" for c, n, d, m in zip(v["colors"], v["balls"], v["d"], v["m"])]
    G = f"{v['G23']:.2f}"
    c = v["colors"]
    return [f"{cap(v['where'])}, three balls lie in a line on a long smooth table: a {b[0]}, then a {b[1]}, then a "
            f"{b[2]}, with a gap of {G} m between the second and the third. The {c[0]} ball rolls into the {c[1]} "
            f"one, which rolls on and hits the {c[2]} one. The two impacts should be {dt} s apart, and the {c[2]} "
            f"ball should leave at {R} times the {c[0]} ball's incoming speed.",
            f"Three-ball chain on a smooth table {v['where']}: incoming {b[0]}; resting {b[1]}; resting {b[2]} "
            f"placed {G} m (surface to surface) beyond the second ball. Time between the first and the second "
            f"collision: {dt} s. Speed of the third ball after it is struck divided by the first ball's speed: {R}.",
            f"Show a {b[0]} rolling along a long smooth table {v['where']} into a resting {b[1]}; the {c[1]} ball "
            f"then travels {G} m and strikes a resting {b[2]}. Make the second collision happen {dt} s after the "
            f"first, with the {c[2]} ball moving off at {R} of the {c[0]} ball's original speed.",
            f"{cap(v['where'])}, a {b[0]} knocks a {b[1]} into a {b[2]} on a smooth table; the gap between the "
            f"{c[1]} and the {c[2]} ball is {G} m. The {c[2]} ball's speed right after it is hit should be {R} "
            f"times the {c[0]} ball's speed before the first impact, and the impacts should be {dt} s apart."][tpl]


def visible_objects(cls, v):
    if cls == "E1":
        return [{"id": "ball1", "query": f"{v['color']} {v['noun']}", "diameter_m": round(v["d"], 3)},
                {"id": "box1", "query": f"{v['bcolor']} {v['box']}", "size_m": [round(x, 3) for x in v["bsize"]]}]
    return [{"id": f"ball{i + 1}", "query": f"{c} {n}", "diameter_m": round(d, 3)}
            for i, (c, n, d) in enumerate(zip(v["colors"], v["balls"], v["d"]))]


# ----------------------------------------------------------------------------------------------------- one task
def make_task(args):
    split, cls, idx, seed = args
    domain = SPLITS[split]
    phen = PHEN[cls]
    rng = np.random.default_rng(seed)
    kb = BINS[domain][idx % 2]
    rej = {}
    cands = []      # E1: design values + outcome of every candidate with a drawn target t_hit (registered 10-12 item 4)
    for attempt in range(2000):
        env = ENVS[domain][int(rng.integers(3))]
        stage = "pre"
        try:
            b, params, sc, frame_pts, v = (gen_e1 if cls == "E1" else gen_e2)(rng, domain, env, kb)
            stage = "sim"
            sc["camera"] = frame_side_view(np.array(frame_pts), fov_deg=40.0, margin=0.12)
            sim = simulate(sc, phen, full_state=True)
            if not sim["ok"]:
                raise Reject("simulation failed: " + "; ".join(sim["errors"])[:80])
            if sim["fit"]["status"] != "ok" or any(q not in sim["key_quantities"] for q in PRIMARY[phen]):
                raise Reject("fit failed: " + str(sim["fit"]["reason"])[:60])
            (check_e1 if cls == "E1" else check_e2)(sim, sc, params)
            dyn = [o["id"] for o in sc["objects"] if not o.get("static")]
            pos = {oid: np.array(sim["states"][oid]["pos"]) for oid in dyn}
            if cls == "E2":       # balls in frame over the whole fit window (and ball1 from the start)
                w = sim["fit"]["window"]
                pos = {k: p_[0:w[1] + 1] for k, p_ in pos.items()}
            vis = visibility(sc, pos, sc["camera"])
            if any(vis[o]["in_frame_ratio"] < 1.0 or vis[o]["min_px_diameter"] < MIN_PX for o in dyn if o.startswith("ball")):
                raise Reject("ball out of frame or < 20 px")
            if cls == "E1" and vis["box1"]["in_frame_ratio"] < 1.0:
                raise Reject("box out of frame")
        except Reject as e:
            k = f"{stage}: " + str(e).split(":")[0]      # pre = redraw before simulating; sim = a rule on the simulation
            rej[k] = rej.get(k, 0) + 1
            if cls == "E1" and (stage == "sim" or e.info):
                cands.append(dict(e.info or {q: params[q] for q in CAND_KEYS}, outcome=k))
            continue
        if cls == "E1":
            cands.append(dict({q: params[q] for q in CAND_KEYS}, outcome="accepted",
                              t_hit_sim=round(sim["key_quantities"]["t_hit_s"], 4)))
        kq = sim["key_quantities"]
        targets = [{"name": q, "value": sig3(kq[q])} for q in PRIMARY[phen]]
        tg = {t["name"]: t["value"] for t in targets}
        tpl = int(rng.integers(4))
        tid = f"{cls}-{split}-{idx:04d}"
        for st in sim["states"].values():        # full state was for the checks only; keep the hidden file lean
            st.pop("angvel", None), st.pop("orn", None)
        visible = {"task_id": tid, "phenomenon": phen,
                   "text": (text_e1 if cls == "E1" else text_e2)(tpl, v, tg),
                   "objects": visible_objects(cls, v), "targets": targets,
                   "render": {"fps": FPS, "frames": FRAMES, "resolution": [WIDTH, HEIGHT]}}
        hidden = {"task_id": tid, "split": split, "domain": domain, "phenomenon": phen, "class": cls,
                  "template_id": env["id"], "text_template": tpl, "param_bin": b + 1, "params": params, "scene": sc,
                  "key_quantities": kq, "key_quantities_secondary": sim["key_quantities_secondary"],
                  "tolerance": {q: list(TOLERANCE[q]) for q in PRIMARY[phen]}, "sim_fit": sim["fit"],
                  "sim_events": sim["events"], "sim_id": sim["sim_id"], "visibility": vis, "seed": seed,
                  "attempts": attempt + 1, "rejections": rej, "generator": VERSION, "_cands": cands}
        return visible, hidden
    return None, {"task_id": f"{cls}-{split}-{idx:04d}", "failed": True, "rejections": rej, "_cands": cands}


def cand_report(cs, rates_only):
    """E1 candidates that got a target t_hit: outcome counts per target-t_hit bucket, diameters of accepted vs rejected
    (registered 10-12: check the t_hit upper end bucket by bucket; record the rejected candidates' diameter and t_hit)."""
    def rate(sub):
        n = len(sub)
        return {"candidates": n, "accepted": sum(c["outcome"] == "accepted" for c in sub),
                "rejection_rate": round(1 - sum(c["outcome"] == "accepted" for c in sub) / max(1, n), 4)}
    out = {"all": rate(cs), "per_g": {str(g): rate([c for c in cs if c["g"] == g]) for g in sorted({c["g"] for c in cs})}}
    if rates_only:
        return out
    bk = {}
    for lo, hi in zip(T_BUCKETS[:-1], T_BUCKETS[1:]):
        sub = [c for c in cs if lo <= c["t_hit_design"] < hi or (hi == T_BUCKETS[-1] and c["t_hit_design"] == hi)]
        oc = {}
        for c in sub:
            oc[c["outcome"]] = oc.get(c["outcome"], 0) + 1
        bk[f"{lo:.2f}-{hi:.2f}"] = dict(rate(sub), outcomes=dict(sorted(oc.items(), key=lambda x: -x[1])))
    out["per_t_hit_design_bucket"] = bk

    def q(xs):
        return [round(float(v), 4) for v in np.percentile(xs, [0, 25, 50, 75, 100])] if xs else None
    out["d_ball_quantiles_0_25_50_75_100"] = {
        "accepted": q([c["d_ball"] for c in cs if c["outcome"] == "accepted"]),
        "rejected_sim": q([c["d_ball"] for c in cs if c["outcome"].startswith("sim:")]),
        "rejected_pre_D": q([c["d_ball"] for c in cs if c["outcome"].startswith("pre:")])}
    out["t_hit_design_quantiles_0_25_50_75_100"] = {
        "accepted": q([c["t_hit_design"] for c in cs if c["outcome"] == "accepted"]),
        "rejected_sim": q([c["t_hit_design"] for c in cs if c["outcome"].startswith("sim:")]),
        "rejected_pre_D": q([c["t_hit_design"] for c in cs if c["outcome"].startswith("pre:")])}
    out["t_hit_sim_accepted_quantiles"] = q([c["t_hit_sim"] for c in cs if c["outcome"] == "accepted"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--splits", default="chaintrain,chaindev,chaintest")
    ap.add_argument("--n", default=None, help="override counts for a trial run, e.g. E1=30,E2=30 (all splits)")
    a = ap.parse_args()
    over = dict((k, int(x)) for k, x in (y.split("=") for y in a.n.split(","))) if a.n else None
    commit = git_commit()
    jobs = []
    for split in a.splits.split(","):
        for ci, cls in enumerate(("E1", "E2")):
            n = over[cls] if over else COUNTS[split][cls]
            jobs += [(split, cls, i, SEED[split] * 100000 + (ci + 1) * 10000 + i) for i in range(n)]
    with Pool(a.workers) as pool:
        res = pool.map(make_task, jobs, chunksize=1)
    man = {"version": VERSION, "generator_commit": commit, "seeds": SEED, "seed_rule": "SEED[split]*100000 + (class 1|2)*10000 + idx",
           "counts": {}, "splits": {}, "template_counts": {}, "rejection_rate_after_sim": {}, "hidden_sha256": {},
           "failed": []}
    rej = {}
    dist = {}
    cand = {}
    for (split, cls, i, seed), (vis, hid) in zip(jobs, res):
        cs = hid.pop("_cands", [])
        if cs:
            cand.setdefault(split, []).extend(dict(c, task=f"{cls}-{split}-{i:04d}") for c in cs)
        rr = rej.setdefault(split, {}).setdefault(cls, {"tasks": 0, "attempts": 0, "reasons": {}})
        rr["tasks"] += 1
        for k, x in hid["rejections"].items():
            rr["reasons"][k] = rr["reasons"].get(k, 0) + x
        rr["attempts"] += hid.get("attempts", sum(hid["rejections"].values()))
        if vis is None:
            man["failed"].append(hid["task_id"])
            continue
        for kind, obj in (("visible", vis), ("hidden", hid)):
            d = os.path.join(a.out, kind, split)
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, vis["task_id"] + ".json")
            txt = json.dumps(obj, indent=1)
            with open(p + ".tmp", "w") as f:
                f.write(txt)
            os.replace(p + ".tmp", p)
            if kind == "hidden":
                man["hidden_sha256"][vis["task_id"]] = hashlib.sha256(txt.encode()).hexdigest()
        man["splits"].setdefault(split, []).append(vis["task_id"])
        tpl = hid["template_id"] if hid["template_id"] != "planet" else f"planet ({PLANETS[hid['params']['g']]})"
        tc = man["template_counts"].setdefault(split, {}).setdefault(cls, {})
        tc[tpl] = tc.get(tpl, 0) + 1        # task counts per template only (registered 10-12: test-domain composition)
        if split != "chaintest":                 # EXP-005: no distribution report of the event-chain test set
            dd = dist.setdefault(split, {}).setdefault(cls, {"params": [], "key_quantities": [], "env": [], "bin": []})
            dd["params"].append(hid["params"])
            dd["key_quantities"].append(hid["key_quantities"])
            dd["env"].append(hid["template_id"])
            dd["bin"].append(hid["param_bin"])
    for split, x in rej.items():
        for cls, rr in x.items():
            rr["rejection_rate"] = round(1 - rr["tasks"] / max(1, rr["attempts"]), 4)
            n_sim = rr["tasks"] + sum(v for k, v in rr["reasons"].items() if k.startswith("sim:"))
            rr["simulated_candidates"] = n_sim
            rr["rejection_rate_after_sim"] = round(1 - rr["tasks"] / max(1, n_sim), 4)
            man["rejection_rate_after_sim"].setdefault(split, {})[cls] = rr["rejection_rate_after_sim"]
    man["counts"] = {s: len(v) for s, v in man["splits"].items()}
    os.makedirs(os.path.join(a.out, "report"), exist_ok=True)
    rep_c = {}       # chaintest: rejection rates only (overall and per g), never the per-candidate values
    for split, cs in cand.items():
        rep_c[split] = cand_report(cs, split == "chaintest")
        if split != "chaintest":
            p = os.path.join(a.out, "report", f"e1_candidates_{split}.jsonl")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p + ".tmp", "w") as f:
                f.writelines(json.dumps(c) + "\n" for c in cs)
            os.replace(p + ".tmp", p)
    for name, obj in (("rejections.json", rej), ("param_dist.json", dist), ("e1_candidates_summary.json", rep_c)):
        with open(os.path.join(a.out, "report", name), "w") as f:
            json.dump(obj, f, indent=1)
    with open(os.path.join(a.out, "MANIFEST.json.tmp"), "w") as f:
        json.dump(man, f, indent=1)
    os.replace(os.path.join(a.out, "MANIFEST.json.tmp"), os.path.join(a.out, "MANIFEST.json"))
    print("PHYSSPEC_CHAIN_DONE", man["counts"], "failed", len(man["failed"]))
    print(json.dumps(rej, indent=1))


if __name__ == "__main__":
    main()
