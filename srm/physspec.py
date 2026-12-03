"""PhysSpec v1 task generator (PLAN v0.1.1 §2). Single-phenomenon tasks P1-P5; composites C1-C3 come later.

python -m srm.physspec --out <data/physspec/v1> [--workers 32]
Writes visible/<split>/<id>.json (agent-visible), hidden/<split>/<id>.json (canonical SceneSpec + simulated key
quantities = hidden reference), MANIFEST.json (ids, counts, seeds, generator commit, sha256 of hidden files) and
report/param_dist.json. Deterministic given the seeds below.

Rules implemented (PLAN §2.1, §2.4, §2.5):
- key parameter per phenomenon split into 6 equal bins: calib-domain (calib-eval, train-pool) bins {1,4},
  select {2,5}, test {3,6}; other parameters drawn over their full range; frame-budget constraints by rejection.
- 9 environment templates (3 per domain), 3 ball-appearance groups (1 per domain); planet surface (test) only with g != 9.81.
- visible targets = canonical simulation values to 3 significant figures; text numbers are generated from targets.
- added implementation-side rejection: tracked object >= MIN_PX px across and fully in frame during
  the fitted window; canonical simulation fit must succeed.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
from multiprocessing import Pool

import numpy as np

from .camera import frame_side_view
from .consts import FPS, FRAMES, HEIGHT, MIN_BALL_PX, PRIMARY, TOLERANCE, WIDTH
from .sim import simulate, visibility

VERSION = "physspec-v1.0"
MIN_PX = MIN_BALL_PX
SPLITS = {"train": "calib", "cal": "calib", "sel": "select", "test": "test", "selpool": "select",
          "t19b": "test",   # t19b: EXP-019b new test-domain batch (new_split below, seed 4019; D-142)
          "t21b": "test",   # t21b: EXP-021b fresh projectile batch (new_split, seed 4020; D-145)
          "t26e": "test",   # t26e: EXP-026 (e) compound pendulum (rod_mass), new_split seed 4026 (D-146 add. 9)
          "t26e2": "test",  # t26e2: EXP-026e2 compound pendulum, period hidden / own-sim, new_split seed 4126 (D-150)
          "t30": "test",    # t30: EXP-030 new test-domain batch as t19b (150 collision_projectile + 50 collision), seed 4030 (D-154)
          "test2": "test",  # test2: EXP-034 unseen test split, test-set make-up scaled to 150 (5 x 24 single + 30 collision_projectile), seed 4034 (D-177)
          "test3": "test",  # test3: EXP-052 sealed test split (D-221 add. 9), test-set make-up scaled to 300 (5 x 48 single + 60 collision_projectile), seed 4352; only used by EXP-052
          "t35b": "test",   # t35b: EXP-035b composite batch as t30 (150 collision_projectile + 50 collision) under the GEOM35 constraints, seed 4035 (D-177 add. 21)
          "t44": "test",    # t44: EXP-044 feedback-mismatch batch as t30 (150 collision_projectile + 50 collision), seed 4044 (D-184 add. 11); extras beyond 150/50 are dedup spares, the task list file defines the set
          "t43h": "test",   # t43h: sealed held-out set (EXP-042/043, D-185 add. 3): 150 collision_projectile + 50 collision as t19b, seed 4430; no model runs on it before the final policy is frozen
          "t89hs": "select",  # t89hs: EXP-089 (R2a hard-tier extension, 100 new C2 hard tasks): pendulum_collision under the select-domain rules as t43hs, seed 20261105 (candidate stream up to 400, dedup before any render)
          "t43hs": "select",  # t43hs: t43h's C2 part: 40 pendulum_collision under the sel (select-domain) rules, seed 4430; sealed as t43h
          "t46": "test",    # t46: EXP-046 sealed 300-task screening candidates (up to 900 collision_projectile + 400 collision, seed 4046, test-domain rules as t30; D-204)
          "t146": "test",   # t146: EXP-046c sealed 300-task screening candidates (up to 900 collision_projectile + 400 collision, seed 4146, test-domain rules as t46; D-302 add. 3)
          "t246": "test",   # t246: EXP-046e sealed 300-task screening candidates (up to 900 collision_projectile + 400 collision, seed 4246, test-domain rules as t146; D-334)
          "t346": "test",   # t346: EXP-046f sealed k=0 confirmation candidates (up to 1500 collision_projectile + 500 collision, seed 4346, test-domain rules as t246; D-381 / D-382)
          "t46c3": "t43train",   # t46c3: EXP-046 step 0 transfer-validation batch (100 collision_projectile, seed 40461), same generation rules as t43tr (D-204)
          "t43tr": "t43train",   # t43tr: EXP-043 training batch, new GPT-6.1 templates / environments (T43_JSON), calib (training) bins; needs t43_templates.json
          "t31d": "calib",  # t31d: EXP-031d new-question candidates (#682 A, D-205), same rules as t31, C3 : P5 = 3 : 1 (900 collision_projectile + 300 collision), seed 4205
          "t31dx": "calib",  # t31dx: EXP-031d extra P5 candidates (10-22: seed 4205 stream continued, index 300+, 100 collision), same rules as t31d
          "t31e": "calib",  # t31e: EXP-031e hard-pool candidates (D-211), same rules as t31 / t31d, C3 : P5 = 3 : 1 (up to 3000 collision_projectile + 1000 collision), seed 4211
          "t51x": "select",  # t51x: EXP-051 extra dev candidates P1/P2/P5 (D-216 add. 7: seed 4053, select-domain rules), used when sel + selpool run out
          "t47": "select",  # t47: EXP-047 development tasks (C3 : P5 = 3 : 1, select-domain rules, seed 4047; generated by tools/exp047/gen47.py, D-210 add. 3)
          "t54n": "test",   # t54n: EXP-054 X-normal candidates (P1-P5, seed 5401; first 20 per phenomenon after dedup are used), test-domain rules
          "t54p": "test",   # t54p: EXP-054 hard-P5 candidates (collision, up to 2000, seed 5402, screened in generation order), test-domain rules
          "t54c": "test",   # t54c: EXP-054 hard-C3 candidates (collision_projectile, up to 1600, seed 5403, screened in generation order), test-domain rules
          "t54r": "test",   # t54r: EXP-054 R-test candidates for the residual stage (P1-P5, seed 5404; first 160 per phenomenon after dedup), test-domain rules
          "t54n2": "test",  # t54n2: EXP-054 v1.1 top-up of t54n (seed 5401 stream continued from index 28, test-domain rules)
          "t54r2": "test",  # t54r2: EXP-054 v1.1 top-up of t54r (seed 5404 stream continued from index 180, test-domain rules)
          "t71dev": "test",  # t71dev: EXP-071 development tasks (P5 collision only, seed 71002; first 30 kept after dedup), test-domain rules
          "t71": "test",     # t71: EXP-071 test candidates (P5 collision only, seed 71001; kept in generation order after dedup), test-domain rules
          "t71b": "test",    # t71b: EXP-071 top-up of t71 (seed 71001 stream continued from index 5000, test-domain rules; the kept t71 list was 575 < the ~700 needed)
          "t31": "calib",   # t31: EXP-031 training batch, train-domain rules (calib bins / templates), 450 collision_projectile + 150 collision, seed 4031 (D-163)
          "t75": "test",     # t75: EXP-075 new hard-set candidates (C3 + P5, seed 75001), test-domain rules as t19b; the kept 120 are listed in exp/results/EXP-075/tasks_t75.txt
          "t75b": "test",    # t75b: EXP-075 C3 stream continued from index 400 (same seed 75001; the 700 candidates of t75 left 48 C3 / 6 P5 after the 5 % near-duplicate rule)
          "t75c": "test",    # t75c: EXP-075 P5 stream continued from index 300 (same seed 75001)
          "t64dev": "calib"}   # t64dev: EXP-064 dev candidate stream, train-domain rules as t31, new_split seed 64001 (C3 = collision_projectile, P5 = collision); the 100 kept tasks are listed in exp/results/EXP-064/tasks_t64dev.txt
BINS = {"calib": (0, 3), "select": (1, 4), "test": (2, 5), "t43train": (0, 3)}
COUNTS = {"cal": [20, 19, 19, 19, 19], "sel": [29, 29, 29, 29, 28], "test": [48] * 5,
          "train": [400] * 5, "selpool": [20] * 5}
SEED = {"train": 1001, "cal": 2002, "sel": 3003, "test": 4004, "selpool": 5005}
PHEN = ["freefall", "projectile", "bounce", "pendulum", "collision"]
COMPOSITE = {"cal": "projectile_bounce", "train": "projectile_bounce", "sel": "pendulum_collision",
             "test": "collision_projectile"}            # PLAN §2.2: one composite per domain
COMPOSITE_COUNTS = {"cal": 24, "train": 500, "sel": 36, "test": 60}
CODE = {"freefall": "P1", "projectile": "P2", "bounce": "P3", "pendulum": "P4", "collision": "P5",
        "projectile_bounce": "C1", "pendulum_collision": "C2", "collision_projectile": "C3"}
KEY_RANGE = {"freefall": (1.0, 12.0), "projectile": (20.0, 70.0), "bounce": (0.6, 0.9), "pendulum": (0.25, 1.5),
             "collision": (math.log(0.5), math.log(4.0)), "projectile_bounce": (0.6, 0.9),
             "pendulum_collision": (math.log(0.5), math.log(4.0)), "collision_projectile": (math.log(0.5), math.log(4.0))}
PLANETS = {9.81: "Earth", 3.71: "Mars", 1.62: "the Moon"}

ENVS = {
    "calib": [
        {"id": "lab", "where": "in a bright physics lab", "floor": "the lab's tiled floor", "ground": "lab_tile",
         "prompt": "a bright physics laboratory with white walls and a tiled floor"},
        {"id": "studio", "where": "in a photo studio with a plain grey backdrop", "floor": "the studio floor",
         "ground": "studio_grey", "prompt": "a photo studio with a seamless plain grey backdrop"},
        {"id": "living", "where": "in a cozy living room", "floor": "a wooden floor", "ground": "wood_floor",
         "prompt": "a cozy living room with a sofa and a wooden floor"}],
    "select": [
        {"id": "gym", "where": "in a school gym", "floor": "the gym floor", "ground": "gym_floor",
         "prompt": "an indoor school gymnasium with a polished wooden court"},
        {"id": "warehouse", "where": "in a large warehouse", "floor": "the concrete floor", "ground": "concrete",
         "prompt": "a large warehouse with shelves and a concrete floor"},
        {"id": "park", "where": "on a grassy park lawn", "floor": "the lawn", "ground": "grass",
         "prompt": "a sunny park with a short-cut grass lawn and trees"}],
    "test": [
        {"id": "court", "where": "on an outdoor basketball court", "floor": "the court surface", "ground": "asphalt",
         "prompt": "an outdoor basketball court on a clear day"},
        {"id": "tabletop", "where": "in a close-up scene beside a large wooden workbench", "floor": "the workshop floor",
         "ground": "wood_floor", "prompt": "a workshop with a large wooden workbench, close-up view"},
        {"id": "planet", "where": "on the rocky surface of {planet}", "floor": "the dusty ground", "ground": "regolith",
         "prompt": "a barren rocky planetary surface under a dark sky"}],
}
BALLS = {  # (noun, appearance for the renderer / prompt, density kg/m^3, plausible diameter range m) - PLAN v0.2.1 §2.4, D-012
    "calib": [("rubber ball", "red rubber ball", 1100.0, (0.10, 0.50)),
              ("basketball", "orange basketball", 80.0, (0.23, 0.25)),
              ("inflatable beach ball", "colorful striped inflatable beach ball", 20.0, (0.30, 0.50))],
    "select": [("steel ball", "polished steel ball", 7800.0, (0.10, 0.50)),
               ("wooden ball", "varnished wooden ball", 700.0, (0.10, 0.50)),
               ("glass ball", "clear glass ball", 2500.0, (0.10, 0.40))],
    "test": [("bowling ball", "dark blue bowling ball", 1270.0, (0.21, 0.23)),
             ("medicine ball", "black leather medicine ball", 180.0, (0.30, 0.40)),
             ("clay ball", "grey clay ball", 1800.0, (0.10, 0.50))],
}


# EXP-043 (D-185 add. 3): training-split domain "t43train" = new environments / object combos / wordings written by GPT-6.1 (reviewed
# and frozen by the authors), loaded from data/physspec/t43_templates.json (or $PHYSSPEC_T43_TEMPLATES); parameter bins = the calib (training)
# bins. Absent file = the domain does not exist and every existing split is unchanged.
T43_JSON = os.environ.get("PHYSSPEC_T43_TEMPLATES") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "physspec",
                                                                    "t43_templates.json")
T43_REQUIRED = {  # fields every wording of a family must contain (given quantities + the targets)
    "freefall": ("noun", "d", "h", "where", "G"), "projectile": ("noun", "d", "where", "hr", "tf"),
    "bounce": ("noun", "d", "h0", "where", "r", "dt"), "pendulum": ("noun", "d", "th", "where", "T"),
    "collision": ("noun", "d1", "d2", "v1", "ratio"), "collision_projectile": ("noun", "d1", "d2", "v1", "ratio", "Ht"),
    "pendulum_collision": ("noun", "noun2", "m1", "m2", "d1", "d2", "v1", "ratio")}
TEXTS = {}
if os.path.exists(T43_JSON):
    _t43 = json.load(open(T43_JSON))
    ENVS["t43train"] = _t43["envs"]
    BALLS["t43train"] = [tuple(b[:3]) + (tuple(b[3]),) for b in _t43["balls"]]
    TEXTS["t43train"] = _t43["texts"]


def text_fields(phen, v, tg):
    """named fields of a wording template (EXP-043); formatting identical to text_for()'s own."""
    d = lambda x: f"{x:.2f}"  # noqa: E731
    f = {"noun": v.get("noun"), "where": v.get("where"), "Where": cap(v.get("where", "")), "floor": v.get("floor")}
    if "d" in v:
        f["d"] = d(v["d"])
    if phen == "freefall":
        f.update(G=fmt3(tg["g_eff"]), h=f"{v['h']:.2f}")
    elif phen == "projectile":
        f.update(hr=fmt3(tg["peak_height_over_range"]), tf=fmt3(tg["flight_time_s"]))
    elif phen == "bounce":
        f.update(r=fmt3(tg["bounce_height_ratio"]), dt=fmt3(tg["rebound_interval_s"]), h0=f"{v['h0']:.2f}")
    elif phen == "pendulum":
        f.update(T=fmt3(tg["period_s"]), th=f"{v['th']:.0f}")
    else:
        f.update(ratio=fmt3(tg["struck_speed_ratio"]), v1=fmt3(tg["approach_speed_mps"]), d1=d(v["d1"]), d2=d(v["d2"]))
        if phen == "collision_projectile":
            f["Ht"] = f"{v['Ht']:.2f}"
        if phen == "pendulum_collision":
            f.update(m1=f"{v['m1']:.2f}", m2=f"{v['m2']:.2f}", noun2=v["noun2"])
    return f


def draw_radius(rng, ball, lo, hi, k=1.0):
    """radius uniform on [lo, hi] restricted so that the diameter (and k * diameter, for a second ball of the same
    material scaled by k) lies in the noun's plausible range; None if impossible (caller rejects and redraws)."""
    dmin, dmax = ball[3]
    a = max(lo, dmin / 2, dmin / 2 / k)
    b = min(hi, dmax / 2, dmax / 2 / k, hi / k)
    return None if a > b else float(rng.uniform(a, b))


def sig3(x):
    return float(f"{x:.3g}")


def fmt3(x):
    """3 significant figures, keeping trailing zeros (1.20 not 1.2)."""
    if x == 0:
        return "0"
    d = 3 - int(math.floor(math.log10(abs(x)))) - 1
    return f"{x:.{max(d, 0)}f}"


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=os.path.dirname(__file__),
                                       text=True).strip()
    except Exception:
        return "unknown"


def ball_obj(oid, r, dens, appearance, pos, vel=(0, 0, 0)):
    return {"id": oid, "shape": "sphere", "size": {"radius": round(r, 4)}, "mass": round(dens * 4 / 3 * math.pi * r ** 3, 5),
            "appearance": appearance, "static": False,
            "init": {"pos": [round(v, 5) for v in pos], "vel": [round(v, 5) for v in vel], "angvel": [0, 0, 0]}}


def base_scene(g, env, prompt):
    return {"spec_version": "0.1", "world": {"gravity": g, "ground": {"present": True, "material": env["ground"]},
                                            "environment": env["id"]},
            "objects": [], "contacts": [], "constraints": [], "camera": None, "prompt": prompt,
            "render": {"fps": FPS, "frames": FRAMES, "resolution": [WIDTH, HEIGHT]}}


def draw_key(rng, phen, domain, b=None):
    """key parameter uniform inside bin b (0-based); b defaults to a random bin of the domain."""
    lo, hi = KEY_RANGE[phen]
    if b is None:
        b = int(rng.choice(BINS[domain]))
    w = (hi - lo) / 6
    return b, lo + w * (b + rng.random())


def draw_g(rng, lo, hi, env):
    named = [g for g in PLANETS if lo <= g <= hi and not (env["id"] == "planet" and g == 9.81)]
    if named and rng.random() < 0.5:
        return float(rng.choice(named))
    while True:
        g = round(float(rng.uniform(lo, hi)), 2)
        if not (env["id"] == "planet" and abs(g - 9.81) < 0.05):
            return g


def where_phrase(env, g, with_g=True):
    w = env["where"]
    if env["id"] == "planet":
        name = PLANETS.get(g)
        if name and name != "Earth":
            return w.format(planet=name), name
        w = w.format(planet="an alien planet")
        return (w + f" where gravity is {g:.2f} m/s²") if with_g else w, None
    name = PLANETS.get(g)
    if not with_g:
        return w + (f" on {name}" if name and name != "Earth" else ""), name
    return w + (f" on {name}" if name else f" where gravity is {g:.2f} m/s²"), name


def cap(s):
    return s[0].upper() + s[1:]


# ----------------------------------------------------------------------------------------------------- generators
def gen_freefall(rng, domain, env, ball, kb):
    b, g = draw_key(rng, "freefall", domain, kb)
    if env["id"] == "planet" and abs(g - 9.81) < 0.05:
        return None
    lo, hi = KEY_RANGE["freefall"]
    w = (hi - lo) / 6
    for nm in PLANETS:                       # a named planet inside the drawn bin is used with prob 0.3
        if lo + w * b <= nm < lo + w * (b + 1) and rng.random() < 0.3 and not (env["id"] == "planet" and nm == 9.81):
            g = nm
    g = round(g, 2)
    r = draw_radius(rng, ball, 0.05, 0.25)
    if r is None:
        return None
    tf = rng.uniform(1.0, 2.0)
    h = round(0.5 * g * tf ** 2, 2)
    noun, app, dens = ball[:3]
    where, _ = where_phrase(env, g, with_g=False)
    prompt = f"A {app} is released and falls straight down in {env['prompt']}, landing on the floor. Static camera, side view, realistic, natural lighting."
    s = base_scene(g, env, prompt)
    s["objects"].append(ball_obj("ball1", r, dens, app, (0, 0, r + h)))
    s["contacts"].append({"pair": ["ball1", "ground"], "restitution": 0.5, "friction": 0.5, "rolling_friction": 0.001})
    params = {"g": g, "radius": round(r, 4), "drop_height": h, "t_fall_nominal": round(tf, 3)}
    frame_pts = [(0, 0, 0), (0, 0, r + h + r), (-r, 0, 0), (r, 0, 0)]
    return b, params, s, frame_pts, {"noun": noun, "where": where, "h": h, "d": 2 * r}


def gen_projectile(rng, domain, env, ball, kb):
    for _ in range(200):
        b, th = draw_key(rng, "projectile", domain, kb)
        g = draw_g(rng, 1.6, 9.81, env)
        T = rng.uniform(1.2, 3.0)
        v = g * T / (2 * math.sin(math.radians(th)))
        R = v * v * math.sin(2 * math.radians(th)) / g
        if R <= 12.0:
            break
    else:
        return None
    r = draw_radius(rng, ball, 0.05, 0.25)
    if r is None:
        return None
    noun, app, dens = ball[:3]
    vx, vz = v * math.cos(math.radians(th)), v * math.sin(math.radians(th))
    where, _ = where_phrase(env, g)
    prompt = f"A {app} is thrown and flies in a high arc across {env['prompt']}, then lands in a patch of sand without bouncing. Static camera, side view, realistic."
    s = base_scene(g, env, prompt)
    s["objects"].append(ball_obj("ball1", r, dens, app, (0, 0, r), (vx, 0, vz)))
    s["contacts"].append({"pair": ["ball1", "ground"], "restitution": 0.0, "friction": 0.9, "rolling_friction": 0.3})
    H = v * v * math.sin(math.radians(th)) ** 2 / (2 * g)
    params = {"theta_deg": round(th, 3), "g": g, "speed": round(v, 4), "radius": round(r, 4), "flight_time_nominal": round(T, 3)}
    frame_pts = [(-r, 0, 0), (R + r, 0, 0), (R / 2, 0, H + 2 * r)]
    return b, params, s, frame_pts, {"noun": noun, "where": where, "d": 2 * r}


def gen_bounce(rng, domain, env, ball, kb):
    for _ in range(200):
        b, e = draw_key(rng, "bounce", domain, kb)
        g = draw_g(rng, 3.7, 9.81, env)
        h0 = rng.uniform(2.0, 4.0)
        v0 = math.sqrt(2 * g * h0)
        t_apex2 = math.sqrt(2 * h0 / g) + 2 * e * v0 / g + e * e * v0 / g
        if t_apex2 < 4.5 and e ** 4 * h0 >= 0.25:
            break
    else:
        return None
    h0 = round(h0, 2)
    r = draw_radius(rng, ball, 0.05, 0.25)
    if r is None:
        return None
    noun, app, dens = ball[:3]
    where, _ = where_phrase(env, g)
    prompt = f"A {app} is dropped and bounces several times on the floor in {env['prompt']}, each bounce lower than the last. Static camera, side view, realistic."
    s = base_scene(g, env, prompt)
    s["objects"].append(ball_obj("ball1", r, dens, app, (0, 0, r + h0)))
    s["contacts"].append({"pair": ["ball1", "ground"], "restitution": round(e, 4), "friction": 0.5, "rolling_friction": 0.001})
    params = {"e": round(e, 4), "g": g, "drop_height": h0, "radius": round(r, 4)}
    frame_pts = [(-r, 0, 0), (r, 0, 0), (0, 0, h0 + 2 * r)]
    return b, params, s, frame_pts, {"noun": noun, "where": where, "floor": env["floor"], "h0": h0, "d": 2 * r}


def gen_pendulum(rng, domain, env, ball, kb):
    for _ in range(200):
        b, L = draw_key(rng, "pendulum", domain, kb)
        g = draw_g(rng, 1.6, 9.81, env)
        T = 2 * math.pi * math.sqrt(L / g)
        if 0.8 <= T <= 2.4:
            break
    else:
        return None
    th = rng.uniform(10.0, 25.0)
    rb = draw_radius(rng, ball, 0.04, min(0.25, L / 4))
    if rb is None:
        return None
    noun, app, dens = ball[:3]
    piv_z = L + rb + rng.uniform(0.3, 0.6)
    pos = (L * math.sin(math.radians(th)), 0, piv_z - L * math.cos(math.radians(th)))
    where, _ = where_phrase(env, g)
    prompt = f"A pendulum made of a {app} on a thin rigid metal rod swings back and forth beneath a fixed support bar in {env['prompt']}. Static camera, side view, realistic."
    s = base_scene(g, env, prompt)
    s["objects"].append(ball_obj("bob", rb, dens, app, pos))
    s["objects"].append({"id": "support", "shape": "box", "size": {"x": 0.6, "y": 0.08, "z": 0.05}, "mass": 0,
                         "appearance": "dark metal support bar", "static": True,
                         "init": {"pos": [0, 0, round(piv_z + 0.03, 4)], "vel": [0, 0, 0], "angvel": [0, 0, 0]}})
    s["constraints"].append({"type": "pendulum", "object": "bob", "pivot": [0, 0, round(piv_z, 5)]})
    params = {"length": round(L, 4), "g": g, "theta0_deg": round(th, 3), "bob_radius": round(rb, 4)}
    sx = L * math.sin(math.radians(th)) + rb
    frame_pts = [(-sx, 0, piv_z - L - rb), (sx, 0, piv_z - L - rb), (0, 0, piv_z + 0.08)]
    return b, params, s, frame_pts, {"noun": noun, "where": where, "th": th, "d": 2 * rb}


def gen_compound_pendulum(rng, domain, env, ball, kb):
    """EXP-026 (e), D-146 add. 9: P4 with a uniform rigid rod of mass mu x bob mass (mu log-uniform in [1, 8]) from the
    pivot to the bob centre; L (pivot -> bob centre) from P4's bins, g as P4, theta0 8-15 deg (fits.py's sine fit stays
    valid); kept when the small-angle compound period (bob inertia included) is in P4's range [0.8, 2.4] s. Masses are
    rounded to 3 significant figures in the scene itself, so the task text states the exact simulated values."""
    noun, app, dens = ball[:3]
    for _ in range(200):
        b, L = draw_key(rng, "pendulum", domain, kb)
        g = draw_g(rng, 1.6, 9.81, env)
        rb = draw_radius(rng, ball, 0.04, min(0.25, L / 4))
        if rb is None:
            continue
        rb = round(rb, 4)
        mu = math.exp(rng.uniform(math.log(1.0), math.log(8.0)))
        mb = sig3(dens * 4 / 3 * math.pi * rb ** 3)
        mr = sig3(mu * mb)
        M = mb + mr
        T = 2 * math.pi * math.sqrt((0.4 * mb * rb * rb + mb * L * L + mr * L * L / 3) / (g * (mb * L + mr * L / 2)))
        if 0.8 <= T <= 2.4:
            break
    else:
        return None
    th = rng.uniform(8.0, 15.0)
    piv_z = L + rb + rng.uniform(0.3, 0.6)
    pos = (L * math.sin(math.radians(th)), 0, piv_z - L * math.cos(math.radians(th)))
    where, _ = where_phrase(env, g)
    prompt = (f"A pendulum made of a {app} fixed to the end of a thick uniform steel rod swings back and forth beneath a "
              f"fixed support bar in {env['prompt']}. Static camera, side view, realistic.")
    s = base_scene(g, env, prompt)
    bob = ball_obj("bob", rb, dens, app, pos)
    bob["mass"] = mb
    s["objects"].append(bob)
    s["objects"].append({"id": "support", "shape": "box", "size": {"x": 0.6, "y": 0.08, "z": 0.05}, "mass": 0,
                         "appearance": "dark metal support bar", "static": True,
                         "init": {"pos": [0, 0, round(piv_z + 0.03, 4)], "vel": [0, 0, 0], "angvel": [0, 0, 0]}})
    s["constraints"].append({"type": "pendulum", "object": "bob", "pivot": [0, 0, round(piv_z, 5)], "rod_mass": mr})
    params = {"length": round(L, 4), "g": g, "theta0_deg": round(th, 3), "bob_radius": rb, "bob_mass": mb,
              "rod_mass": mr, "mass_ratio": round(mr / mb, 4), "period_small_angle_s": round(T, 5)}
    sx = L * math.sin(math.radians(th)) + rb
    frame_pts = [(-sx, 0, piv_z - L - rb), (sx, 0, piv_z - L - rb), (0, 0, piv_z + 0.08)]
    return b, params, s, frame_pts, {"noun": noun, "where": where, "th": th, "d": 2 * rb, "mb": mb, "mr": mr}


def gen_collision(rng, domain, env, ball, kb):
    b, lr = draw_key(rng, "collision", domain, kb)
    ratio = math.exp(lr)
    e = rng.uniform(0.5, 1.0)
    v1 = rng.uniform(0.8, 3.0)
    tc = rng.uniform(1.2, 2.5)
    g = 9.81 if env["id"] != "planet" else float(rng.choice([3.71, 1.62]))
    r1 = draw_radius(rng, ball, 0.04, 0.25, k=ratio ** (1 / 3))
    if r1 is None:
        return None
    r2 = r1 * ratio ** (1 / 3)
    noun, app, dens = ball[:3]
    dx = math.sqrt((r1 + r2) ** 2 - (r2 - r1) ** 2)
    x2 = v1 * tc + dx
    where, _ = where_phrase(env, g, with_g=False)
    prompt = f"A {app} slides across a smooth polished floor in {env['prompt']} and knocks into a second, resting {app} of a different size, which moves away. Static camera, side view, realistic."
    s = base_scene(g, env, prompt)
    s["objects"].append(ball_obj("ball1", r1, dens, app, (0, 0, r1), (v1, 0, 0)))
    s["objects"].append(ball_obj("ball2", r2, dens, app, (x2, 0, r2)))
    s["contacts"] += [{"pair": ["ball1", "ball2"], "restitution": round(e, 4), "friction": 0.0, "rolling_friction": 0.0},
                      {"pair": ["ball1", "ground"], "restitution": 0.0, "friction": 0.0, "rolling_friction": 0.0},
                      {"pair": ["ball2", "ground"], "restitution": 0.0, "friction": 0.0, "rolling_friction": 0.0}]
    params = {"mass_ratio": round(ratio, 4), "e": round(e, 4), "v1": round(v1, 4), "t_collision_nominal": round(tc, 3),
              "r1": round(r1, 4), "r2": round(r2, 4), "g": g}
    v2 = (1 + e) / (1 + ratio) * v1
    t_end = tc + 1.0
    frame_pts = [(-r1, 0, 0), (x2 + r2 + v2 * (t_end - tc), 0, 0), (0, 0, 2 * max(r1, r2) + 0.1)]
    return b, params, s, frame_pts, {"noun": noun, "where": where, "d1": 2 * r1, "d2": 2 * r2}


def gen_projectile_bounce(rng, domain, env, ball, kb):
    """C1: a ball thrown from the ground lands and keeps bouncing (primary: r, dt1)."""
    for _ in range(300):
        b, e = draw_key(rng, "projectile_bounce", domain, kb)
        g = draw_g(rng, 3.7, 9.81, env)
        th = rng.uniform(45.0, 75.0)
        H = rng.uniform(1.0, 3.0)
        vz = math.sqrt(2 * g * H)
        vx = vz / math.tan(math.radians(th))
        Tf = 2 * vz / g
        t_apex2 = Tf + 2 * e * vz / g + e * e * vz / g
        x_end = vx * t_apex2
        if t_apex2 < 4.5 and e ** 4 * H >= 0.25 and x_end <= 8.0 and Tf >= 0.8:
            break
    else:
        return None
    r = draw_radius(rng, ball, 0.05, 0.25)
    if r is None:
        return None
    noun, app, dens = ball[:3]
    where, _ = where_phrase(env, g)
    prompt = (f"A {app} is tossed in an arc in {env['prompt']}, lands on the floor and keeps bouncing forward, "
              f"each bounce lower than the last. Static camera, side view, realistic.")
    s = base_scene(g, env, prompt)
    s["objects"].append(ball_obj("ball1", r, dens, app, (0, 0, r), (vx, 0, vz)))
    s["contacts"].append({"pair": ["ball1", "ground"], "restitution": round(e, 4), "friction": 0.3, "rolling_friction": 0.001})
    params = {"e": round(e, 4), "g": g, "theta_deg": round(th, 3), "peak_height": round(H, 3), "radius": round(r, 4)}
    frame_pts = [(-r, 0, 0), (x_end + r, 0, 0), (x_end / 2, 0, H + 2 * r)]
    return b, params, s, frame_pts, {"noun": noun, "where": where, "floor": env["floor"], "H": H, "d": 2 * r}


def gen_pendulum_collision(rng, domain, env, ball, kb):
    """C2: a pendulum bob swings down and strikes a resting ball at its lowest point (primary: v2'/v1, v1)."""
    others = [x for x in BALLS[domain] if x[0] != ball[0]]
    ball2 = others[int(rng.integers(len(others)))]
    for _ in range(300):
        b, lr = draw_key(rng, "pendulum_collision", domain, kb)
        g = draw_g(rng, 1.6, 9.81, env)
        T = rng.uniform(2.3, 3.2)
        L = g * T * T / (4 * math.pi ** 2)
        if 0.4 <= L <= 2.0:
            break
    else:
        return None
    ratio = math.exp(lr)
    th = rng.uniform(20.0, 40.0)
    e = rng.uniform(0.5, 1.0)
    r2 = draw_radius(rng, ball2, 0.05, 0.25)
    rb = None if r2 is None else draw_radius(rng, ball, 0.04, r2 * 0.95)
    if rb is None:
        return None
    m1 = ball[2] * 4 / 3 * math.pi * rb ** 3
    m2 = ratio * m1
    piv_z = L + r2
    pos1 = (-L * math.sin(math.radians(th)), 0, piv_z - L * math.cos(math.radians(th)))
    where, _ = where_phrase(env, g)
    prompt = (f"A pendulum made of a {ball[1]} on a thin rigid metal rod swings down beneath a support bar in {env['prompt']} "
              f"and strikes a {ball2[1]} resting on the smooth floor, knocking it away. Static camera, side view, realistic.")
    s = base_scene(g, env, prompt)
    o1 = ball_obj("ball1", rb, ball[2], ball[1], pos1)
    o2 = ball_obj("ball2", r2, 1.0, ball2[1], (rb + r2, 0, r2))
    o2["mass"] = round(m2, 5)
    s["objects"] += [o1, o2, {"id": "support", "shape": "box", "size": {"x": 0.6, "y": 0.08, "z": 0.05}, "mass": 0,
                              "appearance": "dark metal support bar", "static": True,
                              "init": {"pos": [0, 0, round(piv_z + 0.03, 4)], "vel": [0, 0, 0], "angvel": [0, 0, 0]}}]
    s["constraints"].append({"type": "pendulum", "object": "ball1", "pivot": [0, 0, round(piv_z, 5)]})
    s["contacts"] += [{"pair": ["ball1", "ball2"], "restitution": round(e, 4), "friction": 0.0, "rolling_friction": 0.0},
                      {"pair": ["ball2", "ground"], "restitution": 0.0, "friction": 0.0, "rolling_friction": 0.0}]
    v1 = math.sqrt(2 * g * L * (1 - math.cos(math.radians(th))))
    v2 = (1 + e) / (1 + ratio) * v1
    params = {"mass_ratio": round(ratio, 4), "e": round(e, 4), "g": g, "length": round(L, 4), "theta0_deg": round(th, 3),
              "rb": round(rb, 4), "r2": round(r2, 4), "m1": round(m1, 4), "m2": round(m2, 4)}
    frame_pts = [(pos1[0] - rb, 0, 0), (rb + r2 + v2 * 1.1 + r2, 0, 0), (0, 0, piv_z + 0.08)]
    return b, params, s, frame_pts, {"noun": ball[0], "noun2": ball2[0], "where": where, "d1": 2 * rb, "d2": 2 * r2,
                                     "m1": m1, "m2": m2}


C3_TC = (1.0, 1.5)   # nominal collision time range of C3 (s); EXP-047 tools/exp047/gen47.py sets (1.5, 2.0) in its own process only


def gen_collision_projectile(rng, domain, env, ball, kb):
    """C3: a ball slides along a long table, hits a resting ball that slides off the edge and falls (primary: v2'/v1, v1)."""
    b, lr = draw_key(rng, "collision_projectile", domain, kb)
    ratio = math.exp(lr)
    e = rng.uniform(0.5, 1.0)
    v1 = rng.uniform(0.8, 2.0)
    tc = rng.uniform(*C3_TC)
    g = 9.81 if env["id"] != "planet" else float(rng.choice([3.71, 1.62]))
    Ht = rng.uniform(0.8, 1.2)
    r1 = draw_radius(rng, ball, 0.04, 0.25, k=ratio ** (1 / 3))
    if r1 is None:
        return None
    r2 = r1 * ratio ** (1 / 3)
    noun, app, dens = ball[:3]
    dx = math.sqrt((r1 + r2) ** 2 - (r2 - r1) ** 2)
    x2 = v1 * tc + dx
    v2 = (1 + e) / (1 + ratio) * v1
    edge = x2 + v2 * rng.uniform(1.0, 1.3)
    where, _ = where_phrase(env, g, with_g=False)
    prompt = (f"A {app} slides along a long smooth table in {env['prompt']}, knocks a second {app} of a different size, "
              f"which slides off the end of the table and falls to the floor. Static camera, side view, realistic.")
    s = base_scene(g, env, prompt)
    z1, z2 = Ht + r1, Ht + r2
    s["objects"] += [ball_obj("ball1", r1, dens, app, (0, 0, z1), (v1, 0, 0)), ball_obj("ball2", r2, dens, app, (x2, 0, z2)),
                     {"id": "table", "shape": "box", "size": {"x": round(edge + 0.5, 4), "y": 0.8, "z": round(Ht, 4)},
                      "mass": 0, "appearance": "long smooth wooden table", "static": True,
                      "init": {"pos": [round((edge - 0.5) / 2, 4), 0, round(Ht / 2, 4)], "vel": [0, 0, 0], "angvel": [0, 0, 0]}}]
    s["contacts"] += [{"pair": ["ball1", "ball2"], "restitution": round(e, 4), "friction": 0.0, "rolling_friction": 0.0}] + \
        [{"pair": [x, y], "restitution": 0.0, "friction": 0.0, "rolling_friction": 0.0}
         for x in ("ball1", "ball2") for y in ("table", "ground")]
    params = {"mass_ratio": round(ratio, 4), "e": round(e, 4), "v1": round(v1, 4), "t_collision_nominal": round(tc, 3),
              "r1": round(r1, 4), "r2": round(r2, 4), "table_height": round(Ht, 3), "edge_x": round(edge, 3), "g": g}
    fall = v2 * math.sqrt(2 * Ht / g)
    frame_pts = [(-r1 - 0.3, 0, 0), (edge + fall + 2 * r2, 0, 0), (0, 0, Ht + 2 * r2 + 0.2)]
    return b, params, s, frame_pts, {"noun": noun, "where": where, "d1": 2 * r1, "d2": 2 * r2, "Ht": Ht}


GEN = {"freefall": gen_freefall, "projectile": gen_projectile, "bounce": gen_bounce, "pendulum": gen_pendulum,
       "collision": gen_collision, "projectile_bounce": gen_projectile_bounce,
       "pendulum_collision": gen_pendulum_collision, "collision_projectile": gen_collision_projectile}


# ----------------------------------------------------------------------------------------------------- text
# EXP-026 (e): split-specific generators (absent = GEN)
GEN_SPLIT = {"t26e": {"pendulum": gen_compound_pendulum}, "t26e2": {"pendulum": gen_compound_pendulum}}
OWN_SIM_SPLITS = {"t26e2"}   # EXP-026e2: text states L (pivot -> bob centre), no period; targets [], target_source own_sim


def text_for(phen, tpl, v, tg, texts=None):
    if texts is not None:     # EXP-043 training domain: GPT-6.1 wordings with named fields
        return texts[phen][tpl].format(**text_fields(phen, v, tg))
    d = lambda x: f"{x:.2f}"  # noqa: E731
    if phen == "freefall":
        G = fmt3(tg["g_eff"])
        return [f"A {v['noun']} is released from rest {v['h']:.2f} m above the floor {v['where']}. It should fall with a constant acceleration of {G} m/s². The ball is {d(v['d'])} m across.",
                f"{cap(v['where'])}, a {v['noun']} hangs motionless {v['h']:.2f} m above the ground and is let go. Make its downward acceleration {G} m/s². The ball measures {d(v['d'])} m in diameter.",
                f"Drop a {v['noun']} ({d(v['d'])} m in diameter) from a height of {v['h']:.2f} m {v['where']}; while falling it should accelerate at {G} m/s².",
                f"Show a {v['noun']} with a diameter of {d(v['d'])} m falling from rest from {v['h']:.2f} m up {v['where']}. Its acceleration during the fall should be {G} m/s²."][tpl]
    if phen == "projectile":
        hr, tf = fmt3(tg["peak_height_over_range"]), fmt3(tg["flight_time_s"])
        return [f"A {v['noun']} ({d(v['d'])} m across) is launched from the ground {v['where']}. The highest point of its flight should be {hr} times its horizontal range, and it should be in the air for {tf} s before landing in sand.",
                f"{cap(v['where'])}, someone tosses a {v['noun']} from ground level so that it lands in a sand pit {tf} s later. Its peak height should equal {hr} of the horizontal distance it travels. The ball is {d(v['d'])} m across.",
                f"Throw a {v['noun']} with a diameter of {d(v['d'])} m from the ground {v['where']}: flight time {tf} s, and peak height divided by range = {hr}. It lands in sand and does not bounce.",
                f"Show a {v['noun']} ({d(v['d'])} m in diameter) flying in an arc {v['where']}. It leaves the ground and comes down in sand after {tf} s; the ratio of its maximum height to its range should be {hr}."][tpl]
    if phen == "bounce":
        r, dt = fmt3(tg["bounce_height_ratio"]), fmt3(tg["rebound_interval_s"])
        return [f"A {v['noun']} is dropped from {v['h0']:.2f} m onto {v['floor']} {v['where']}. Each rebound should reach about {r} of the previous height, and the ball should take about {dt} s between its first and second bounce. Show at least two rebounds. The ball is {d(v['d'])} m across.",
                f"{cap(v['where'])}, release a {v['noun']} ({d(v['d'])} m across) from rest {v['h0']:.2f} m above {v['floor']}. The time from the first to the second impact should be {dt} s, and every bounce should rise to {r} of the height of the one before. Show at least two rebounds.",
                f"Drop a {v['noun']} with a diameter of {d(v['d'])} m from a height of {v['h0']:.2f} m {v['where']}. Rebound height ratio: {r}. Interval between the first and second bounce: {dt} s. At least two rebounds must be visible.",
                f"Show a {v['noun']} ({d(v['d'])} m in diameter) bouncing on {v['floor']} {v['where']} after being dropped from {v['h0']:.2f} m. Each bounce peaks at {r} of the previous peak, and the first two impacts are {dt} s apart."][tpl]
    if phen == "pendulum" and v.get("own_sim"):     # EXP-026e2 (t26e2): L and both masses given, the period is hidden
        th, mb, mr, L = f"{v['th']:.0f}", fmt3(v["mb"]), fmt3(v["mr"]), fmt3(v["L"])
        bob = v["noun"]
        return [f"A pendulum hangs from a fixed support {v['where']}: a {bob} bob ({d(v['d'])} m across, {mb} kg) is fixed to the end of a uniform rigid rod of mass {mr} kg, and the pivot is {L} m from the centre of the bob. It is released from rest at {th}° from vertical.",
                f"{cap(v['where'])}, a {bob} ({mb} kg, {d(v['d'])} m in diameter) sits at the end of a uniform {mr} kg rod pivoted at its top end, {L} m above the centre of the ball. It is pulled {th}° to the side and let go.",
                f"Make a pendulum {v['where']}: a uniform rigid rod of mass {mr} kg, {L} m from the pivot to the centre of the ball, with a {bob} of mass {mb} kg and diameter {d(v['d'])} m at its lower end, released at {th}° from vertical.",
                f"Show a {bob} ({d(v['d'])} m in diameter, {mb} kg) on the end of a heavy uniform rod ({mr} kg, {L} m from the pivot to the centre of the ball) swinging beneath a support {v['where']}. It starts at rest {th}° from vertical."][tpl]
    if phen == "pendulum" and "mr" in v:      # EXP-026 (e) compound pendulum (t26e)
        T, th, mb, mr = fmt3(tg["period_s"]), f"{v['th']:.0f}", fmt3(v["mb"]), fmt3(v["mr"])
        bob = v["noun"]
        return [f"A pendulum hangs from a fixed support {v['where']}: a {bob} bob ({d(v['d'])} m across, {mb} kg) is fixed to the end of a uniform rigid rod of mass {mr} kg. It is released from rest at {th}° from vertical and should swing with a period of {T} s.",
                f"{cap(v['where'])}, a {bob} ({mb} kg, {d(v['d'])} m in diameter) sits at the end of a uniform {mr} kg rod pivoted at its top end. It is pulled {th}° to the side and let go. Each full swing should take {T} s.",
                f"Make a pendulum {v['where']}: a uniform rigid rod of mass {mr} kg with a {bob} of mass {mb} kg and diameter {d(v['d'])} m at its lower end, released at {th}° from vertical, period {T} s.",
                f"Show a {bob} ({d(v['d'])} m in diameter, {mb} kg) on the end of a heavy uniform rod ({mr} kg) swinging beneath a support {v['where']}. It starts at rest {th}° from vertical; one complete back-and-forth swing should last {T} s."][tpl]
    if phen == "pendulum":
        T, th = fmt3(tg["period_s"]), f"{v['th']:.0f}"
        bob = v["noun"]
        return [f"A pendulum with a {bob} bob ({d(v['d'])} m across) on a thin rigid rod hangs from a fixed support {v['where']}. It is released from rest at {th}° from vertical and should swing with a period of {T} s.",
                f"{cap(v['where'])}, a {bob} on a light rigid rod (bob diameter {d(v['d'])} m) is pulled {th}° to the side and let go. Each full swing should take {T} s.",
                f"Make a pendulum {v['where']}: a {bob} with a diameter of {d(v['d'])} m on a rigid rod, released at {th}° from vertical, period {T} s.",
                f"Show a {bob} ({d(v['d'])} m in diameter) swinging on a rigid rod beneath a support {v['where']}. It starts at rest {th}° from vertical; one complete back-and-forth swing should last {T} s."][tpl]
    if phen == "projectile_bounce":
        r, dt = fmt3(tg["bounce_height_ratio"]), fmt3(tg["rebound_interval_s"])
        H = f"{v['H']:.2f}"
        return [f"A {v['noun']} ({d(v['d'])} m across) is tossed from the ground {v['where']} so that it rises {H} m, then lands on {v['floor']} and keeps bouncing forward. Each rebound should reach {r} of the previous height, and the first two impacts should be {dt} s apart.",
                f"{cap(v['where'])}, throw a {v['noun']} with a diameter of {d(v['d'])} m in an arc that peaks {H} m above the ground. After it lands it bounces along {v['floor']}: every bounce rises to {r} of the one before, and the time between its first and second impact is {dt} s.",
                f"Toss a {v['noun']} ({d(v['d'])} m in diameter) {v['where']}: peak height of the throw {H} m; after landing, rebound height ratio {r}; interval between the first and second impact {dt} s. Show at least two rebounds.",
                f"Show a {v['noun']} ({d(v['d'])} m across) flying in an arc {v['where']}, reaching {H} m, then bouncing forward on {v['floor']}. Each bounce peaks at {r} of the previous peak, and the first two impacts are {dt} s apart."][tpl]
    if phen == "pendulum_collision":
        ratio, v1 = fmt3(tg["struck_speed_ratio"]), fmt3(tg["approach_speed_mps"])
        m1, m2 = f"{v['m1']:.2f}", f"{v['m2']:.2f}"
        return [f"A pendulum with a {m1} kg {v['noun']} bob ({d(v['d1'])} m across) on a rigid rod is released from rest {v['where']}. At the bottom of its swing it moves at {v1} m/s and hits a {m2} kg {v['noun2']} ({d(v['d2'])} m across) resting on a smooth floor; the struck ball should leave at {ratio} times the bob's speed.",
                f"{cap(v['where'])}, a {v['noun']} bob ({m1} kg, {d(v['d1'])} m in diameter) on a rigid rod swings down and strikes a resting {v['noun2']} ({m2} kg, {d(v['d2'])} m in diameter) on a smooth floor. The bob should reach {v1} m/s at its lowest point, and right after impact the struck ball should move at {ratio} of that speed.",
                f"Pendulum collision {v['where']}: bob = {v['noun']}, {m1} kg, {d(v['d1'])} m across, speed at the lowest point {v1} m/s; target = {v['noun2']}, {m2} kg, {d(v['d2'])} m across, at rest on a smooth floor. Struck ball's speed after impact divided by the bob's speed = {ratio}.",
                f"Show a {m1} kg {v['noun']} on a rigid rod swinging down {v['where']} and knocking a {m2} kg {v['noun2']} ({d(v['d2'])} m across) off its resting spot on a smooth floor. The bob ({d(v['d1'])} m across) hits at {v1} m/s, and the struck ball leaves at {ratio} times that speed."][tpl]
    ratio, v1 = fmt3(tg["struck_speed_ratio"]), fmt3(tg["approach_speed_mps"])
    n = v["noun"]
    if phen == "collision_projectile":
        Ht = f"{v['Ht']:.2f}"
        return [f"On a long smooth table {Ht} m high {v['where']}, a {n} {d(v['d1'])} m across slides at {v1} m/s into a resting {n} {d(v['d2'])} m across. The struck ball should move off at {ratio} times the incoming speed, slide off the end of the table and fall to the floor.",
                f"{cap(v['where'])}, a {n} ({d(v['d1'])} m in diameter) glides along a smooth table ({Ht} m tall) at {v1} m/s and hits another {n} ({d(v['d2'])} m in diameter) at rest. Right after the impact the struck ball should travel at {ratio} of the incoming speed until it drops off the table's end.",
                f"Table collision {v['where']}: table height {Ht} m, incoming {n} ({d(v['d1'])} m across) at {v1} m/s, struck {n} ({d(v['d2'])} m across) at rest; struck ball's speed divided by the incoming speed = {ratio}; the struck ball then slides off the edge and falls.",
                f"Show a {n} ({d(v['d1'])} m across) sliding at {v1} m/s along a smooth {Ht} m tall table {v['where']} until it knocks a stationary {n} ({d(v['d2'])} m across), which leaves at {ratio} times the incoming speed, slides off the end and falls to the floor."][tpl]
    return [f"A {n} {d(v['d1'])} m across glides across a smooth, level floor {v['where']} at {v1} m/s and hits a resting {n} {d(v['d2'])} m across head-on. After the collision the struck ball should move at {ratio} times the incoming ball's speed.",
            f"{cap(v['where'])}, a {n} with a diameter of {d(v['d1'])} m slides toward another {n}, {d(v['d2'])} m across, that sits still on a smooth floor. The incoming ball moves at {v1} m/s; right after impact the struck ball should travel at {ratio} of that speed.",
            f"Collision on a smooth floor {v['where']}: incoming {n} ({d(v['d1'])} m across) at {v1} m/s, struck {n} ({d(v['d2'])} m across) at rest. Struck ball's speed after impact divided by the incoming speed = {ratio}.",
            f"Show a {n} ({d(v['d1'])} m in diameter) sliding at {v1} m/s across a polished floor {v['where']} until it knocks a stationary {n} ({d(v['d2'])} m in diameter) straight ahead. The struck ball should leave at {ratio} times the incoming speed."][tpl]


def visible_objects(phen, s, v):
    objs = [o for o in s["objects"] if not o.get("static")]
    if phen == "pendulum_collision":
        return [{"id": "ball1", "query": f"{v['noun']} (pendulum bob)", "diameter_m": round(v["d1"], 3)},
                {"id": "ball2", "query": f"{v['noun2']} (struck)", "diameter_m": round(v["d2"], 3)}]
    if phen in ("collision", "collision_projectile"):
        return [{"id": "ball1", "query": f"{v['noun']} (incoming, {v['d1']:.2f} m)", "diameter_m": round(v["d1"], 3)},
                {"id": "ball2", "query": f"{v['noun']} (struck, {v['d2']:.2f} m)", "diameter_m": round(v["d2"], 3)}]
    o = objs[0]
    return [{"id": o["id"], "query": v["noun"], "diameter_m": round(2 * o["size"]["radius"], 3)}]


# ----------------------------------------------------------------------------------------------------- one task
# EXP-035b (D-177 add. 21, 10-19; add. 34, 10-19): generation constraints for these splits only (every other split is
# generated exactly as before). Checked here on the simulation: (1) every m-alt segment of every measured role meets the camera ray
# at >= geom35.MIN_RAY_PLANE_DEG; (2a) frame 0 fully inside the image; (2b) every frame 0..END inside, END = the last frame the
# union of the three rulers' fit segments uses (geom35.measured_end; nothing is required after END); (4) every contact event with
# frame > 0 has >= GEOM35_EVENT_MARGIN frames before it and after it. (2c) truth-render occlusion <= 20 % of 0..END and (1') the
# first-frame m-alt detector run on a GPU node (tools/exp035b): a candidate whose sim_id failed there is passed in `reject` (5th
# args item) and redrawn here, so the same reject set always gives the same tasks. Per-constraint redraw counts -> hidden["geom35"].
GEOM35_SPLITS = {"t35b"}
GEOM35_EVENT_MARGIN = 16
GEOM35_MAX_ATTEMPTS = 2000


def geom35_reason(s, sim, phen, roles):
    """None when the candidate meets constraints (1), (2a), (4); else the first failing one's name (+ the min angle)."""
    from . import geom35
    if any(v < 1.0 for v in geom35.in_frame_full(s, sim["states"], roles, end=0).values()):
        return "in_frame_first", None, None
    end, ends = geom35.measured_end(s, sim, phen, roles)
    if any(v < 1.0 for v in geom35.in_frame_full(s, sim["states"], roles, end=end).values()):
        return "in_frame_measured", None, (end, ends)
    ang = geom35.min_angle(geom35.ray_plane_segments(s, sim["states"], roles))
    if ang is None or ang < geom35.MIN_RAY_PLANE_DEG:
        return "ray_plane_angle", ang, (end, ends)
    for e in sim.get("events", []):
        if e.get("type") == "contact" and e["frame"] > 0 and not (
                GEOM35_EVENT_MARGIN <= e["frame"] <= FRAMES - 1 - GEOM35_EVENT_MARGIN):
            return "event_margin", ang, (end, ends)
    return None, ang, (end, ends)


def make_task(args):
    split, phen, idx, seed = args[:4]
    reject = set(args[4]) if len(args) > 4 else set()
    g35 = split in GEOM35_SPLITS
    redraw = {"ray_plane_angle": 0, "in_frame_first": 0, "in_frame_measured": 0, "event_margin": 0, "node_check": 0}
    domain = SPLITS[split]
    rng = np.random.default_rng(seed)
    kb = BINS[domain][idx % 2]          # bins alternate per task: each split covers both of its bins equally
    for attempt in range(GEOM35_MAX_ATTEMPTS if (g35 or split in ("t43tr", "t46c3")) else 300):   # t43tr (EXP-043): high drop bins with 0.10-0.22 m balls accept ~1 % of draws; only more attempts, same stream, outputs of tasks that passed within 300 are unchanged
        env = ENVS[domain][int(rng.integers(len(ENVS[domain])))]
        ball = BALLS[domain][int(rng.integers(len(BALLS[domain])))]
        out = GEN_SPLIT.get(split, {}).get(phen, GEN[phen])(rng, domain, env, ball, kb)
        if out is None:
            continue
        b, params, s, frame_pts, v = out
        s["camera"] = frame_side_view(np.array(frame_pts), fov_deg=40.0, margin=0.12)
        sim = simulate(s, phen)
        if not sim["ok"] or sim["fit"]["status"] != "ok" or any(q not in sim["key_quantities"] for q in PRIMARY[phen]):
            continue
        if sim["fit"]["r2"] < 0.995:                       # simulated trajectories are noise-free: a poor fit = fit failure
            continue
        if phen in ("bounce", "projectile_bounce") and abs(sim["key_quantities"]["bounce_height_ratio"] - params["e"] ** 2) > 0.02:
            continue
        win = sim["fit"]["window"]
        pos = {oid: np.array(st["pos"])[win[0]:win[1] + 1] for oid, st in sim["states"].items()}
        vis = visibility(s, pos, s["camera"])
        roles = (["ball1", "ball2"] if phen in ("collision", "pendulum_collision", "collision_projectile")
                 else (["bob"] if phen == "pendulum" else ["ball1"]))
        if any(vis[r]["in_frame_ratio"] < 1.0 or vis[r]["min_px_diameter"] < MIN_PX for r in roles):
            continue
        if phen in ("bounce", "projectile_bounce"):
            ev = [e for e in sim["events"] if e["pair"] == ["ball1", "ground"]]
            if len(ev) < 2:
                continue
        if g35:
            why, ang, endinfo = geom35_reason(s, sim, phen, roles)
            if why is None and sim["sim_id"] in reject:
                why = "node_check"
            if why is not None:
                redraw[why] += 1
                continue
        elif sim["sim_id"] in reject:      # t43h (D-185 add. 3): a dedup-rejected candidate is dropped, next draw of the same stream; empty reject = unchanged
            continue
        kq = sim["key_quantities"]
        targets = [{"name": q, "value": sig3(kq[q])} for q in PRIMARY[phen]]
        tg = {t["name"]: t["value"] for t in targets}
        tpl = int(rng.integers(4))
        tid = f"{CODE[phen]}-{split}-{idx:04d}"
        own = split in OWN_SIM_SPLITS
        tv = {**v, "L": params["length"], "own_sim": True} if own else v
        visible = {"task_id": tid, "phenomenon": phen, "text": text_for(phen, tpl, tv, tg, TEXTS.get(domain)),
                   "objects": visible_objects(phen, s, v), "targets": [] if own else targets,
                   "render": {"fps": FPS, "frames": FRAMES, "resolution": [WIDTH, HEIGHT]}}
        if own:
            visible["target_source"] = "own_sim"         # EXP-026e2: reconcile against the program's own simulation
        if any("rod_mass" in k for k in s.get("constraints", [])):
            visible["spec_ext"] = ["rod_mass"]          # EXP-026 (e): the harness adds the rod_mass note
        hidden = {"task_id": tid, "split": split, "domain": domain, "phenomenon": phen, "template_id": env["id"],
                  "text_template": tpl, "ball": ball[0], "param_bin": b + 1, "params": params, "scene": s,
                  "key_quantities": kq, "key_quantities_secondary": sim["key_quantities_secondary"],
                  "tolerance": {q: list(TOLERANCE[q]) for q in PRIMARY[phen]}, "sim_fit": sim["fit"],
                  "sim_id": sim["sim_id"], "visibility_window": vis, "seed": seed, "attempts": attempt + 1,
                  "generator": VERSION}
        if g35:
            hidden["geom35"] = {"redraws": redraw, "min_ray_plane_deg": ang, "event_margin": GEOM35_EVENT_MARGIN,
                                "n_reject_in": len(reject), "measured_end": endinfo[0], "ruler_ends": endinfo[1]}
        return visible, hidden
    raise RuntimeError(f"could not generate {split} {phen} {idx}")


# extra composite pools added after v1 was frozen (written alone, merged into MANIFEST; existing files untouched).
# selpool-C2 (registered 10-10, D-021): 40 pendulum_collision tasks in the select domain (sel's templates, nouns and
# parameter bins) for measurer validation only; seeds SEED["selpool"]*100000 + 9*10000 + i (disjoint from sel's 3003...).
# selpool-C3 (D-032): 40 collision_projectile tasks, same split / rule, --extra_phen collision_projectile --extra_start 120
# (indices 120..159: seeds disjoint from selpool-C2's 0..119 and from test's 4004...); C3 measurer validation only.
EXTRA_COMPOSITE = {"selpool": ("pendulum_collision", 40)}


def extra_composite(out, split, workers, start=0, phen=None, use="measurer validation only (D-021)", n_override=None):
    """batch = indices start..start+n-1 (batch 2 of selpool-C2: start=40, D-021 re-validation after m0.1.2)."""
    phen0, n = EXTRA_COMPOSITE[split]
    n = n_override or n
    phen = phen or phen0
    commit = git_commit()
    jobs = [(split, phen, i, SEED[split] * 100000 + 9 * 10000 + i) for i in range(start, start + n)]
    with Pool(workers) as pool:
        res = pool.map(make_task, jobs, chunksize=2)
    mp = os.path.join(out, "MANIFEST.json")
    man = json.load(open(mp))
    for (_, _, i, seed), (vis, hid) in zip(jobs, res):
        assert vis["task_id"] not in man["hidden_sha256"], vis["task_id"]
        for kind, obj in (("visible", vis), ("hidden", hid)):
            p = os.path.join(out, kind, split, vis["task_id"] + ".json")
            txt = json.dumps(obj, indent=1)
            with open(p + ".tmp", "w") as f:
                f.write(txt)
            os.replace(p + ".tmp", p)
            if kind == "hidden":
                man["hidden_sha256"][vis["task_id"]] = hashlib.sha256(txt.encode()).hexdigest()
        man["splits"][split].append(vis["task_id"])
    man["counts"] = {s: len(v) for s, v in man["splits"].items()}
    man.setdefault("extras", []).append({"split": split, "phenomenon": phen, "n": n, "start": start, "generator_commit": commit,
                                         "seed_rule": f"SEED['{split}']*100000 + 9*10000 + i",
                                         "use": use})
    with open(mp + ".tmp", "w") as f:
        json.dump(man, f, indent=1)
    os.replace(mp + ".tmp", mp)
    print("PHYSSPEC_EXTRA_DONE", split, phen, n, man["counts"])


def new_split(out, split, seed, counts, workers, use, reject=(), start=0):
    """a new split in an existing domain (EXP-019b, D-142: 150 collision_projectile + 50 collision, test domain, seed 4019),
    same generation rules (make_task) and the same seed layout as main(): seed*100000 + pi*10000 + i for the five single
    phenomena (pi = PHEN index), seed*100000 + 9*10000 + i for the composite. Writes visible/<split>, hidden/<split>,
    merges ids + hidden sha256 into MANIFEST (existing files untouched); refuses to overwrite an existing split."""
    assert split in SPLITS and split not in SEED, split
    man_p = os.path.join(out, "MANIFEST.json")
    man = json.load(open(man_p))
    assert split not in man["splits"], f"split {split} already in MANIFEST"
    jobs = []
    for phen, n in counts:
        pi = PHEN.index(phen) if phen in PHEN else 9
        jobs += [(split, phen, i, seed * 100000 + pi * 10000 + i) + ((tuple(sorted(reject)),) if reject else ()) for i in range(start, start + n)]
    commit = git_commit()
    with Pool(workers) as pool:
        res = pool.map(make_task, jobs, chunksize=2)
    for kind in ("visible", "hidden"):
        os.makedirs(os.path.join(out, kind, split), exist_ok=True)
    man["splits"][split] = []
    for (_, _, i, sd, *_), (vis, hid) in zip(jobs, res):
        assert vis["task_id"] not in man["hidden_sha256"], vis["task_id"]
        for kind, obj in (("visible", vis), ("hidden", hid)):
            p = os.path.join(out, kind, split, vis["task_id"] + ".json")
            txt = json.dumps(obj, indent=1)
            with open(p + ".tmp", "w") as f:
                f.write(txt)
            os.replace(p + ".tmp", p)
            if kind == "hidden":
                man["hidden_sha256"][vis["task_id"]] = hashlib.sha256(txt.encode()).hexdigest()
        man["splits"][split].append(vis["task_id"])
    man["counts"] = {s: len(v) for s, v in man["splits"].items()}
    man.setdefault("extras", []).append({"split": split, "domain": SPLITS[split], "counts": dict(counts), "seed": seed,
                                         "generator_commit": commit, "use": use,
                                         "seed_rule": f"{seed}*100000 + pi*10000 + i (pi = PHEN index, 9 = composite)"})
    with open(man_p + ".tmp", "w") as f:
        json.dump(man, f, indent=1)
    os.replace(man_p + ".tmp", man_p)
    print("PHYSSPEC_NEW_SPLIT_DONE", split, dict(counts), man["counts"][split])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--splits", default="train,cal,sel,test,selpool")
    ap.add_argument("--no_composite", action="store_true")
    ap.add_argument("--extra_composite", default=None, choices=sorted(EXTRA_COMPOSITE),
                    help="only generate this split's extra composite pool and merge it into MANIFEST")
    ap.add_argument("--extra_start", type=int, default=0, help="first task index of the extra batch")
    ap.add_argument("--extra_n", type=int, default=None, help="batch size (default: EXTRA_COMPOSITE[split]; D-058 uses 20)")
    ap.add_argument("--extra_phen", default=None, help="phenomenon of the extra batch (default: EXTRA_COMPOSITE[split])")
    ap.add_argument("--extra_use", default="measurer validation only (D-021)")
    ap.add_argument("--new_split", default=None, help="EXP-019b: generate a new split (SPLITS key), see new_split()")
    ap.add_argument("--new_seed", type=int, default=None)
    ap.add_argument("--new_counts", default=None, help="phen=n,phen=n (order kept)")
    ap.add_argument("--new_start", type=int, default=0, help="first task index i of each phenomenon (continue a seed stream: seed*100000 + pi*10000 + i)")
    ap.add_argument("--new_use", default="EXP-019b only (D-142); never used for tuning")
    ap.add_argument("--new_reject", default=None, help="EXP-035b: file of sim_ids (one per line) that failed the node checks")
    a = ap.parse_args()
    if a.new_split:
        cnt = [(x.split("=")[0], int(x.split("=")[1])) for x in a.new_counts.split(",")]
        rej = [l.strip() for l in open(a.new_reject) if l.strip()] if a.new_reject else ()
        return new_split(a.out, a.new_split, a.new_seed, cnt, a.workers, a.new_use, reject=rej, start=a.new_start)
    if a.extra_composite:
        return extra_composite(a.out, a.extra_composite, a.workers, a.extra_start, a.extra_phen, a.extra_use, a.extra_n)
    commit = git_commit()
    jobs = []
    for split in a.splits.split(","):
        for pi, phen in enumerate(PHEN):
            for i in range(COUNTS[split][pi]):
                jobs.append((split, phen, i, SEED[split] * 100000 + pi * 10000 + i))
        if split in COMPOSITE and not a.no_composite:
            for i in range(COMPOSITE_COUNTS[split]):
                jobs.append((split, COMPOSITE[split], i, SEED[split] * 100000 + 9 * 10000 + i))
    with Pool(a.workers) as pool:
        res = pool.map(make_task, jobs, chunksize=4)
    man = {"version": VERSION, "generator_commit": commit, "seeds": SEED, "counts": {}, "splits": {}, "hidden_sha256": {}}
    dist = {}
    for (split, phen, i, seed), (vis, hid) in zip(jobs, res):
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
        dd = dist.setdefault(split, {}).setdefault(phen, {"params": [], "key_quantities": [], "env": [], "bin": []})
        dd["params"].append(hid["params"])
        dd["key_quantities"].append(hid["key_quantities"])
        dd["env"].append(hid["template_id"])
        dd["bin"].append(hid["param_bin"])
    man["counts"] = {s: len(v) for s, v in man["splits"].items()}
    os.makedirs(os.path.join(a.out, "report"), exist_ok=True)
    with open(os.path.join(a.out, "report", "param_dist.json"), "w") as f:
        json.dump(dist, f)
    with open(os.path.join(a.out, "MANIFEST.json.tmp"), "w") as f:
        json.dump(man, f, indent=1)
    os.replace(os.path.join(a.out, "MANIFEST.json.tmp"), os.path.join(a.out, "MANIFEST.json"))
    print("PHYSSPEC_DONE", man["counts"])


if __name__ == "__main__":
    main()
