"""PLAN §1.2 step-0 unit checks: T-sim key quantities vs closed form, each within 1%.
run: python -m tests.test_sim_analytic  (cwd = package root)"""
import math
import sys

from srm.sim import simulate


def ball(oid, r, m, pos, vel=(0, 0, 0)):
    return {"id": oid, "shape": "sphere", "size": {"radius": r}, "mass": m, "appearance": "ball", "static": False,
            "init": {"pos": list(pos), "vel": list(vel), "angvel": [0, 0, 0]}}


def scene(g, objs, contacts=(), constraints=()):
    return {"spec_version": "0.1", "world": {"gravity": g, "ground": {"present": True}}, "objects": objs,
            "contacts": list(contacts), "constraints": list(constraints)}


def run(**kw):
    res = []
    for g in (9.81, 3.71, 1.62):
        s = scene(g, [ball("b", 0.12, 0.5, (0, 0, 0.12 + 0.5 * g * 1.6 ** 2))])
        o = simulate(s, "freefall", **kw)
        res.append(("freefall g=%.2f" % g, o["key_quantities"]["g_eff"], g))
    for L, g, th in ((1.0, 9.81, 2.0), (0.4, 3.71, 2.0), (0.25, 9.81, 2.0)):
        R = 0.05
        piv = (0, 0, 2.0)
        bob = ball("bob", R, 1.0, (L * math.sin(math.radians(th)), 0, 2.0 - L * math.cos(math.radians(th))))
        s = scene(g, [bob], constraints=[{"type": "pendulum", "object": "bob", "pivot": list(piv)}])
        T = 2 * math.pi * math.sqrt((L * L + 0.4 * R * R) / (g * L)) * (1 + math.radians(th) ** 2 / 16)
        o = simulate(s, "pendulum", **kw)
        res.append((f"pendulum L={L} g={g}", o["key_quantities"].get("period_s", float('nan')), T))
    for e, g, h0 in ((0.8, 9.81, 3.0), (0.65, 3.71, 2.5), (0.9, 9.81, 2.0)):
        R = 0.12
        s = scene(g, [ball("b", R, 0.5, (0, 0, R + h0))], [{"pair": ["b", "ground"], "restitution": e, "friction": 0.4,
                                                            "rolling_friction": 0.001}])
        o = simulate(s, "bounce", **kw)
        v = math.sqrt(2 * g * h0)
        res.append((f"bounce r e={e}", o["key_quantities"].get("bounce_height_ratio", float('nan')), e * e))
        res.append((f"bounce dt1 e={e}", o["key_quantities"].get("rebound_interval_s", float('nan')), 2 * e * v / g))
    for m2, e, v1 in ((2.0, 0.8, 2.0), (0.5, 1.0, 1.0), (4.0, 0.5, 3.0)):
        r1 = 0.1
        r2 = r1 * m2 ** (1 / 3)
        # centres at the same height, no ground: a head-on 1-D impact (on a floor, unequal radii make it oblique)
        b1 = ball("b1", r1, 1.0, (0, 0, 50.0), (v1, 0, 0))
        b2 = ball("b2", r2, m2, (v1 * 1.5 + r1 + r2, 0, 50.0))
        s = scene(9.81, [b1, b2], [{"pair": ["b1", "b2"], "restitution": e, "friction": 0.0, "rolling_friction": 0.0}])
        s["world"]["ground"]["present"] = False
        o = simulate(s, "collision", **kw)
        if o["errors"]:
            print("ERR", o["errors"])
        res.append((f"collision ratio m2={m2} e={e}", o["key_quantities"].get("struck_speed_ratio", float('nan')),
                    (1 + e) / (1 + m2)))
        res.append((f"collision v1 m2={m2}", o["key_quantities"].get("approach_speed_mps", float('nan')), v1))
    worst = 0
    for name, got, want in res:
        err = abs(got - want) / abs(want)
        worst = max(worst, err) if err == err else 1
        print(f"{name:32s} sim={got:.5f} analytic={want:.5f} err={err*100:.3f}% {'OK' if err <= 0.01 else 'FAIL'}")
    print("WORST %.3f%%" % (worst * 100))
    return worst


if __name__ == "__main__":
    kw = {}
    if len(sys.argv) > 1:
        kw["substeps"] = int(sys.argv[1])
    sys.exit(0 if run(**kw) <= 0.01 else 1)
