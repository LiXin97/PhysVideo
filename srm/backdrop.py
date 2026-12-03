"""The rendered set (floor / cove, backdrop wall, props, sky, sun) around a simulated scene, shared by the Blender
renderer (render_blender.build_scene) and T-sim's occlusion check (sim.visibility -> unoccluded_ratio_window).
No bpy / cv2 at import: Blender is reached only through the Builder `B` passed in.

Layout (PLAN v0.2.6, D-025): the set is laid out in a canonical frame in which the camera looks along +y, then yawed
about the vertical axis through look_at onto the camera's horizontal view direction, so the backdrop is always behind
the objects whichever way the camera faces. The wall sits max(farthest object + 0.3 + 1.0, look_at + max(1.5, 0.5 D))
along that direction (the pre-D-025 arithmetic, now applied to every camera). PhysSpec tasks look exactly along +y:
yaw 0, built with the original arithmetic (no rotation applied at all). A camera looking straight down keeps yaw 0.
"""
import math

import numpy as np

from .camera import basis
from .consts import HEIGHT, WIDTH

Z_FAR_MULT = 3.0


def _rgb(h):
    return tuple(c for c in h) + (1.0,)


ENV_ALIASES = ["lab", "studio", "living", "gym", "warehouse", "park", "court", "tabletop", "planet"]


def env_id(world):
    e = str(world.get("environment", "studio")).lower()
    for k in ENV_ALIASES:
        if k in e:
            return k
    for k, alias in (("workshop", "tabletop"), ("bench", "tabletop"), ("moon", "planet"), ("mars", "planet"),
                     ("outdoor", "park"), ("garden", "park"), ("room", "living"), ("hall", "gym")):
        if k in e:
            return alias
    return "studio"


GROUND_KINDS = ["lab_tile", "studio_grey", "wood_floor", "gym_floor", "concrete", "grass", "asphalt", "regolith", "sand"]


def ground_kind(world, env):
    m = str(world.get("ground", {}).get("material", "")).lower()
    for k in GROUND_KINDS:
        if k in m or k.split("_")[0] in m:
            return k
    for k, alias in (("tile", "lab_tile"), ("grey", "studio_grey"), ("gray", "studio_grey"), ("wood", "wood_floor"),
                     ("parquet", "wood_floor"), ("dust", "regolith"), ("rock", "regolith"), ("lawn", "grass")):
        if k in m:
            return alias
    return {"lab": "lab_tile", "studio": "studio_grey", "living": "wood_floor", "gym": "gym_floor",
            "warehouse": "concrete", "park": "grass", "court": "asphalt", "tabletop": "wood_floor",
            "planet": "regolith"}[env]


def _studio_cove(B, name, x0, x1, y_front, y_wall, z_top, radius, mat):
    """floor + quarter-circle cove + vertical backdrop as one smooth mesh (seamless studio backdrop)."""
    prof = [(y_front, 0.0), (y_wall - radius, 0.0)]
    for k in range(1, 16):
        a = k / 16 * math.pi / 2
        prof.append((y_wall - radius + radius * math.sin(a), radius - radius * math.cos(a)))
    prof += [(y_wall, radius), (y_wall, z_top)]
    if getattr(B, "recording", False):
        B.prims.append({"name": name, "kind": "cove", "x": (float(x0), float(x1)), "prof": [tuple(map(float, p)) for p in prof]})
        return None
    import bmesh
    bm = bmesh.new()
    vs = [[bm.verts.new((x, y, z)) for (y, z) in prof] for x in (x0, x1)]
    for i in range(len(prof) - 1):
        bm.faces.new((vs[0][i], vs[1][i], vs[1][i + 1], vs[0][i + 1]))
    me = B.D.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = B.D.objects.new(name, me)
    B.bpy.context.scene.collection.objects.link(ob)
    me.materials.append(mat)
    return ob


def _world(B, sky, strength):
    """sky = ("flat", rgb) or ("grad", horizon_rgb, zenith_rgb). Depends on height only (no azimuth)."""
    if getattr(B, "recording", False):
        return None
    w = B.D.worlds.new("world")
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    bg.inputs["Strength"].default_value = strength
    if sky[0] == "flat":
        bg.inputs["Color"].default_value = _rgb(sky[1])
    else:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Generated"], sep.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 0.5
        nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        nt.links.new(mr.outputs["Result"], mx.inputs[0])
        mx.inputs[6].default_value = _rgb(sky[1])
        mx.inputs[7].default_value = _rgb(sky[2])
        nt.links.new(mx.outputs[2], bg.inputs["Color"])
    B.bpy.context.scene.world = w


def _sun(B, energy, angle_deg, direction=(0.40, 0.50, -0.77)):
    """direction is in the canonical frame (camera looking along +y): the light comes from behind-right of the camera."""
    if getattr(B, "recording", False):
        return None
    from mathutils import Vector
    ld = B.D.lights.new("sun", "SUN")
    ld.energy = energy
    ld.angle = math.radians(angle_deg)
    ob = B.D.objects.new("sun", ld)
    B.bpy.context.scene.collection.objects.link(ob)
    d = Vector(direction).normalized()
    ob.rotation_euler = (-d).to_track_quat("Z", "Y").to_euler()
    return ob


def _build_canonical(B, scene, states, env, ground):
    """the set for a camera looking along +y (see build_environment)."""
    cam = scene["camera"]
    cpos, look = np.asarray(cam["pos"], float), np.asarray(cam["look_at"], float)
    D = float(np.linalg.norm(look - cpos))
    tanh = math.tan(math.radians(cam["fov_deg"]) / 2)
    tanv = tanh * HEIGHT / WIDTH
    # action extent (x) from the trajectories and static objects
    zs = [p[2] for st in states.values() for p in st["pos"]] + [o["init"]["pos"][2] for o in scene["objects"]]
    ys = [p[1] for st in states.values() for p in st["pos"]] + [o["init"]["pos"][1] for o in scene["objects"]]
    y_obj = max(ys) + 0.3
    y_wall = max(y_obj + 1.0, look[1] + max(1.5, 0.5 * D))  # always behind the farthest object (D-025)
    dw = y_wall - cpos[1]
    hw, hh = dw * tanh, dw * tanv
    cx = float(look[0])
    x0, x1 = cx - 1.4 * hw - 2, cx + 1.4 * hw + 2
    z_top = max(cpos[2] + 1.4 * hh + 1, max(zs) + 1)
    y_front = cpos[1] - 2.0
    present = scene.get("world", {}).get("ground", {}).get("present", True)
    outdoor = env in ("park", "court", "planet")
    gmat = B.surface("ground_" + ground, ground)
    if outdoor:
        R = max(400.0, 20 * D)
        if present:
            B.mesh_obj("ground", "plane", (cx, cpos[1] + R * 0.45, 0.0), (2 * R, 2 * R, 1), gmat)
    elif env == "studio":
        _studio_cove(B, "cove", x0, x1, y_front, y_wall, z_top, min(1.5, 0.3 * (y_wall - y_obj) + 0.3), gmat)
    else:
        if present:
            B.mesh_obj("ground", "plane", ((x0 + x1) / 2, (y_front + y_wall) / 2, 0.0), (x1 - x0, y_wall - y_front, 1),
                       gmat)
        wk = {"lab": "wall_lab", "living": "wall_living", "gym": "wall_gym", "warehouse": "wall_corrugated",
              "tabletop": "wall_pegboard"}[env]
        B.mesh_obj("wall", "plane", ((x0 + x1) / 2, y_wall, z_top / 2), (x1 - x0, z_top, 1),
                   B.surface("wall_" + env, wk), rot=(math.pi / 2, 0, 0))
    # ---------------- props (behind the action, mostly toward the frame sides)
    def P(name, kind, xf, yb, dims, mat, z=None, rot=(0, 0, 0), smooth=False):
        """xf: x as a fraction of the half frame width at the wall; yb: distance in front of the wall."""
        x = cx + xf * hw
        y = y_wall - yb - dims[1] / 2
        zz = dims[2] / 2 if z is None else z
        return B.mesh_obj(name, kind, (x, y, zz), dims, mat, rot, smooth)

    flat = lambda *v: B.surface("flat_" + ",".join(map(str, v)), "flat:" + ",".join(map(str, v)))  # noqa: E731
    if env == "lab":
        P("baseboard", "box", 0, 0.0, (x1 - x0, 0.02, 0.12), flat(0.25, 0.27, 0.30, 0.5))
        P("bench", "box", -0.65, 0.05, (2.0, 0.7, 0.88), flat(0.85, 0.86, 0.88, 0.5))
        P("bench_top", "box", -0.65, 0.03, (2.06, 0.74, 0.04), flat(0.10, 0.10, 0.11, 0.3), z=0.90)
        P("whiteboard", "box", 0.55, 0.0, (1.8, 0.03, 1.1), flat(0.95, 0.95, 0.95, 0.2), z=1.6)
        P("wb_frame", "box", 0.55, -0.005, (1.86, 0.02, 1.16), flat(0.55, 0.56, 0.58, 0.3, 0.8), z=1.6)
        P("cabinet", "box", 0.85, 0.05, (0.9, 0.5, 1.9), flat(0.30, 0.45, 0.62, 0.4))
        P("flask", "cone", -0.8, 0.3, (0.14, 0.14, 0.22), flat(0.3, 0.6, 0.8, 0.1), z=1.03)
    elif env == "studio":
        pass  # plain seamless backdrop (the prompt describes nothing else)
    elif env == "living":
        P("baseboard", "box", 0, 0.0, (x1 - x0, 0.02, 0.10), flat(0.92, 0.92, 0.9, 0.5))
        sofa = flat(0.20, 0.28, 0.45, 0.9)
        P("sofa_base", "box", -0.6, 0.1, (2.2, 0.9, 0.45), sofa)
        P("sofa_back", "box", -0.6, 0.05, (2.2, 0.25, 0.9), sofa)
        P("sofa_arm_l", "box", -0.6 - 1.05 / max(hw, 1e-3), 0.1, (0.2, 0.9, 0.65), sofa)
        P("sofa_arm_r", "box", -0.6 + 1.05 / max(hw, 1e-3), 0.1, (0.2, 0.9, 0.65), sofa)
        P("picture", "box", 0.5, 0.0, (1.0, 0.03, 0.7), flat(0.75, 0.55, 0.30, 0.4), z=1.6)
        P("lamp_pole", "cyl", 0.85, 0.3, (0.04, 0.04, 1.5), flat(0.1, 0.1, 0.1, 0.3, 0.8))
        P("lamp_shade", "cone", 0.85, 0.15, (0.45, 0.45, 0.4), flat(0.95, 0.9, 0.8, 0.8), z=1.6)
        P("plant_pot", "cyl", 0.3, 0.3, (0.35, 0.35, 0.4), flat(0.6, 0.35, 0.2, 0.7))
        leaf = flat(0.12, 0.35, 0.10, 0.8)
        for j, (dx, h, tilt) in enumerate([(-0.10, 1.0, -0.25), (0.0, 1.2, 0.0), (0.10, 0.95, 0.25),
                                           (-0.05, 0.8, -0.12), (0.06, 0.85, 0.15)]):
            P(f"plant_leaf{j}", "cone", 0.3 + dx / max(hw, 1e-3), 0.3, (0.12, 0.05, h), leaf, z=0.4 + h / 2,
              rot=(0, tilt, 0))
    elif env == "gym":
        P("pads", "box", 0, 0.0, (x1 - x0, 0.06, 1.8), flat(0.10, 0.20, 0.55, 0.7))
        P("bleacher1", "box", 0.7, 0.1, (3.0, 0.5, 0.45), flat(0.62, 0.45, 0.25, 0.5))
        P("bleacher2", "box", 0.7, 0.1, (3.0, 0.3, 0.9), flat(0.62, 0.45, 0.25, 0.5))
        P("banner", "box", -0.5, 0.0, (2.5, 0.02, 0.8), flat(0.75, 0.10, 0.08, 0.6), z=3.2)
    elif env == "warehouse":
        up, beam, box = flat(0.85, 0.40, 0.05, 0.5, 0.3), flat(0.10, 0.25, 0.60, 0.5, 0.3), flat(0.55, 0.40, 0.24, 0.9)
        for xf in (-0.75, 0.75):
            for dx in (-1.3, 1.3):
                P(f"upright{xf}{dx}", "box", xf + dx / max(hw, 1e-3), 0.1, (0.08, 0.08, 4.0), up)
            for zb in (0.15, 1.5, 2.85):
                P(f"beam{xf}{zb}", "box", xf, 0.1, (2.7, 0.08, 0.1), beam, z=zb)
                for k in (-0.8, 0.0, 0.8):
                    P(f"carton{xf}{zb}{k}", "box", xf + k / max(hw, 1e-3), 0.25, (0.7, 0.6, 0.55), box, z=zb + 0.33)
    elif env == "tabletop":
        top = B.surface("wood_bench", "wood_bench")
        P("bench_top", "box", 0.0, 0.05, (max(2.4, 1.2 * hw), 0.9, 0.06), top, z=0.92)
        for xf in (-1, 1):
            P(f"bench_leg{xf}", "box", xf * 0.45 * max(2.4, 1.2 * hw) / max(hw, 1e-3), 0.1, (0.08, 0.08, 0.89),
              flat(0.45, 0.30, 0.16, 0.6))
        P("toolbox", "box", 0.6, 0.3, (0.5, 0.25, 0.25), flat(0.70, 0.08, 0.06, 0.4), z=1.08)
        P("vise", "box", -0.6, 0.4, (0.2, 0.15, 0.18), flat(0.15, 0.25, 0.45, 0.4, 0.6), z=1.04)
    elif env == "park":
        for k, (xf, yb, s) in enumerate([(-0.8, -6, 1.0), (0.7, -10, 1.2), (-0.2, -22, 1.4), (0.3, -35, 1.3),
                                         (-0.6, -45, 1.5), (0.9, -30, 1.1)]):
            y = y_wall + 4 - yb
            trunk = flat(0.25, 0.16, 0.08, 0.9)
            B.mesh_obj(f"trunk{k}", "cyl", (cx + xf * hw * (1 + y / dw) * 0.5, y, 1.5 * s), (0.35 * s, 0.35 * s, 3 * s),
                       trunk)
            B.mesh_obj(f"crown{k}", "cone", (cx + xf * hw * (1 + y / dw) * 0.5, y, 5.0 * s), (2.6 * s, 2.6 * s, 6.0 * s),
                       flat(0.10, 0.30 + 0.03 * k, 0.07, 0.9))
        for k in range(14):  # distant tree line
            y = y_wall + 90 + 8 * (k % 3)
            B.mesh_obj(f"far{k}", "cone", (cx + (k - 7) * 0.2 * (dw + 90) * tanh, y, 7.0), (12, 10, 14),
                       flat(0.09, 0.24, 0.07, 0.9))
        B.mesh_obj("bench", "box", (cx - 0.35 * hw, y_wall + 1.5, 0.45), (1.8, 0.5, 0.06), flat(0.4, 0.25, 0.12, 0.7))
    elif env == "court":
        fence = flat(0.08, 0.25, 0.15, 0.9)
        B.mesh_obj("windscreen", "plane", (cx, y_wall + 3, 1.0), (x1 - x0 + 20, 2.0, 1), fence, rot=(math.pi / 2, 0, 0))
        for k in range(-12, 13):
            B.mesh_obj(f"post{k}", "cyl", (cx + k * 3.0 * max(1, hw / 10), y_wall + 3.05, 1.75), (0.06, 0.06, 3.5),
                       flat(0.3, 0.3, 0.32, 0.4, 0.9))
        B.mesh_obj("rail", "cyl", (cx, y_wall + 3.05, 3.5), (0.05, 0.05, x1 - x0 + 20), flat(0.3, 0.3, 0.32, 0.4, 0.9),
                   rot=(0, math.pi / 2, 0))
        B.mesh_obj("hoop_pole", "cyl", (cx + 0.7 * hw, y_wall + 1.0, 1.6), (0.12, 0.12, 3.2), flat(0.1, 0.1, 0.1, 0.4, 0.8))
        B.mesh_obj("backboard", "box", (cx + 0.7 * hw, y_wall + 0.6, 3.4), (1.8, 0.04, 1.05), flat(0.95, 0.95, 0.95, 0.3))
        for k in range(16):  # distant tree line
            y = y_wall + 100 + 10 * (k % 3)
            B.mesh_obj(f"far{k}", "cone", (cx + (k - 8) * 0.18 * (dw + 100) * tanh, y, 7.0), (14, 10, 14),
                       flat(0.08, 0.22 + 0.02 * (k % 3), 0.07, 0.9))
    elif env == "planet":
        rock = B.surface("rock", "rock")
        rng = np.random.default_rng(7)
        for k in range(40):
            y = y_wall + rng.uniform(0.5, 40)
            s = rng.uniform(0.2, 1.2) * (1 + y / 20)
            xx = cx + rng.uniform(-1.5, 1.5) * hw * (1 + (y - y_wall) / dw)
            B.mesh_obj(f"rock{k}", "ico", (xx, y, 0.15 * s), (s, 0.8 * s, 0.6 * s), rock,
                       rot=tuple(rng.uniform(0, 3, 3)))
        for k in range(8):  # distant ridge
            B.mesh_obj(f"ridge{k}", "ico", (cx + (k - 4) * 0.35 * (dw + 250) * tanh, y_wall + 250 + 30 * (k % 2), 0),
                       (120, 60, 30 + 10 * (k % 3)), rock)
    # ---------------- lighting
    if env == "planet":
        _world(B, ("grad", (0.20, 0.15, 0.12), (0.02, 0.02, 0.04)), 1.0)
        _sun(B, 4.0, 1.5, (0.55, 0.45, -0.70))
    elif outdoor:
        _world(B, ("grad", (0.75, 0.85, 0.95), (0.25, 0.45, 0.85)), 0.8)
        _sun(B, 3.0, 3.0)
    else:
        _world(B, ("flat", (0.85, 0.85, 0.85)), 0.45)
        _sun(B, 2.4, 12.0)
    return {"y_wall": y_wall, "D": D, "cam_to_wall": dw, "z_far": Z_FAR_MULT * dw}


# ================================================================================================ camera-relative frame
def env_frame(cam):
    """(psi, pivot): yaw psi (rad) taking +y onto the camera's horizontal view direction, pivot = look_at (x, y).
    psi is exactly 0.0 for a camera looking along +y; a camera looking straight down keeps psi = 0."""
    pos, look = np.asarray(cam["pos"], float), np.asarray(cam["look_at"], float)
    fwd, _, _ = basis(pos, look)
    if math.hypot(fwd[0], fwd[1]) < 1e-6:
        return 0.0, look[:2].copy()
    return math.atan2(-fwd[0], fwd[1]), look[:2].copy()


def yaw_xy(p, psi, c):
    """rotate points (..., 3) by psi about the vertical axis through c = (x, y)."""
    p = np.array(p, float)
    cs, sn = math.cos(psi), math.sin(psi)
    x, y = p[..., 0] - c[0], p[..., 1] - c[1]
    p[..., 0], p[..., 1] = c[0] + cs * x - sn * y, c[1] + sn * x + cs * y
    return p


def _to_canonical(scene, states, psi, c):
    cam = dict(scene["camera"], pos=yaw_xy(scene["camera"]["pos"], -psi, c).tolist(),
               look_at=yaw_xy(scene["camera"]["look_at"], -psi, c).tolist())
    objs = [dict(o, init=dict(o["init"], pos=yaw_xy(o["init"]["pos"], -psi, c).tolist())) for o in scene["objects"]]
    st = {k: dict(v, pos=yaw_xy(v["pos"], -psi, c)) for k, v in states.items()}
    return dict(scene, camera=cam, objects=objs), st


def build_environment(B, scene, states, env, ground):
    """Builds the set (Blender via B, or records primitives when B is an EnvRecorder). Returns y_wall / cam_to_wall in
    the canonical frame, z_far, and yaw_deg."""
    psi, c = env_frame(scene["camera"])
    if psi == 0.0:
        info = _build_canonical(B, scene, states, env, ground)
    else:
        sc, st = _to_canonical(scene, states, psi, c)
        recording = getattr(B, "recording", False)
        before = None if recording else {ob.name for ob in B.D.objects}
        info = _build_canonical(B, sc, st, env, ground)
        if not recording:
            for ob in B.D.objects:   # every object of the set (meshes, cove, sun); default XYZ euler: z + psi = yaw
                if ob.name not in before:
                    ob.location = tuple(yaw_xy(np.array(ob.location), psi, c))
                    e = ob.rotation_euler
                    ob.rotation_euler = (e[0], e[1], e[2] + psi)
    if getattr(B, "recording", False):
        B.yaw = (psi, c)
    info["yaw_deg"] = round(math.degrees(psi), 4)
    return info


# ================================================================================================ occlusion (no bpy)
class EnvRecorder:
    """Stand-in for render_blender.Builder: records the set's primitives (canonical frame) instead of building them."""
    recording = True

    def __init__(self):
        self.prims, self.yaw = [], (0.0, np.zeros(2))

    def surface(self, name, kind):
        return None

    def mesh_obj(self, name, kind, loc, dims, mat, rot=(0, 0, 0), smooth=False):
        self.prims.append({"name": name, "kind": kind, "loc": tuple(map(float, loc)), "dims": tuple(map(float, dims)),
                           "rot": tuple(map(float, rot))})


def _unit_mesh(kind, seg=48):
    """triangles (n, 3, 3) of the unit primitives render_blender.Builder.mesh_obj creates (spheres coarser)."""
    if kind == "plane":
        v = np.array([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)], float)
        return v[[[0, 1, 2], [0, 2, 3]]]
    if kind == "box":
        c = np.array([(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)], float)
        quads = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
        return np.array([c[[q[0], q[1], q[2]]] for q in quads] + [c[[q[0], q[2], q[3]]] for q in quads])
    if kind in ("cyl", "cone"):
        a = np.linspace(0, 2 * np.pi, seg + 1)
        r2 = 0.5 if kind == "cyl" else 0.0          # bmesh create_cone: radius1 at z = -depth/2, radius2 at +depth/2
        lo = np.stack([0.5 * np.cos(a), 0.5 * np.sin(a), np.full_like(a, -0.5)], -1)
        hi = np.stack([r2 * np.cos(a), r2 * np.sin(a), np.full_like(a, 0.5)], -1)
        t = []
        for i in range(seg):
            t += [(lo[i], lo[i + 1], hi[i + 1]), (lo[i], hi[i + 1], hi[i]),
                  ((0, 0, -0.5), lo[i], lo[i + 1]), ((0, 0, 0.5), hi[i], hi[i + 1])]
        return np.array(t, float)
    if kind in ("sphere", "ico"):
        th, ph = np.linspace(0, np.pi, 13), np.linspace(0, 2 * np.pi, 25)
        P = 0.5 * np.stack([np.sin(th)[:, None] * np.cos(ph)[None], np.sin(th)[:, None] * np.sin(ph)[None],
                            np.cos(th)[:, None] * np.ones_like(ph)[None]], -1)
        t = []
        for i in range(12):
            for j in range(24):
                t += [(P[i, j], P[i + 1, j], P[i + 1, j + 1]), (P[i, j], P[i + 1, j + 1], P[i, j + 1])]
        return np.array(t, float)
    raise ValueError(kind)


def _euler_xyz(rot):
    a, b, c = rot
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def backdrop_triangles(scene, states):
    """world-frame triangles of the set as render_blender would build it, one (n, 3, 3) array per primitive."""
    world = scene.get("world", {}) or {}
    env = env_id(world)
    R = EnvRecorder()
    build_environment(R, scene, states, env, ground_kind(world, env))
    psi, c = R.yaw
    out = []
    for p in R.prims:
        if p["kind"] == "cove":
            (x0, x1), pr = p["x"], p["prof"]
            t = []
            for (ya, za), (yb, zb) in zip(pr[:-1], pr[1:]):
                q = np.array([(x0, ya, za), (x1, ya, za), (x1, yb, zb), (x0, yb, zb)], float)
                t += [q[[0, 1, 2]], q[[0, 2, 3]]]
            tri = np.array(t)
        else:
            tri = _unit_mesh(p["kind"]) * np.asarray(p["dims"]) @ _euler_xyz(p["rot"]).T + np.asarray(p["loc"])
        out.append(yaw_xy(tri, psi, c) if psi else tri)
    return out


def _segment_hits(O, T, tri, eps=1e-6):
    """bool [N]: does segment O -> T[i] cross any triangle strictly between its ends (Moller-Trumbore, two-sided)."""
    D = T - O
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    pv = np.cross(D[:, None, :], e2[None])
    det = np.einsum("nmk,mk->nm", pv, e1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = O - tri[:, 0]
    u = np.einsum("nmk,mk->nm", pv, s) * inv
    qv = np.cross(s, e1)
    v = (D @ qv.T) * inv
    t = np.einsum("mk,mk->m", qv, e2)[None] * inv
    return (ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > eps) & (t < 1 - eps)).any(1)


def unoccluded(scene, states, cam, points, tris=None):
    """bool [N]: points (N, 3) visible from the camera as far as the set is concerned (other scene objects ignored)."""
    O = np.asarray(cam["pos"], float)
    T = np.asarray(points, float).reshape(-1, 3)
    tris = backdrop_triangles(scene, states) if tris is None else tris
    hit = np.zeros(len(T), bool)
    D = T - O
    dd = np.maximum((D * D).sum(1), 1e-12)
    for tri in tris:
        v = tri.reshape(-1, 3)
        ctr = v.mean(0)
        rad = np.sqrt(((v - ctr) ** 2).sum(1).max())
        tt = np.clip(((ctr - O) @ D.T) / dd, 0, 1)
        near = np.linalg.norm(O + tt[:, None] * D - ctr, axis=1) <= rad   # cull: segment misses the bounding sphere
        idx = np.nonzero(near & ~hit)[0]
        for k in range(0, len(idx), 256):
            j = idx[k:k + 256]
            hit[j] |= _segment_hits(O, T[j], tri)
    return ~hit
