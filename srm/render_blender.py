"""Blender (bpy, Cycles) renderer for T-sim assets (PLAN §1.2): simulated SceneSpec -> truth RGB video + the control
signals Wan2.2-Fun-Control was trained on.

usage (on a node, from a /tmp copy of the package):
  CUDA_CACHE_MAXSIZE=4294967295 CUDA_CACHE_PATH=/tmp/srm/nv_cache CUDA_VISIBLE_DEVICES=0 \
  python3 -m srm.render_blender --tasks list.txt --out OUT [--shard i/n] [--device gpu|cpu] [--sheet]
  list.txt: one hidden task json per line (data/physspec/v1/hidden/<split>/<id>.json); T-sim is re-run per task.
importable: render_task(scene, states, out_dir, stem, device="gpu") -> meta dict.
Frame rate / resolution (EXP-009 D-094 truth check only): --fps F --frames N --width W --height H (render_task(fps=,
width=, height=, frames=)). Defaults 16 fps, 81 frames, 832x480: every output unchanged. T-sim is
re-run at that rate (sim.simulate(fps=, frames=)); the SceneSpec render-block validation is not touched. The camera
keeps its horizontal fov (sensor_fit HORIZONTAL), so 1280x720 sees the same width as 832x480 and slightly less height.

Outputs per stem (832x480, 81 frames, 16 fps, H.264 crf 12 yuv420p, frames piped to ffmpeg):
  <stem>_rgb.mp4    Cycles truth render (procedural set per world.environment, materials from `appearance`)
  <stem>_depth.mp4  VideoX-Fun ZoeDepth convention: camera-space z per frame, (z - p2)/(p85 - p2), inverted, *255, clipped
                    (rays that hit nothing and anything beyond Z_FAR_MULT * (camera->wall distance) are set to that far value)
  <stem>_edges.mp4  VideoX-Fun VideoToCanny: cv2.Canny(RGB2GRAY(rgb), 100, 200), 3-channel
  <stem>_traj.mp4   VideoX-Fun CreateTrajectoryBasedOnKJNodes: 200x200 gaussian (sigma 40, circular cut) resized into
                    the box centre +- int(50*sqrt(H*W/(1280*720))) (= 32 px), one blob per dynamic object, pixel-wise max
  <stem>_seg.npz    ids [n], mask uint8 [81,480,832]: 1 + index into ids, 0 = background/static (Cycles IndexOB pass from a
                    separate 1-sample render with a 0.01 px pixel filter, i.e. point-sampled at pixel centres, no AA)
  <stem>_f0.png     first rgb frame
  <stem>_meta.json  settings, timings, device, versions, camera.project tracks (u, v, z) and the mask-centroid check
Camera: camera.py convention (horizontal fov, look_at, no roll); Blender sensor_fit HORIZONTAL. Pixel (i, j) covers
[i, i+1) x [j, j+1) in project() coordinates, so a mask centroid is mean(index) + 0.5.
Import this module before anything else imports cv2 in the process (it enables OpenCV's EXR reader).
seg.npz `mask` holds 1 + index; a T-render region_mask is derived as (mask == k + 1).
Set SRM_COMMIT when running from a /tmp copy (no .git there). Cycles GPU uses CUDA (no OptiX under this bpy);
first process on a fresh CUDA_CACHE_PATH JIT-compiles the kernels (~5 min), later ones start in ~1 s.
Object rotation is not rendered (sim states carry positions only); the PhysSpec balls never spin (frictionless slides,
no initial spin), so this is exact for P1-P5.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")  # must precede the cv2 import
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from .camera import basis, focal_px, init_euler, project  # noqa: E402
from .backdrop import (ENV_ALIASES, GROUND_KINDS, Z_FAR_MULT, build_environment, env_id,  # noqa: E402,F401
                       ground_kind)
from .consts import FPS, FRAMES, HEIGHT, WIDTH  # noqa: E402

CRF = 12
CANNY = (100, 200)
TRAJ_HALF = int(50 * ((HEIGHT * WIDTH) / (1280 * 720)) ** 0.5)
SAMPLES = {"gpu": 64, "cpu": 32}
VIEW_TRANSFORM = "Standard"


# ================================================================================================ control signals (no bpy)
def gaussian_heatmap(size=200):
    """vectorised VideoX-Fun gen_gaussian_heatmap (comfyui/comfyui_nodes.py)."""
    circle = cv2.circle(np.zeros((size, size), np.float32), (size // 2, size // 2), size // 2 - 1, 1, -1)
    i, j = np.mgrid[0:size, 0:size].astype(np.float32)
    g = 1 / (2 * np.pi * 40 ** 2) * np.exp(-0.5 * ((i - size / 2) ** 2 / 40 ** 2 + (j - size / 2) ** 2 / 40 ** 2))
    g = g * circle
    return (g / g.max() * 255).astype(np.uint8)


def traj_half(width=WIDTH, height=HEIGHT):
    return TRAJ_HALF if (width, height) == (WIDTH, HEIGHT) else int(50 * ((height * width) / (1280 * 720)) ** 0.5)


def traj_frames(tracks, width=WIDTH, height=HEIGHT):
    """tracks: {id: (uv [F,2], z [F])} -> uint8 [F,H,W,3] (VideoX-Fun CreateTrajectoryBasedOnKJNodes, max-combined)."""
    heat = gaussian_heatmap()
    half = traj_half(width, height)
    n = len(next(iter(tracks.values()))[0])
    out = np.zeros((n, height, width, 3), np.uint8)
    for uv, z in tracks.values():
        for f in range(n):
            if z[f] <= 0 or not np.all(np.isfinite(uv[f])):
                continue
            cx, cy = int(round(uv[f, 0])), int(round(uv[f, 1]))
            y1, y2 = max(cy - half, 0), min(cy + half, height - 1)
            x1, x2 = max(cx - half, 0), min(cx + half, width - 1)
            if x2 - x1 > 3 and y2 - y1 > 3:
                m = cv2.resize(heat, (x2 - x1, y2 - y1))[:, :, None]
                out[f, y1:y2, x1:x2] = np.maximum(m, out[f, y1:y2, x1:x2])
    return out


def depth_frame(z, z_far):
    """camera-space z [H,W] (inf/huge = no hit) -> uint8 [H,W,3], VideoX-Fun VideoToDepth normalisation."""
    d = np.where(np.isfinite(z) & (z < z_far), z, z_far).astype(np.float64)
    vmin, vmax = np.percentile(d, 2), np.percentile(d, 85)
    d = 1.0 - (d - vmin) / max(vmax - vmin, 1e-6)
    g = (d * 255.0).clip(0, 255).astype(np.uint8)
    return np.repeat(g[:, :, None], 3, 2)


def edge_frame(rgb):
    e = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), *CANNY)
    return cv2.cvtColor(e, cv2.COLOR_GRAY2RGB)


def write_mp4(path, frames, fps=FPS, crf=CRF):
    import imageio_ffmpeg
    tmp = path + ".part.mp4"
    h, w = frames[0].shape[:2]
    gen = imageio_ffmpeg.write_frames(tmp, (w, h), fps=fps, codec="libx264", quality=None, pix_fmt_in="rgb24",
                                      pix_fmt_out="yuv420p", macro_block_size=16, ffmpeg_log_level="error",
                                      output_params=["-crf", str(crf), "-preset", "medium"])
    gen.send(None)
    for fr in frames:
        gen.send(np.ascontiguousarray(fr, dtype=np.uint8))
    gen.close()
    os.replace(tmp, path)


def sphere_silhouette_centre(center, radius, cam, width=WIDTH, height=HEIGHT):
    """image centre of the (elliptical) perspective silhouette of a sphere: along the radial line through the principal
    point its extremes are the images of the rays at theta -+ alpha (alpha = asin(r/|C|)), so the centre is the mean."""
    pos = np.asarray(cam["pos"], float)
    fwd, right, up = basis(pos, cam["look_at"])
    f = focal_px(cam["fov_deg"], width)
    d = np.atleast_2d(np.asarray(center, float)) - pos
    x, y, z = d @ right, d @ up, d @ fwd
    rho = np.hypot(x, y)
    th = np.arctan2(rho, z)
    al = np.arcsin(np.clip(radius / np.linalg.norm(d, axis=1), 0, 1))
    rad = f * (np.tan(th + al) + np.tan(th - al)) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        ux = np.where(rho > 1e-12, x / rho, 0.0)
        uy = np.where(rho > 1e-12, y / rho, 0.0)
    return np.stack([width / 2 + rad * ux, height / 2 - rad * uy], -1)


def projection_check(mask, ids, scene, states, min_area=12, width=WIDTH, height=HEIGHT):
    """per dynamic sphere: mask centroid (+0.5 px pixel-centre offset) vs camera.project(sim centre) and vs the exact
    silhouette centre; frames where the mask touches the border or is tiny are skipped."""
    cam = scene["camera"]
    objs = {o["id"]: o for o in scene["objects"]}
    res = {}
    H, W = mask.shape[1:]
    for k, oid in enumerate(ids):
        o = objs[oid]
        P = np.asarray(states[oid]["pos"], float)
        uv, _ = project(P, cam, width, height)
        sil = (sphere_silhouette_centre(P, o["size"].get("radius", 0), cam, width, height) if o["shape"] == "sphere"
               else uv)
        e_proj, e_sil = [], []
        for f in range(mask.shape[0]):
            ys, xs = np.nonzero(mask[f] == k + 1)
            if len(xs) < min_area or xs.min() == 0 or ys.min() == 0 or xs.max() == W - 1 or ys.max() == H - 1:
                continue
            c = np.array([xs.mean() + 0.5, ys.mean() + 0.5])
            e_proj.append(np.linalg.norm(c - uv[f]))
            e_sil.append(np.linalg.norm(c - sil[f]))
        if e_proj:
            res[oid] = {"frames": len(e_proj), "max_err_vs_project_px": round(float(max(e_proj)), 4),
                        "mean_err_vs_project_px": round(float(np.mean(e_proj)), 4),
                        "max_err_vs_silhouette_px": round(float(max(e_sil)), 4),
                        "mean_err_vs_silhouette_px": round(float(np.mean(e_sil)), 4)}
        else:
            res[oid] = {"frames": 0}
    return res


# ================================================================================================ appearance tables
def _rgb(h):
    return tuple(c for c in h) + (1.0,)


from .appearance import BALL_MATS, COLOR_WORDS, GENERIC_MATS, material_spec  # noqa: E402,F401  (moved, unchanged)


# ================================================================================================ bpy scene building
class Builder:
    def __init__(self, bpy):
        self.bpy = bpy
        self.D = bpy.data
        self.mats = {}

    # ---------------------------------------------------------------- materials
    def _new_mat(self, name):
        m = self.D.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        return m, nt, bsdf

    def _coords(self, nt, mode="object", scale=(1, 1, 1)):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = scale
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        if mode == "xz":  # vertical walls in the x-z plane: (x, z, y)
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            comb = nt.nodes.new("ShaderNodeCombineXYZ")
            nt.links.new(tc.outputs["Object"], sep.inputs[0])
            nt.links.new(sep.outputs["X"], comb.inputs["X"])
            nt.links.new(sep.outputs["Z"], comb.inputs["Y"])
            nt.links.new(sep.outputs["Y"], comb.inputs["Z"])
            nt.links.new(comb.outputs[0], mp.inputs["Vector"])
        return mp.outputs["Vector"]

    def _noise(self, nt, vec, scale, detail=4.0, rough=0.55):
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough
        nt.links.new(vec, n.inputs["Vector"])
        return n.outputs["Fac"]

    def _mix(self, nt, fac, c1, c2):
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        if isinstance(fac, float):
            mx.inputs[0].default_value = fac
        else:
            nt.links.new(fac, mx.inputs[0])
        for sock, c in ((mx.inputs[6], c1), (mx.inputs[7], c2)):
            if isinstance(c, tuple):
                sock.default_value = _rgb(c[:3])
            else:
                nt.links.new(c, sock)
        return mx.outputs[2]

    def _ramp(self, nt, fac, lo, hi):
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = lo
        mr.inputs["From Max"].default_value = hi
        nt.links.new(fac, mr.inputs["Value"])
        return mr.outputs["Result"]

    def _bump(self, nt, bsdf, height, strength=0.2, dist=0.01):
        b = nt.nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value = strength
        b.inputs["Distance"].default_value = dist
        nt.links.new(height, b.inputs["Height"])
        nt.links.new(b.outputs["Normal"], bsdf.inputs["Normal"])

    def _set(self, bsdf, spec):
        bsdf.inputs["Base Color"].default_value = _rgb(spec["base"])
        bsdf.inputs["Roughness"].default_value = spec.get("rough", 0.5)
        bsdf.inputs["Metallic"].default_value = spec.get("metallic", 0.0)
        if spec.get("coat"):
            bsdf.inputs["Coat Weight"].default_value = spec["coat"]
            bsdf.inputs["Coat Roughness"].default_value = 0.05
        if spec.get("sheen"):
            bsdf.inputs["Sheen Weight"].default_value = spec["sheen"]
            bsdf.inputs["Sheen Roughness"].default_value = 0.6
            bsdf.inputs["Sheen Tint"].default_value = _rgb((0.9, 1.0, 0.6))
        if spec.get("transmission"):
            bsdf.inputs["Transmission Weight"].default_value = spec["transmission"]
            bsdf.inputs["IOR"].default_value = spec.get("ior", 1.5)

    def object_material(self, appearance, ball=True, color=None):
        """unit-scale object coordinates (ball meshes have radius 1 and are scaled by r). `color` (optional SceneSpec
        object field, event-chain tasks v0.2.8): one of COLOR_WORDS, overrides the base colour of any material
        (textured ones too); objects without it render exactly as before."""
        key = (appearance, ball, color)
        if key in self.mats:
            return self.mats[key]
        spec = material_spec(appearance, ball)
        if color in COLOR_WORDS:
            spec = dict(spec, base=COLOR_WORDS[color])
            spec.pop("base2", None)
            if spec.get("tex") == "beach":       # fixed multi-colour gores would contradict the single colour
                spec.pop("tex")
        m, nt, bsdf = self._new_mat("obj_" + (appearance or "default")[:40])
        self._set(bsdf, spec)
        tex = spec.get("tex")
        if tex:
            vec = self._coords(nt)
            if tex == "basketball":  # black seams: two great circles + two small circles (cheap approximation)
                sep = nt.nodes.new("ShaderNodeSeparateXYZ")
                nt.links.new(vec, sep.inputs[0])
                w = 0.035

                def band(sock, centre):
                    mth = nt.nodes.new("ShaderNodeMath")
                    mth.operation = "ABSOLUTE"
                    sub = nt.nodes.new("ShaderNodeMath")
                    sub.operation = "SUBTRACT"
                    nt.links.new(sock, sub.inputs[0])
                    sub.inputs[1].default_value = centre
                    nt.links.new(sub.outputs[0], mth.inputs[0])
                    lt = nt.nodes.new("ShaderNodeMath")
                    lt.operation = "LESS_THAN"
                    nt.links.new(mth.outputs[0], lt.inputs[0])
                    lt.inputs[1].default_value = w
                    return lt.outputs[0]

                absx = nt.nodes.new("ShaderNodeMath")
                absx.operation = "ABSOLUTE"
                nt.links.new(sep.outputs["X"], absx.inputs[0])
                seams = [band(sep.outputs["X"], 0.0), band(sep.outputs["Z"], 0.0), band(absx.outputs[0], 0.72)]
                acc = seams[0]
                for s in seams[1:]:
                    mx = nt.nodes.new("ShaderNodeMath")
                    mx.operation = "MAXIMUM"
                    nt.links.new(acc, mx.inputs[0])
                    nt.links.new(s, mx.inputs[1])
                    acc = mx.outputs[0]
                col = self._mix(nt, acc, spec["base"], (0.02, 0.02, 0.02))
                nt.links.new(col, bsdf.inputs["Base Color"])
                self._bump(nt, bsdf, self._noise(nt, vec, 120.0, 2.0), 0.15, 0.002)
            elif tex == "beach":  # six coloured gores pole to pole + white polar caps
                sep = nt.nodes.new("ShaderNodeSeparateXYZ")
                nt.links.new(vec, sep.inputs[0])
                at = nt.nodes.new("ShaderNodeMath")
                at.operation = "ARCTAN2"
                nt.links.new(sep.outputs["Y"], at.inputs[0])
                nt.links.new(sep.outputs["X"], at.inputs[1])
                u = nt.nodes.new("ShaderNodeMapRange")
                u.inputs["From Min"].default_value = -math.pi
                u.inputs["From Max"].default_value = math.pi
                nt.links.new(at.outputs[0], u.inputs["Value"])
                cr = nt.nodes.new("ShaderNodeValToRGB")
                cr.color_ramp.interpolation = "CONSTANT"
                gores = [(0.80, 0.05, 0.05), (0.95, 0.80, 0.05), (0.05, 0.20, 0.75),
                         (0.92, 0.92, 0.90), (0.05, 0.55, 0.15), (0.95, 0.40, 0.03)]
                els = cr.color_ramp.elements
                els[0].position, els[0].color = 0.0, _rgb(gores[0])
                els[1].position, els[1].color = 1.0 / 6, _rgb(gores[1])
                for i in range(2, 6):
                    e = els.new(i / 6)
                    e.color = _rgb(gores[i])
                nt.links.new(u.outputs["Result"], cr.inputs["Fac"])
                az = nt.nodes.new("ShaderNodeMath")
                az.operation = "ABSOLUTE"
                nt.links.new(sep.outputs["Z"], az.inputs[0])
                cap = nt.nodes.new("ShaderNodeMath")
                cap.operation = "GREATER_THAN"
                nt.links.new(az.outputs[0], cap.inputs[0])
                cap.inputs[1].default_value = 0.88
                col = self._mix(nt, cap.outputs[0], cr.outputs["Color"], spec["base"])
                nt.links.new(col, bsdf.inputs["Base Color"])
            else:
                scale = {"wood": 3.0, "fuzz": 40.0, "marble": 2.5, "clay": 8.0}[tex]
                fac = self._noise(nt, vec, scale, 6.0 if tex != "fuzz" else 2.0)
                if tex == "wood":
                    wave = nt.nodes.new("ShaderNodeTexWave")
                    wave.wave_type = "RINGS"
                    wave.inputs["Scale"].default_value = 2.0
                    wave.inputs["Distortion"].default_value = 4.0
                    nt.links.new(vec, wave.inputs["Vector"])
                    fac = wave.outputs["Fac"]
                col = self._mix(nt, self._ramp(nt, fac, 0.3, 0.7), spec["base"], spec.get("base2", spec["base"]))
                nt.links.new(col, bsdf.inputs["Base Color"])
                if tex in ("fuzz", "clay"):
                    self._bump(nt, bsdf, fac, 0.25 if tex == "fuzz" else 0.15, 0.005)
        self.mats[key] = m
        return m

    def surface(self, name, kind):
        """world-scale procedural surfaces (object coordinates of objects placed with unit scale)."""
        if name in self.mats:
            return self.mats[name]
        m, nt, bsdf = self._new_mat(name)
        wall = kind.startswith("wall_")
        vec = self._coords(nt, "xz" if wall else "object")
        bsdf.inputs["Roughness"].default_value = 0.6

        def tiles(c1, c2, mortar, bw, rh, offset=0.0, msize=0.006):
            br = nt.nodes.new("ShaderNodeTexBrick")
            br.offset = offset
            br.inputs["Color1"].default_value = _rgb(c1)
            br.inputs["Color2"].default_value = _rgb(c2)
            br.inputs["Mortar"].default_value = _rgb(mortar)
            br.inputs["Scale"].default_value = 1.0
            br.inputs["Mortar Size"].default_value = msize
            br.inputs["Brick Width"].default_value = bw
            br.inputs["Row Height"].default_value = rh
            nt.links.new(vec, br.inputs["Vector"])
            return br

        def grain(col, scale, amount):
            n = self._noise(nt, vec, scale, 8.0)
            dark = self._mix(nt, amount, col, (0.0, 0.0, 0.0))
            return self._mix(nt, self._ramp(nt, n, 0.35, 0.65), col, dark)

        if kind == "lab_tile":
            br = tiles((0.78, 0.79, 0.80), (0.72, 0.74, 0.76), (0.45, 0.46, 0.47), 0.4, 0.4)
            nt.links.new(grain(br.outputs["Color"], 6.0, 0.08), bsdf.inputs["Base Color"])
            bsdf.inputs["Roughness"].default_value = 0.35
        elif kind in ("studio_grey", "wall_studio"):
            nt.links.new(grain((0.42, 0.42, 0.43), 1.5, 0.05), bsdf.inputs["Base Color"])
            bsdf.inputs["Roughness"].default_value = 0.85
        elif kind in ("wood_floor", "gym_floor", "wood_bench"):
            c = {"wood_floor": ((0.42, 0.24, 0.11), (0.50, 0.30, 0.14)),
                 "gym_floor": ((0.78, 0.58, 0.34), (0.74, 0.54, 0.30)),
                 "wood_bench": ((0.62, 0.45, 0.26), (0.58, 0.41, 0.23))}[kind]
            br = tiles(c[0], c[1], tuple(x * 0.6 for x in c[0]), 1.2, 0.14, 0.5, 0.004)
            sv = self._coords(nt, "object", (0.4, 8.0, 1.0))  # grain stretched along x
            n = self._noise(nt, sv, 3.0, 8.0)
            dark = self._mix(nt, 0.18, br.outputs["Color"], (0.0, 0.0, 0.0))
            col = self._mix(nt, self._ramp(nt, n, 0.3, 0.7), br.outputs["Color"], dark)
            if kind == "gym_floor":  # painted court lines parallel to x behind the action
                sep = nt.nodes.new("ShaderNodeSeparateXYZ")
                nt.links.new(vec, sep.inputs[0])
                acc = None
                for yl, w in ((1.2, 0.05), (2.6, 0.05)):
                    sub = nt.nodes.new("ShaderNodeMath")
                    sub.operation = "SUBTRACT"
                    nt.links.new(sep.outputs["Y"], sub.inputs[0])
                    sub.inputs[1].default_value = yl
                    ab = nt.nodes.new("ShaderNodeMath")
                    ab.operation = "ABSOLUTE"
                    nt.links.new(sub.outputs[0], ab.inputs[0])
                    lt = nt.nodes.new("ShaderNodeMath")
                    lt.operation = "LESS_THAN"
                    nt.links.new(ab.outputs[0], lt.inputs[0])
                    lt.inputs[1].default_value = w
                    acc = lt.outputs[0] if acc is None else acc
                    if acc is not lt.outputs[0]:
                        mx = nt.nodes.new("ShaderNodeMath")
                        mx.operation = "MAXIMUM"
                        nt.links.new(acc, mx.inputs[0])
                        nt.links.new(lt.outputs[0], mx.inputs[1])
                        acc = mx.outputs[0]
                col = self._mix(nt, acc, col, (0.70, 0.08, 0.06))
            nt.links.new(col, bsdf.inputs["Base Color"])
            bsdf.inputs["Roughness"].default_value = 0.3 if kind == "gym_floor" else 0.45
        elif kind == "concrete":
            n = self._noise(nt, vec, 0.8, 6.0)
            col = self._mix(nt, self._ramp(nt, n, 0.3, 0.7), (0.52, 0.51, 0.49), (0.40, 0.39, 0.37))
            nt.links.new(col, bsdf.inputs["Base Color"])
            self._bump(nt, bsdf, self._noise(nt, vec, 25.0, 3.0), 0.1, 0.01)
            bsdf.inputs["Roughness"].default_value = 0.8
        elif kind == "grass":
            n = self._noise(nt, vec, 2.0, 8.0)
            col = self._mix(nt, self._ramp(nt, n, 0.3, 0.7), (0.10, 0.32, 0.05), (0.18, 0.40, 0.07))
            nt.links.new(col, bsdf.inputs["Base Color"])
            self._bump(nt, bsdf, self._noise(nt, vec, 60.0, 2.0), 0.4, 0.02)
            bsdf.inputs["Roughness"].default_value = 0.9
        elif kind == "asphalt":
            n = self._noise(nt, vec, 30.0, 4.0)
            col = self._mix(nt, self._ramp(nt, n, 0.3, 0.7), (0.10, 0.10, 0.11), (0.16, 0.16, 0.17))
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(vec, sep.inputs[0])
            sub = nt.nodes.new("ShaderNodeMath")
            sub.operation = "SUBTRACT"
            nt.links.new(sep.outputs["Y"], sub.inputs[0])
            sub.inputs[1].default_value = 1.5
            ab = nt.nodes.new("ShaderNodeMath")
            ab.operation = "ABSOLUTE"
            nt.links.new(sub.outputs[0], ab.inputs[0])
            lt = nt.nodes.new("ShaderNodeMath")
            lt.operation = "LESS_THAN"
            nt.links.new(ab.outputs[0], lt.inputs[0])
            lt.inputs[1].default_value = 0.05
            col = self._mix(nt, lt.outputs[0], col, (0.85, 0.85, 0.82))
            nt.links.new(col, bsdf.inputs["Base Color"])
            self._bump(nt, bsdf, self._noise(nt, vec, 80.0, 2.0), 0.3, 0.01)
            bsdf.inputs["Roughness"].default_value = 0.85
        elif kind in ("regolith", "rock"):
            n = self._noise(nt, vec, 0.6 if kind == "regolith" else 3.0, 8.0)
            col = self._mix(nt, self._ramp(nt, n, 0.3, 0.7), (0.36, 0.27, 0.20), (0.26, 0.20, 0.15))
            nt.links.new(col, bsdf.inputs["Base Color"])
            self._bump(nt, bsdf, self._noise(nt, vec, 12.0, 6.0), 0.4, 0.03)
            bsdf.inputs["Roughness"].default_value = 0.95
        elif kind == "sand":
            n = self._noise(nt, vec, 4.0, 6.0)
            col = self._mix(nt, self._ramp(nt, n, 0.3, 0.7), (0.78, 0.66, 0.46), (0.70, 0.57, 0.38))
            nt.links.new(col, bsdf.inputs["Base Color"])
            self._bump(nt, bsdf, self._noise(nt, vec, 40.0, 4.0), 0.5, 0.01)
            bsdf.inputs["Roughness"].default_value = 0.95
        elif kind == "wall_corrugated":
            wave = nt.nodes.new("ShaderNodeTexWave")
            wave.inputs["Scale"].default_value = 6.0
            nt.links.new(vec, wave.inputs["Vector"])
            bsdf.inputs["Base Color"].default_value = _rgb((0.50, 0.53, 0.55))
            bsdf.inputs["Metallic"].default_value = 0.5
            bsdf.inputs["Roughness"].default_value = 0.5
            self._bump(nt, bsdf, wave.outputs["Fac"], 0.5, 0.03)
        elif kind == "wall_pegboard":
            br = tiles((0.60, 0.45, 0.28), (0.58, 0.43, 0.27), (0.15, 0.11, 0.07), 0.025, 0.025, 0.0, 0.004)
            nt.links.new(br.outputs["Color"], bsdf.inputs["Base Color"])
        else:  # plain painted walls / props: kind = "flat:<r>,<g>,<b>[,rough]"
            if kind.startswith("wall_"):
                c = {"wall_lab": (0.80, 0.81, 0.80), "wall_living": (0.55, 0.60, 0.62),
                     "wall_gym": (0.82, 0.78, 0.66)}.get(kind, (0.7, 0.7, 0.7))
                nt.links.new(grain(c, 2.0, 0.04), bsdf.inputs["Base Color"])
                bsdf.inputs["Roughness"].default_value = 0.8
            else:
                vals = [float(x) for x in kind.split(":")[1].split(",")]
                bsdf.inputs["Base Color"].default_value = _rgb(tuple(vals[:3]))
                bsdf.inputs["Roughness"].default_value = vals[3] if len(vals) > 3 else 0.6
                if len(vals) > 4:
                    bsdf.inputs["Metallic"].default_value = vals[4]
        self.mats[name] = m
        return m

    # ---------------------------------------------------------------- geometry
    def mesh_obj(self, name, kind, loc, dims, mat, rot=(0, 0, 0), smooth=False):
        import bmesh
        bm = bmesh.new()
        if kind == "box":
            bmesh.ops.create_cube(bm, size=1.0)
        elif kind == "cyl":
            bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=0.5, radius2=0.5, depth=1.0)
        elif kind == "cone":
            bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=0.5, radius2=0.0, depth=1.0)
        elif kind == "sphere":
            bmesh.ops.create_uvsphere(bm, u_segments=96, v_segments=48, radius=0.5)
        elif kind == "ico":
            bmesh.ops.create_icosphere(bm, subdivisions=3, radius=0.5)
        elif kind == "plane":
            vs = [bm.verts.new(v) for v in ((-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0))]
            bm.faces.new(vs)
        me = self.D.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        if smooth:
            for p in me.polygons:
                p.use_smooth = True
        ob = self.D.objects.new(name, me)
        self.bpy.context.scene.collection.objects.link(ob)
        # bake scale into the mesh so object coordinates are world metres for procedural textures
        me.transform(_scale_mat(dims))
        ob.location = loc
        ob.rotation_euler = rot
        if mat is not None:
            me.materials.append(mat)
        return ob


def _scale_mat(dims):
    from mathutils import Matrix
    return Matrix.Diagonal((dims[0], dims[1], dims[2], 1.0))


def _set_camera(B, cam):
    from mathutils import Matrix
    pos = np.asarray(cam["pos"], float)
    fwd, right, up = basis(pos, cam["look_at"])
    cd = B.D.cameras.new("cam")
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36.0
    cd.angle = math.radians(cam["fov_deg"])
    cd.shift_x = cd.shift_y = 0.0
    cd.clip_start = 0.02
    cd.clip_end = 1e5
    ob = B.D.objects.new("cam", cd)
    B.bpy.context.scene.collection.objects.link(ob)
    m = Matrix(((right[0], up[0], -fwd[0], pos[0]), (right[1], up[1], -fwd[1], pos[1]),
                (right[2], up[2], -fwd[2], pos[2]), (0, 0, 0, 1)))
    ob.matrix_world = m
    B.bpy.context.scene.camera = ob
    return ob


def _keyframe(ob, frame, loc=None, rot_quat=None, scale=None):
    if loc is not None:
        ob.location = loc
        ob.keyframe_insert("location", frame=frame)
    if rot_quat is not None:
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = rot_quat
        ob.keyframe_insert("rotation_quaternion", frame=frame)
    if scale is not None:
        ob.scale = scale
        ob.keyframe_insert("scale", frame=frame)


def _constant_interp(ob):
    ad = ob.animation_data
    if ad and ad.action:
        fcs = getattr(ad.action, "fcurves", None)
        if fcs is None:  # layered actions (4.4+)
            fcs = [fc for layer in ad.action.layers for strip in layer.strips
                   for bag in strip.channelbags for fc in bag.fcurves]
        for fc in fcs:
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"


def build_scene(B, scene, states, frames=FRAMES):
    from mathutils import Vector
    env = env_id(scene.get("world", {}))
    ground = ground_kind(scene.get("world", {}), env)
    sc = B.bpy.context.scene
    sc.frame_start, sc.frame_end = 0, frames - 1
    _set_camera(B, scene["camera"])
    info = build_environment(B, scene, states, env, ground)
    objs = scene["objects"]
    ids = [o["id"] for o in objs if not o.get("static") and o["id"] in states]
    obmap = {}
    for o in objs:
        sz = o["size"]
        dyn = o["id"] in ids
        mat = B.object_material(o.get("appearance", ""), ball=(o["shape"] == "sphere"), color=o.get("color"))
        if o["shape"] == "sphere":
            dims, kind = (2 * sz["radius"],) * 3, "sphere"
        elif o["shape"] == "box":
            dims, kind = (sz["x"], sz["y"], sz["z"]), "box"
        else:
            dims, kind = (2 * sz["radius"], 2 * sz["radius"], sz["height"]), "cyl"
        ob = B.mesh_obj("o_" + o["id"], kind, tuple(o["init"]["pos"]), (1, 1, 1), mat,
                        rot=tuple(init_euler(o.get("init"))), smooth=(kind != "box"))
        # unit-scaled object coordinates for ball textures: mesh in units of radius, object scaled
        if kind == "sphere":
            ob.data.transform(_scale_mat((2.0, 2.0, 2.0)))  # radius 1 mesh
            ob.scale = (sz["radius"],) * 3
        else:
            ob.data.transform(_scale_mat(dims))
        ob.pass_index = ids.index(o["id"]) + 1 if dyn else 0
        obmap[o["id"]] = ob
        if dyn:
            for f, pos in enumerate(states[o["id"]]["pos"]):
                _keyframe(ob, f, loc=tuple(pos))
            _constant_interp(ob)
    # pendulum rods + hinge
    for k in scene.get("constraints", []):
        if k.get("type") != "pendulum" or k["object"] not in states:
            continue
        piv = Vector(k["pivot"])
        o = next(x for x in objs if x["id"] == k["object"])
        rr = max(0.004, 0.08 * o["size"].get("radius", 0.05))
        if "rod_mass" in k:     # EXP-026 (e): a massive uniform rod looks like one -- a steel rod (7850 kg/m^3) of that
            L = (Vector(o["init"]["pos"]) - piv).length           # mass and length, clipped to [8 mm, 0.6 x bob radius]
            rr = min(max(math.sqrt(float(k["rod_mass"]) / (7850.0 * math.pi * L)), 0.008),
                     max(0.008, 0.6 * o["size"].get("radius", 0.05)))
        rod_mat = B.surface("rod", "flat:0.6,0.6,0.62,0.25,1.0")
        rod = B.mesh_obj("rod_" + k["object"], "cyl", tuple(piv), (2 * rr, 2 * rr, 1.0), rod_mat, smooth=True)
        rod.data.transform(_translate_z(-0.5))  # rod spans local z in [-1, 0]: origin at the pivot
        B.mesh_obj("hinge_" + k["object"], "cyl", tuple(piv), (0.03, 0.03, 0.06), rod_mat, rot=(math.pi / 2, 0, 0),
                   smooth=True)
        for f, pos in enumerate(states[k["object"]]["pos"]):
            d = Vector(pos) - piv
            q = (-d).to_track_quat("Z", "Y")
            _keyframe(rod, f, loc=tuple(piv), rot_quat=q, scale=(1, 1, d.length))
        _constant_interp(rod)
    # sand patch where a projectile comes to rest (prompt mentions sand)
    if "sand" in (scene.get("prompt", "") + str(scene.get("world", {}).get("ground", {}).get("material", ""))).lower() \
            and ids and ground != "sand":
        last = np.asarray(states[ids[0]]["pos"][-1], float)
        r = next(x for x in objs if x["id"] == ids[0])["size"].get("radius", 0.1)
        rs = max(0.6, 6 * r)
        B.mesh_obj("sand", "cyl", (last[0], last[1], 0.002), (2.4 * rs, 1.6 * rs, 0.004), B.surface("sand", "sand"),
                   smooth=True)
    info.update({"env": env, "ground": ground, "ids": ids})
    return info


def _translate_z(dz):
    from mathutils import Matrix
    return Matrix.Translation((0, 0, dz))


# ================================================================================================ rendering
def _clear(bpy):
    D = bpy.data
    for coll in (D.objects, D.meshes, D.materials, D.lights, D.cameras, D.worlds, D.images, D.node_groups, D.actions):
        if len(coll):
            D.batch_remove(list(coll))


def setup_device(bpy, device, threads):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    used = "CPU"
    if device == "gpu":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for t in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = t
            except TypeError:
                continue
            prefs.refresh_devices()
            gpus = [d for d in prefs.devices if d.type == t]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == t
                sc.cycles.device = "GPU"
                used = f"{t}:{','.join(d.name for d in gpus)}"
                break
        else:
            raise RuntimeError("no Cycles GPU device available (use --device cpu)")
    else:
        sc.cycles.device = "CPU"
    sc.render.threads_mode = "FIXED"
    sc.render.threads = threads
    return used


def _render_settings(bpy, mode, samples, gpu, seed=0, fps=FPS, width=WIDTH, height=HEIGHT):
    sc = bpy.context.scene
    r, c = sc.render, sc.cycles
    r.resolution_x, r.resolution_y, r.resolution_percentage = width, height, 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1.0
    r.fps, r.fps_base = fps, 1.0
    r.use_motion_blur = False
    r.use_persistent_data = True
    r.film_transparent = False
    sc.view_settings.view_transform = VIEW_TRANSFORM
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    sc.display_settings.display_device = "sRGB"
    vl = sc.view_layers[0]
    c.seed = seed
    c.use_animated_seed = False
    if mode == "beauty":
        c.samples = samples
        c.use_adaptive_sampling = True
        c.adaptive_threshold = 0.02
        c.use_denoising = True
        c.denoiser = "OPENIMAGEDENOISE"
        c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        try:
            c.denoising_use_gpu = gpu
        except AttributeError:
            pass
        c.filter_width = 1.5
        c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 8, 3, 4
        c.transmission_bounces, c.transparent_max_bounces = 8, 8
        c.sample_clamp_indirect = 5.0
        c.blur_glossy = 1.0
        c.caustics_reflective = c.caustics_refractive = False
        vl.use_pass_z = vl.use_pass_object_index = False
        sc.use_nodes = False
        r.image_settings.file_format = "PNG"
        r.image_settings.color_mode = "RGB"
        r.image_settings.color_depth = "8"
        r.image_settings.compression = 15
    else:  # data pass: point-sampled camera-space depth + object index
        c.samples = 1
        c.use_adaptive_sampling = False
        c.use_denoising = False
        c.filter_width = 0.01
        c.max_bounces = 0
        vl.use_pass_z = vl.use_pass_object_index = True
        sc.use_nodes = True
        nt = sc.node_tree
        nt.nodes.clear()
        rl = nt.nodes.new("CompositorNodeRLayers")
        cc = nt.nodes.new("CompositorNodeCombineColor")
        cc.mode = "RGB"
        comp = nt.nodes.new("CompositorNodeComposite")
        nt.links.new(rl.outputs["Depth"], cc.inputs[0])
        nt.links.new(rl.outputs["IndexOB"], cc.inputs[1])
        nt.links.new(cc.outputs[0], comp.inputs["Image"])
        r.image_settings.file_format = "OPEN_EXR"
        r.image_settings.color_mode = "RGB"
        r.image_settings.color_depth = "32"
        r.image_settings.exr_codec = "NONE"


class _Quiet:
    """redirect fd 1/2 (Cycles progress spam) to a log file."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        sys.stdout.flush()
        sys.stderr.flush()
        self.fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        self.saved = os.dup(1), os.dup(2)
        os.dup2(self.fd, 1)
        os.dup2(self.fd, 2)

    def __exit__(self, *a):
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self.saved[0], 1)
        os.dup2(self.saved[1], 2)
        os.close(self.fd)
        os.close(self.saved[0])
        os.close(self.saved[1])


def render_task(scene, states, out_dir, stem, device="gpu", samples=None, threads=32, tmp_root=None, log=None, seed=0,
                fps=FPS, width=WIDTH, height=HEIGHT, frames=None):
    """fps / width / height / frames default to consts (16 fps, 832x480, 81 frames, exactly as before); the EXP-009
    truth check passes frames = the length of its simulated states."""
    import bpy
    nf = FRAMES if frames is None else int(frames)
    t_all = time.time()
    os.makedirs(out_dir, exist_ok=True)
    samples = samples or SAMPLES[device]
    _clear(bpy)
    used = setup_device(bpy, device, threads)
    B = Builder(bpy)
    t0 = time.time()
    info = build_scene(B, scene, states, nf)
    t_build = time.time() - t0
    ids = info["ids"]
    tmp = tempfile.mkdtemp(prefix=f"rb_{stem}_", dir=tmp_root or "/tmp")
    log = log or os.path.join(tmp, "blender.log")
    sc = bpy.context.scene
    timings = {"build_s": round(t_build, 2)}
    try:
        for mode in ("beauty", "data"):
            _render_settings(bpy, mode, samples, device == "gpu", seed, fps, width, height)
            sc.render.filepath = os.path.join(tmp, mode + "_")
            t0 = time.time()
            with _Quiet(log):
                bpy.ops.render.render(animation=True)
            timings[f"{mode}_s"] = round(time.time() - t0, 2)
        t0 = time.time()
        rgb = np.stack([cv2.cvtColor(cv2.imread(os.path.join(tmp, f"beauty_{f:04d}.png"), cv2.IMREAD_COLOR),
                                     cv2.COLOR_BGR2RGB) for f in range(nf)])
        data = np.stack([cv2.imread(os.path.join(tmp, f"data_{f:04d}.exr"), cv2.IMREAD_UNCHANGED) for f in range(nf)])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    assert rgb.shape == (nf, height, width, 3), rgb.shape
    zbuf = data[..., 2].astype(np.float32)        # cv2 -> BGR: R = depth, G = object index
    mask = np.rint(data[..., 1]).astype(np.uint8)
    cam = scene["camera"]
    tracks = {oid: project(np.asarray(states[oid]["pos"], float), cam, width, height) for oid in ids}
    paths = {k: os.path.join(out_dir, f"{stem}_{k}") for k in ("rgb.mp4", "depth.mp4", "edges.mp4", "traj.mp4",
                                                              "seg.npz", "f0.png", "meta.json")}
    write_mp4(paths["rgb.mp4"], rgb, fps)
    write_mp4(paths["depth.mp4"], [depth_frame(z, info["z_far"]) for z in zbuf], fps)
    write_mp4(paths["edges.mp4"], [edge_frame(x) for x in rgb], fps)
    write_mp4(paths["traj.mp4"], traj_frames(tracks, width, height) if tracks else np.zeros_like(rgb), fps)
    tmpz = paths["seg.npz"] + ".part.npz"
    np.savez_compressed(tmpz, ids=np.array(ids), mask=mask)
    os.replace(tmpz, paths["seg.npz"])
    cv2.imwrite(paths["f0.png"], cv2.cvtColor(rgb[0], cv2.COLOR_RGB2BGR))
    timings["encode_s"] = round(time.time() - t0, 2)
    # depth sanity: Z at the projected centre pixel vs project() z - r (camera-space z convention)
    zchk = {}
    for oid in ids:
        uv, z = tracks[oid]
        r = next(o for o in scene["objects"] if o["id"] == oid)["size"].get("radius", 0)
        dist = np.linalg.norm(np.asarray(states[oid]["pos"], float) - np.asarray(cam["pos"], float), axis=1)
        errs = []
        for f in range(nf):
            i, j = int(uv[f, 1]), int(uv[f, 0])
            if 0 <= i < height and 0 <= j < width and mask[f, i, j] == ids.index(oid) + 1:
                errs.append(abs(float(zbuf[f, i, j]) - z[f] * (1 - r / dist[f])))
        zchk[oid] = round(max(errs), 5) if errs else None
    timings["total_s"] = round(time.time() - t_all, 2)
    meta = {"stem": stem, "renderer": "blender-cycles", "bpy": bpy.app.version_string, "device": used,
            "samples": samples, "denoiser": "OIDN", "view_transform": VIEW_TRANSFORM, "threads": threads,
            "env": info["env"], "ground": info["ground"], "ids": ids,
            "resolution": [width, height], "frames": nf, "fps": fps, "crf": CRF,
            "depth": {"convention": "videox-fun zoe: per-frame (z-p2)/(p85-p2), inverted", "z_far_m": round(info["z_far"], 3)},
            "edges": {"canny": list(CANNY)}, "traj": {"half_box_px": traj_half(width, height)},
            "timings": timings, "code_commit": os.environ.get("SRM_COMMIT", "unknown"),
            "tracks": {oid: {"uv": np.round(tracks[oid][0], 3).tolist(), "z": np.round(tracks[oid][1], 4).tolist()}
                       for oid in ids},
            "projection_check": projection_check(mask, ids, scene, states, width=width, height=height),
            "depth_check_max_abs_err_m": zchk,
            "bytes": {}}
    for k, pth in paths.items():
        if k != "meta.json":
            meta["bytes"][k] = os.path.getsize(pth)
    with open(paths["meta.json"] + ".part", "w") as fh:
        json.dump(meta, fh)
    os.replace(paths["meta.json"] + ".part", paths["meta.json"])
    return meta


# ================================================================================================ contact sheet
def read_mp4(path):
    import imageio_ffmpeg
    rd = imageio_ffmpeg.read_frames(path)
    m = next(rd)
    w, h = m["size"]
    return np.stack([np.frombuffer(b, np.uint8).reshape(h, w, 3) for b in rd])


def contact_sheet(out_dir, stem, path, frames=(0, 20, 40, 60, 80), scale=0.4):
    rgb = read_mp4(os.path.join(out_dir, f"{stem}_rgb.mp4"))
    dep = read_mp4(os.path.join(out_dir, f"{stem}_depth.mp4"))
    edg = read_mp4(os.path.join(out_dir, f"{stem}_edges.mp4"))
    trj = read_mp4(os.path.join(out_dir, f"{stem}_traj.mp4"))
    seg = np.load(os.path.join(out_dir, f"{stem}_seg.npz"))["mask"]
    rows = [np.concatenate([rgb[f] for f in frames], 1)]
    mid = frames[len(frames) // 2]
    ov = rgb[mid].copy()
    ov[seg[mid] > 0] = (0.5 * ov[seg[mid] > 0] + [0, 127, 0]).astype(np.uint8)
    rows.append(np.concatenate([dep[mid], edg[mid], np.maximum(trj[mid], (0.3 * rgb[mid]).astype(np.uint8)), ov,
                                np.max(trj, 0)], 1))
    sheet = np.concatenate(rows, 0)
    sheet = cv2.resize(sheet, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.putText(sheet, stem, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.imwrite(path, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


# ================================================================================================ CLI
def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=os.path.dirname(__file__),
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return os.environ.get("SRM_COMMIT", "unknown")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="text file: one hidden task json path per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--sheet", action="store_true", help="also write <stem>_sheet.png")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="Cycles sampling seed (EXP-006 QC re-render; default 0 as before)")
    ap.add_argument("--fps", type=int, default=FPS, help="EXP-009 truth check only (default 16)")
    ap.add_argument("--frames", type=int, default=FRAMES, help="EXP-009 truth check only (default 81)")
    ap.add_argument("--width", type=int, default=WIDTH, help="EXP-009 truth check only (default 832)")
    ap.add_argument("--height", type=int, default=HEIGHT, help="EXP-009 truth check only (default 480)")
    a = ap.parse_args(argv)
    default_fmt = (a.fps, a.frames, a.width, a.height) == (FPS, FRAMES, WIDTH, HEIGHT)
    from .sim import simulate
    os.environ.setdefault("SRM_COMMIT", _git_commit())
    i, n = map(int, a.shard.split("/"))
    paths = [ln.strip() for ln in open(a.tasks) if ln.strip()][i::n]
    os.makedirs(a.out, exist_ok=True)
    tlog = os.path.join(a.out, f"timing_{i}of{n}.jsonl")
    for pth in paths:
        task = json.load(open(pth))
        stem = task.get("task_id") or os.path.splitext(os.path.basename(pth))[0]
        if not a.force and os.path.exists(os.path.join(a.out, f"{stem}_meta.json")):
            continue
        sim = (simulate(task["scene"], task.get("phenomenon")) if default_fmt
               else simulate(task["scene"], task.get("phenomenon"), fps=a.fps, frames=a.frames))
        if not sim["ok"]:
            print(f"{stem}: sim failed {sim['errors']}", flush=True)
            continue
        fmt = {} if default_fmt else {"fps": a.fps, "width": a.width, "height": a.height, "frames": a.frames}
        meta = render_task(task["scene"], sim["states"], a.out, stem, a.device, a.samples, a.threads,
                           log=os.path.join(a.out, f"blender_{i}of{n}.log"), seed=a.seed, **fmt)
        if a.sheet:
            contact_sheet(a.out, stem, os.path.join(a.out, f"{stem}_sheet.png"))
        rec = {"stem": stem, "device": meta["device"], **meta["timings"],
               "proj": {k: v.get("max_err_vs_project_px") for k, v in meta["projection_check"].items()},
               "sil": {k: v.get("max_err_vs_silhouette_px") for k, v in meta["projection_check"].items()},
               "zchk": meta["depth_check_max_abs_err_m"]}
        with open(tlog, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
