"""Renderer <-> camera.project() agreement (PLAN §1.2; render_blender).

Unit part (anywhere): the analytic sphere-silhouette centre reduces to project() on the optical axis and its offset
from project() is radial and O((r/z)^2).
Render part (on a node, after rendering): for every rendered task, the Cycles IndexOB mask centroid (+0.5 px pixel
centre) must match project(sim centre) within 1 px, and the exact silhouette centre within 0.25 px.
  python3 -m tests.test_render_projection --tasks list.txt --renders OUT_DIR
"""
import argparse
import json
import os
import sys

import numpy as np

try:
    import cv2  # noqa: F401  (render_blender needs it; absent on the control machine)
except ImportError:
    import pytest
    pytest.skip("cv2 not installed (run on a node)", allow_module_level=True)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from srm.camera import project  # noqa: E402
from srm.render_blender import projection_check, sphere_silhouette_centre  # noqa: E402

CAM = {"pos": [0.0, -3.0, 1.0], "look_at": [0.0, 0.0, 1.0], "fov_deg": 40.0}


def test_silhouette_on_axis():
    c = np.array([[0.0, 0.0, 1.0]])
    np.testing.assert_allclose(sphere_silhouette_centre(c, 0.2, CAM), project(c, CAM)[0], atol=1e-9)


def test_silhouette_bias_radial_and_small():
    c = np.array([[1.0, 0.0, 1.6]])
    uv = project(c, CAM)[0][0]
    s = sphere_silhouette_centre(c, 0.1, CAM)[0]
    d, r = s - uv, uv - np.array([416, 240])
    assert np.linalg.norm(d) < 1.0
    assert abs(d[0] * r[1] - d[1] * r[0]) < 1e-6 * np.linalg.norm(r) and d @ r > 0  # outward, radial


def check_renders(tasks, renders, tol_project=1.0, tol_sil=0.25):
    from srm.sim import simulate
    rows, worst, missing = [], {"project": 0.0, "silhouette": 0.0}, []
    for pth in tasks:
        t = json.load(open(pth))
        stem = t["task_id"]
        seg = os.path.join(renders, f"{stem}_seg.npz")
        if not os.path.exists(seg):
            missing.append(stem)
            continue
        z = np.load(seg)
        sim = simulate(t["scene"], t["phenomenon"])
        res = projection_check(z["mask"], [str(x) for x in z["ids"]], t["scene"], sim["states"])
        for oid, r in res.items():
            assert r["frames"] > 0, (stem, oid)
            worst["project"] = max(worst["project"], r["max_err_vs_project_px"])
            worst["silhouette"] = max(worst["silhouette"], r["max_err_vs_silhouette_px"])
            rows.append((stem, oid, r["frames"], r["max_err_vs_project_px"], r["max_err_vs_silhouette_px"]))
    for r in rows:
        print("%-16s %-6s frames=%2d  max|centroid-project|=%.3f px  max|centroid-silhouette|=%.3f px" % r)
    print(f"tasks={len({r[0] for r in rows})} worst: vs project {worst['project']:.3f} px, "
          f"vs exact silhouette centre {worst['silhouette']:.3f} px")
    if missing:
        print(f"SKIPPED (no render found): {len(missing)} of {len(tasks)} tasks: " + " ".join(missing))
    assert rows, "no renders found"
    assert worst["project"] < tol_project and worst["silhouette"] < tol_sil, worst
    return worst, missing


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--renders", required=True)
    a = ap.parse_args()
    test_silhouette_on_axis()
    test_silhouette_bias_radial_and_small()
    tasks = [ln.strip() for ln in open(a.tasks) if ln.strip()]
    _, missing = check_renders(tasks, a.renders)
    if missing:
        print(f"PARTIAL: {len(tasks) - len(missing)} of {len(tasks)} tasks checked OK; "
              f"SKIPPED (no render found): {len(missing)}")
        sys.exit(3)
    print("OK")
