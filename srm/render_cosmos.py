"""Cosmos-Transfer2.5-2B backend of the render role (EXP-050, D-214). Client side, system python: one T-render job = one file in the job dir
of the resident server (tools/exp050/cosmos_serve.py, venv /tmp/ct25/.venv, model + guardrails loaded once per GPU); the result is waited for.
Fixed by the spec and the same for every job: depth control only (control_video = the depth asset of the scene), control weight 1.0, resolution
"720" with keep_input_resolution (832x480x81 @ 16 fps as the Wan clips), 35 steps, guidance 3, default negative prompt, guardrails ON.
The job's steps / guidance / strength / step_window of the Wan shell are ignored; unsupported controls are refused (BadJob) by the caller.
Outcome of the server: saved -> mp4 in out_dir; blocked_text / blocked_video -> no mp4 (guardrail refusal, never disabled); error -> infra."""
import json
import os
import shutil
import time

FIXED = {"resolution": "720", "keep_input_resolution": True, "num_steps": 35, "guidance": 3}
CFG_PATH = os.environ.get("SRM_COSMOS_CFG", "/tmp/srm/cosmos_controls.json")


def controls_cfg():
    """EXP-070: the control set of this node's Cosmos servers ({"controls": ["depth", "vis"], "weights": {...}}); no file = depth only, weight 1.0 (EXP-050 / 047f behaviour, unchanged)."""
    if os.path.exists(CFG_PATH):
        c = json.load(open(CFG_PATH))
        return {"controls": list(c["controls"]), "weights": dict(c.get("weights") or {})}
    return {"controls": ["depth"], "weights": {"depth": 1.0}}


def render_one(srv_dir, j, out_dir, timeout=3600, poll=1.0):
    name = j["job_id"]
    os.makedirs(f"{srv_dir}/jobs", exist_ok=True)
    os.makedirs(f"{srv_dir}/done", exist_ok=True)
    for stale in (f"{srv_dir}/done/{name}.json",):
        if os.path.exists(stale):
            os.remove(stale)
    spec = {"name": name, "prompt": j["prompt"], "control_path": j["control_video"], "seed": int(j["seed"]), **FIXED, **{k: j[k] for k in ("rgb_video", "seg_video") if j.get(k)}}
    t0 = time.time()
    tmp = f"{srv_dir}/jobs/.{name}.tmp"
    with open(tmp, "w") as f:
        json.dump(spec, f)
    os.replace(tmp, f"{srv_dir}/jobs/{name}.json")
    res = None
    while time.time() - t0 < timeout:
        p = f"{srv_dir}/done/{name}.json"
        if os.path.exists(p):
            res = json.load(open(p))
            break
        time.sleep(poll)
    if res is None:
        raise RuntimeError(f"cosmos server did not answer job {name} in {timeout}s")
    sec = time.time() - t0
    rec = {"job_id": name, "steps": FIXED["num_steps"], "sec": round(sec, 1), "gpu_s": round(res.get("gen_s", sec), 1), "control_cfg_2x": False,
           "model": "Cosmos-Transfer2.5-2B", "resolution": FIXED["resolution"], "guardrails": True, "outcome": res["outcome"],
           "channel": "+".join(controls_cfg()["controls"]), "strength": 1.0, "ctrl_K": None, "segment": None, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if res["outcome"] == "saved":
        os.makedirs(out_dir, exist_ok=True)
        dst = os.path.join(out_dir, name + ".mp4")
        shutil.copyfile(res["mp4"], dst + ".part.mp4")
        os.replace(dst + ".part.mp4", dst)
        rec["size"] = res.get("size")
        for x in res.get("extras", []):      # control copy, prompt txt, args json written next to the clip
            try:
                os.remove(x)
            except OSError:
                pass
        os.remove(res["mp4"])
    return rec, res
