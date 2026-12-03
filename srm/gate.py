"""T-gate (PLAN §1.5): frozen Qwen3-VL-8B-Instruct, temperature 0. Input is ONLY the video (16 uniformly sampled
frames) and the task's object list text; three fixed questions; no agent reasoning or program is ever passed.

Batch CLI: python -m srm.gate --items items.jsonl --out gate_<k>.jsonl [--gpu_mem 0.35]
  items.jsonl: {"video_id", "path", "task": <visible task json path>[, "fps": 24]}; resumable.
Frame rate (EXP-009, D-093/D-094): without fps (the default) the 16 frames are np.linspace(0, T - 1, 16) over the clip's
own T frames (uniform in time for any constant rate; output unchanged). With fps (--fps or an item's "fps") the 16
sample times are np.linspace(0, t_end, 16) seconds, t_end = min((T - 1) / fps, (FRAMES - 1) / FPS) = the 5.0 s window a
16 fps / 81-frame clip spans, and the frame shown at each time is round(t * fps); records then carry "fps".
"""
import argparse
import json
import os
import re

import numpy as np

from .consts import FPS, FRAMES

GATE_VERSION = "g0.1"
MODEL = "/tmp/models/Qwen3-VL-8B-Instruct"
N_FRAMES = 16
QUESTIONS = [
    ("persist", "Is every listed object present throughout the video, without vanishing or popping into existence?"),
    ("no_duplicate", "Is it true that no listed object is duplicated or splits into several copies?"),
    ("no_morph", "Is it true that no listed object turns into a different shape or a different object?"),
]


def sample_index(T, n=N_FRAMES, fps=None):
    """frame indices the gate shows for a T-frame clip (see the module docstring)."""
    if fps is None:
        return np.linspace(0, T - 1, n).round().astype(int)
    t_end = min((T - 1) / fps, (FRAMES - 1) / FPS)
    return np.minimum(np.round(np.linspace(0.0, t_end, n) * fps), T - 1).astype(int)


def sample_frames(path, n=N_FRAMES, fps=None):
    import imageio.v3 as iio
    v = np.asarray(iio.imread(path, plugin="pyav"))[..., :3]
    if fps is None:
        idx = np.linspace(0, len(v) - 1, n).round().astype(int)
    else:
        idx = sample_index(len(v), n, fps)
    return [v[i] for i in idx]


def object_text(task):
    return "; ".join(f"{o['id']}: {o['query']} ({o['diameter_m']} m across)" for o in task["objects"])


def prompt_text(task):
    qs = "\n".join(f"{i + 1}. {q}" for i, (_, q) in enumerate(QUESTIONS))
    return (f"These are {N_FRAMES} frames sampled uniformly in time from a short video.\n"
            f"Objects that should appear: {object_text(task)}.\n"
            f"Answer each question with yes or no.\n{qs}\n"
            'Reply with JSON only, e.g. {"1": "yes", "2": "yes", "3": "no"}.')


def parse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    ans = {}
    if m:
        try:
            d = json.loads(m.group(0))
            ans = {str(k): str(v).strip().lower() for k, v in d.items()}
        except json.JSONDecodeError:
            pass
    out = {}
    for i, (key, _) in enumerate(QUESTIONS):
        a = ans.get(str(i + 1), "")
        out[key] = a.startswith("y") if a else None
    out["pass"] = all(out[k] is True for k, _ in QUESTIONS)     # unparseable answer -> fail (conservative)
    return out


class Gate:
    def __init__(self, model=MODEL, gpu_mem=0.35):
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=model, gpu_memory_utilization=gpu_mem, max_model_len=16384,
                       limit_mm_per_prompt={"image": N_FRAMES}, seed=0)
        self.sp = SamplingParams(temperature=0.0, max_tokens=64)

    def run(self, items):
        from PIL import Image
        reqs = []
        for it in items:
            task = it["task_obj"]
            fps = it.get("fps")
            frames = [Image.fromarray(f) for f in (sample_frames(it["path"]) if fps is None
                                                    else sample_frames(it["path"], fps=fps))]
            content = [{"type": "image_pil", "image_pil": f} for f in frames] + [{"type": "text", "text": prompt_text(task)}]
            reqs.append([{"role": "user", "content": content}])
        outs = self.llm.chat(reqs, self.sp, use_tqdm=False)
        res = []
        for it, o in zip(items, outs):
            txt = o.outputs[0].text
            r = {"video_id": it["video_id"], "gate_version": GATE_VERSION, **parse(txt), "raw": txt[:200]}
            if it.get("fps") is not None:
                r["fps"] = it["fps"]
            res.append(r)
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--gpu_mem", type=float, default=0.35)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--fps", type=float, default=None,
                    help="clip frame rate for items without their own 'fps' (default: none = sample over the whole clip)")
    a = ap.parse_args()
    k, n = map(int, a.shard.split("/"))
    items = [json.loads(l) for i, l in enumerate(open(a.items)) if l.strip() and i % n == k]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["video_id"] for l in open(a.out) if l.strip()}
    items = [it for it in items if it["video_id"] not in done]
    for it in items:
        it["task_obj"] = json.load(open(it["task"]))
        if it.get("fps") is None and a.fps is not None:
            it["fps"] = a.fps
    g = Gate(model=a.model, gpu_mem=a.gpu_mem)
    with open(a.out, "a") as f:
        for b in range(0, len(items), a.batch):
            for r in g.run(items[b:b + a.batch]):
                f.write(json.dumps(r) + "\n")
            f.flush()
    print("GATE_DONE", flush=True)


if __name__ == "__main__":
    main()
