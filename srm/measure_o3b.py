"""m-o3-v2 (EXP-096b): m-o3-v1 (srm/measure_o3.py, unchanged) with the tracked ball-centre trajectory refined by srm/centre_refine.py before the fits.
Everything else (OWLv2 detection, CoTracker3 tracking, roles, ruler, o3_quant fits) is the v1 code path; the refinement sees only the video, the tracked centres and the
ruler diameter. Output records are the v1 schema with measure_version m-o3-v2 and raw.tracks = refined tracks (raw.tracks_v1 = the tracker's own).
CLI: python -m srm.measure_o3b --cfg srm/m-o3-v2.json --items items.jsonl --out out.jsonl [--shard i/n]
     --refit-video: items are earlier v1 output records with "raw" and "path" (video): refine from the stored tracks, no GPU (dev / calibration work)."""
import argparse
import json
import os
import time

import numpy as np

from . import measure_o3 as M
from . import o3_quant as Q
from .centre_refine import refine_track

M.VERSION = "m-o3-v2"


def refine_raw(raw, frames):
    """raw (v1 measure_raw output) -> raw with refined tracks."""
    if "error" in raw or "tracks" not in raw:
        return raw
    P = M.CFG.get("refine") or {}
    out = dict(raw); out["tracks_v1"] = raw["tracks"]; tr = []
    for i, t in enumerate(raw["tracks"]):
        bx = raw["ruler_boxes"][i]
        if len(bx) >= 3:
            d = float(np.median([(w + h) / 2 for _, w, h in bx])) * M.CFG["ruler_gain"] - M.CFG.get("ruler_off_px", 0.0)
            t = np.round(refine_track(frames, t, d, P), 3).tolist() if d > 0 else t
        tr.append(t)
    out["tracks"] = tr; out["refine"] = P
    return out


class O3bMeasurer(M.O3Measurer):
    def measure_raw(self, frames, task, fps=M.FPS):
        return refine_raw(super().measure_raw(frames, task, fps=fps), frames)


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True); ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--refit-video", action="store_true")
    a = ap.parse_args(argv)
    M.load_cfg(a.cfg if os.path.isabs(a.cfg) or os.path.exists(a.cfg) else os.path.join(os.path.dirname(os.path.dirname(__file__)), a.cfg))
    i, n = map(int, a.shard.split("/"))
    items = [json.loads(x) for x in open(a.items) if x.strip()][i::n]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(x)["video_id"] for x in open(a.out) if x.strip()}
    m = None if a.refit_video else O3bMeasurer()
    with open(a.out, "a") as fo:
        for it in items:
            if it["video_id"] in done:
                continue
            t0 = time.time()
            if a.refit_video:
                task = it["task"]; fps = it.get("fps") or M.FPS
                raw = refine_raw(it["raw"], M.read_video(it["path"]))
            else:
                task = M._visible(it["task"]); fps = it.get("fps") or M.FPS
                try:
                    frames = M.read_video(it["path"]); raw = m.measure_raw(frames, task, fps=fps)
                except Exception as e:      # noqa: BLE001 -- one bad clip must not stop the shard; recorded as unmeasurable
                    raw = {"error": f"exception: {type(e).__name__}: {str(e)[:200]}"}
            rec = M.from_raw(raw, task, fps=fps)
            rec.update(video_id=it["video_id"], task=task, raw=raw, wall_s=round(time.time() - t0, 1), commit=os.environ.get("SRM_COMMIT"))
            fo.write(json.dumps(rec) + "\n"); fo.flush()


if __name__ == "__main__":
    main()
