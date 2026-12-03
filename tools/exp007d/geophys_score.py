"""EXP-007d node-side GEOPHYS scoring (exp/queue/EXP-007d.md; DECISIONS D-110, D-113). The GeoPhys code is used
unmodified: github.com/ChristianInterno/GeoPhys @ de81c33 (MIT; <RUNS_ROOT>/third_party/GeoPhys), imported from
PYTHONPATH. CORnet-S / VOneNet (GPL-3.0) are only imported at run time from the third_party copies; none of their code
is in this repo.

Configurations (lower score = more plausible; the selector takes the lowest, ties -> expected; see readout.py):
  gdef       geophys.rate defaults: DINOv3 ViT-L/16 block 18, mean patch token, prep direct; 5 signals (curv, angcons,
             speedcv, accel, prederr) -> percentiles among the task's clips -> mean.
  gens       configs/geophys_physicsiq.json (20 members, 4 encoders, rank fusion within the task), geophys.pick's
             default; per-clip score = the fused score S whose argmin pick() returns.
  gdef_nov3  rate(backbone="dinov2"): DINOv2-large block 12 (READOUT), everything else as gdef (D-113).
  gens_nov3  tools/exp007d/geophys_physicsiq_no_dinov3.json: the 13 non-DINOv3 members, rank fusion (D-113).
How the repo calls are wrapped (`selfcheck` compares against geophys.rate / geophys.pick on real clips):
  gdef*  per clip geophys.score.video_signals(ext, path, layer, "direct"), i.e. what rate() computes per video, cached
         (geophys.score.main's resume pattern); per task geophys.score.percentiles(X, X) and nanmean over the 5 signals
         = rate(task_clips) line by line, with one backbone load instead of one per task.
  gens*  one store per (backbone, prep) over the whole split via geophys.extract.ensure_store (fixed prefix e7d_<split>,
         frozen video list, resumable through done.npy); geophys.members.compute_member per member; per-task matrix
         [tasks, 16] indexed by candidate k; geophys.ensemble.fuse(members, "rank"); all-NaN cells -> inf: pick()'s body
         without its final argmin. gens and gens_nov3 share the dinov2 / cornet / vonenet stores.
Frames: repo load_frames. 81-frame clips -> the first 60 frames (k = 81 // 60 = 1; D-110 note). --frames uniform60 (D-110
sensitivity, report only) replaces load_frames in geophys.backbones / .extract / .score with 60 indices
round(linspace(0, n-1, 60)), with its own store root and signal cache.
Determinism: torch.manual_seed(GEOPHYS_SEED, default 0) right before every backbone construction (VOneNet draws its Gabor
input channels with an unseeded torch.randint at construction). Offline guard: requests.get raises, so VOneNet's
official-checkpoint download fails at once and the repo's ResNet-50 ImageNet fallback is used (what the paper used);
refuses to run if ~/.vonenet/voneresnet50_e70.pth.tar exists.
VOneNet seeds (D-110 addendum 4): VOneNet's vone_block (the only VOneNet layer any configuration reads) is random in two
places: (i) GFB.initialize draws, at construction, which input colour channel each Gabor filter reads (torch.randint, two
draws: quadrature phases q0 / q1); (ii) the "neuronal" noise is drawn anew at every forward pass. ONE integer seed s
controls both, exactly as the seed-0 path always did: the extraction process runs with GEOPHYS_SEED=s, so
torch.manual_seed(s) is called right before VOneNet is built (our seeded get_backbone -> draw (i)) and before every
clip's forward (the repo's extract._forward -> noise (ii); drawn on the GPU there, so its realisation also depends on
the GPU model / torch build). Not part of s: the Gabor parameters (vonenet gabor_seed=0, numpy, fixed) and the ResNet-50
back end (ImageNet weights, never read). Other encoders have no randomness and are extracted once.
  stores   seed 0 keeps today's name <prefix>_vonenet_<prep> (the 10-15 seed-0 stores are reused as they are); seed s >= 1
           is <prefix>_vonenet_<prep>_s<s> (+ e7d_vone_seed.json saying what s controls).
  seeds    --vone_seeds / E7D_VONE_SEEDS ("0-7", "0 1 2", "0,3"); default "0" = the single-seed behaviour of 10-15
           (geophys_node.sh sets 0-7).
  combine  gens*: per seed s the fused score S_s of every clip (VOneNet members from seed s's store, every other member
           shared); the row's score = mean over the seeds of S_s (the "8-seed-averaged version", D-110 addendum 4),
           seed_scores {s: S_s}, tie_key = sum over the seeds of the integer rank sums round(15 S_s) (= today's key for
           one seed). gdef* have no VOneNet member, so their score does not depend on s (vone_seeds null).
  gate     Physics-IQ (split piq, the 3,168 MAGI-1 candidates, store prefix v2v as in check): GeoPhys / GeoPhys+ /
           GeoPhys++ (repo configs; fuse, argmin, mean Physics-IQ of the picks = geophys.verify) for every seed and for
           the averaged version (per clip the float64 mean over seeds of the fused score, then argmin as verify does;
           one seed == that seed); mean / sd (ddof 1) / min
           / max over seeds; verdict on GeoPhys++ (D-110 addendum 4): PASS if the README's 65.51 lies in [min, max] of
           the 8 per-seed values (seeds 0-7) or |averaged - 65.51| <= 1.0. Compared on values rounded to 2 decimals as
           geophys.verify prints them; the verdict on exact values is recorded too. With seed 0 and all 198 scenarios
           the per-seed-0 numbers and picks are cross-checked against the repo's geophys.verify.run.
Clips: EXP-002 <split>/ctl/items.jsonl + <split>/ctl/videos/*.tar (copy from the item's node's tar, latest if several:
tools/exp007c/gemini_select.py stage_videos / mp4_audit.json); t2v = EXP-002 test T2V pool, t2v_test_items.jsonl +
t2v_<P>_videos.tar (videos/<video_id>.mp4). Extracted to the node's $E7D_WORK only; > 5 % missing clips -> stop (spec).
t2vsel = EXP-002 SELECTION T2V pool (100 x 16; sel/t2v/t2v_sel_items.jsonl + t2v_<P>_videos.tar, same layout as t2v):
not in the EXP-007d spec; scored only for the report-only H300 row (geophys_node.sh phase h300, below).
H300 (report only, EXP-003c human-rating clips; not in the EXP-007d spec): GEOPHYS has no single-clip score -- a clip's
score is its row in its own task's 16-candidate batch (gens: rank fusion within the task; gdef: percentiles within the
task). So an H300 clip's score is taken unchanged from the pool it was generated in: <task>__ctl<k> -> scores_sel_<C>
(EXP-002 sel controlled pool, already scored by phase sel), <task>__t2v<k> (conditions t2v and picked) ->
scores_t2vsel_<C> (phase h300 scores the whole sel T2V pool). The 20 QC clips (Blender truth renders, t2v_cal clips) have
no 16-candidate pool: score null, no_pool true (they are outside the 280 analysis clips anyway).
Subcommands:
  plan      --split S                     resolve every clip to an archive member, no extraction (CPU, any machine)
  stage     --split S                     extract to $E7D_WORK/videos/<split>/<task>/<video_id>.mp4 + frozen manifest
  jobs      --configs C...                the extraction jobs those configs need (one per line, for geophys_node.sh)
  extract   --split S --store B:P [--frames F]          one feature store (gens*)
  signals   --split S --backbone B [--frames F] [--shard i/n]   per-clip rate() signals (gdef*)
  combine   --split S --config C [--frames F]           -> CK/EXP-007d/scores_<split>_<C>[_u60].jsonl (atomic)
  selfcheck --split S --config C [--frames F] [--tasks N]  repo geophys.rate / geophys.pick on N tasks vs combine
  primary                                 D-113 main version + its chosen config (for the u60 sensitivity)
  check     [--members DIR] [--candidates DIR]          repo examples: LikePhys 6 pairs (rate / compare); Physics-IQ
                                          verify from released member arrays or from the 3,168 candidate videos
  stage     --split piq [--candidates DIR]  Physics-IQ: the repo's index_physicsiq of <DIR>/<scenario>/candidate_XXX.mp4
                                          (default /tmp/srm_e7d_piq/candidates, the path in the 10-15 stores' meta;
                                          unpacked from CK/EXP-007d/geophys_candidates_35456be3.tar if absent)
  extract   ... [--vone_seed S]           (VOneNet) the store of seed S
  vcheck    --split S --store B:P [--vone_seed S] [--n N] [--frames F]   re-extract the first N clips into a scratch
                                          store and compare with the existing store (run-to-run reproducibility; report)
  gate      [--vone_seeds 0-7] [--out F]  D-110 addendum 4 gate on Physics-IQ -> CK/EXP-007d/gate_vone.json
  h300      --config C [--h300 F]         CPU join: H300 clip -> its pool row (rule above) -> CK/EXP-007d/
                                          scores_h300_<C>.jsonl (300 rows; + sha256 of the staged clip vs the H300 list)
"""
import argparse
import glob
import json
import math
import os
import shutil
import sys
import tarfile
import time
import types

import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
C2 = f"{CK}/EXP-002"
OUT = os.environ.get("E7D_OUT", f"{CK}/EXP-007d")
WORK = os.environ.get("E7D_WORK", "/tmp/srm_e7d")
HERE = os.path.dirname(os.path.abspath(__file__))
K = 16
SIGNALS = ["curv", "angcons", "speedcv", "accel", "prederr"]          # = geophys.score.SIGNALS (asserted in geo())
SPLITS = ("sel", "test", "t2v", "piq", "t2vsel", "c056")  # piq = the 3,168 Physics-IQ candidates (gate only); t2vsel = sel T2V pool (h300)
FRAMES = ("first60", "uniform60")
CONFIGS = {   # spec order: G-def, G-ens; D-113 no-DINOv3 versions after
    "gdef": {"kind": "rate", "backbone": "dinov3", "version": "orig"},
    "gens": {"kind": "pick", "file": "geophys_physicsiq.json", "version": "orig"},
    "gdef_nov3": {"kind": "rate", "backbone": "dinov2", "version": "nov3"},
    "gens_nov3": {"kind": "pick", "file": os.path.join(HERE, "geophys_physicsiq_no_dinov3.json"), "version": "nov3"},
}
D113_DEADLINE = "2026-10-18T00:00:00Z"
PIQ_CONFIGS = {m: {"kind": "pick", "file": f"{m}_physicsiq.json", "version": "piq"}       # geophys.verify's configs
               for m in ("geophys", "geophys_plus", "geophys_plusplus")}
ALLCFG = {**CONFIGS, **PIQ_CONFIGS}
VONE = "vonenet"
PIQ_DIR = os.environ.get("E7D_PIQ", "/tmp/srm_e7d_piq/candidates")       # the path recorded in the 10-15 stores' meta
PIQ_TAR = f"{CK}/EXP-007d/geophys_candidates_35456be3.tar"
README_GPP, GATE_TOL, GATE_SEEDS = 65.51, 1.0, list(range(8))            # D-110 addendum 4


def parse_seeds(spec):
    """'0-7' | '0 1 2' | '0,3' -> sorted distinct ints."""
    out = set()
    for tok in str(spec).replace(",", " ").split():
        if "-" in tok:
            lo, hi = (int(x) for x in tok.split("-"))
            out |= set(range(lo, hi + 1))
        else:
            out.add(int(tok))
    if not out:
        raise SystemExit(f"no VOneNet seeds in {spec!r}")
    return sorted(out)


def vone_seeds(a=None):
    """--vone_seeds if given, else E7D_VONE_SEEDS, else [0] (the single-seed behaviour of 10-15)."""
    v = getattr(a, "vone_seeds", None)
    return parse_seeds(v if v is not None else os.environ.get("E7D_VONE_SEEDS", "0"))


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def wlines(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def wjson(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def sfx(frames):
    return "" if frames == "first60" else "_u60"


def score_path(split, config, frames="first60", out=None):
    return os.path.join(out or OUT, f"scores_{split}_{config}{sfx(frames)}.jsonl")


# ------------------------------------------------------------------------------------------------ geophys import --
def offline_guard():
    """No network from this process: requests.get raises (VOneNet's checkpoint download -> repo fallback). If requests
    is not installed, a stub module stands in so `import vonenet` works."""
    try:
        import requests
    except ImportError:
        requests = types.ModuleType("requests")
        sys.modules["requests"] = requests

    def _no_net(*a, **k):
        raise ConnectionError("EXP-007d offline guard: no network from GEOPHYS scoring")
    requests.get = _no_net


def uniform_load_frames(path, max_frames=60):
    """D-110 sensitivity: the repo decode loop, then 60 frames evenly spread over the clip (indices
    round(linspace(0, n-1, 60))) instead of the repo's 'every (n // 60)-th frame, first 60'."""
    import cv2
    cap = cv2.VideoCapture(path)
    frames = []
    while cap.isOpened():
        ret, f = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) > max_frames:
        idx = np.round(np.linspace(0, len(frames) - 1, max_frames)).astype(int)
        frames = [frames[i] for i in idx]
    return frames


_GEO = {}


def geo(frames="first60"):
    """import geophys with GEOPHYS_STORES = $E7D_WORK/stores/<frames>, seeded backbone construction, offline guard and
    (uniform60) the frame-sampling patch. One frames setting per process."""
    if frames in _GEO:
        return _GEO[frames]
    if _GEO:
        raise SystemExit("one --frames setting per process")
    root = os.path.join(WORK, "stores", frames)
    os.makedirs(root, exist_ok=True)
    os.environ["GEOPHYS_STORES"] = root
    offline_guard()
    import geophys
    import geophys.api as A
    import geophys.backbones as B
    import geophys.ensemble as EN
    import geophys.extract as E
    import geophys.members as M
    import geophys.score as S
    import geophys.verify as V
    if E.STORES != root:
        raise SystemExit(f"geophys was imported before GEOPHYS_STORES was set ({E.STORES} != {root})")
    assert list(S.SIGNALS) == SIGNALS, S.SIGNALS
    orig = B.get_backbone

    def seeded_get_backbone(name, device="cuda"):
        import torch
        if name == "vonenet":
            w = os.path.join(os.environ.get("HOME", "~"), ".vonenet", "voneresnet50_e70.pth.tar")
            if os.path.exists(w):
                raise SystemExit(f"{w} exists: the official VOneNet checkpoint could load; EXP-007d uses the repo's "
                                 "ResNet-50 fallback (paper setting). Move the file away and rerun.")
        torch.manual_seed(int(os.environ.get("GEOPHYS_SEED", "0")))
        return orig(name, device)
    for mod in (B, E, S):                 # `from .backbones import get_backbone` binds the name in extract / score
        mod.get_backbone = seeded_get_backbone
    if frames == "uniform60":
        for mod in (B, E, S):             # same for load_frames
            mod.load_frames = uniform_load_frames
    ns = types.SimpleNamespace(geophys=geophys, A=A, B=B, EN=EN, E=E, M=M, S=S, V=V, root=root, frames=frames)
    _GEO[frames] = ns
    return ns


def config_file(cfg_name, g=None):
    f = ALLCFG[cfg_name]["file"]
    if os.path.isabs(f):
        return f
    if g is not None:
        return os.path.join(g.A.CONFIGS, f)                  # the configs/ next to the imported geophys package
    return os.path.join(CK, "third_party", "GeoPhys", "configs", f)


def config_stores(cfg_name):
    """{(backbone, prep): sorted layers} a pick configuration needs (= geophys.extract.manifest_from_config)."""
    need = {}
    for m in json.load(open(config_file(cfg_name)))["members"]:
        need.setdefault((m["backbone"], m["prep"]), set()).add(str(m["layer"]))
    return {k: sorted(v) for k, v in need.items()}


def store_layers(backbone, prep):
    """layers kept in the shared store of (backbone, prep): union over every pick configuration (gens and gens_nov3
    need the same layers, so one store serves both)."""
    out = set()
    for c, d in ALLCFG.items():          # every configuration reads one readout layer per encoder: same layers as before
        if d["kind"] == "pick":
            out |= set(config_stores(c).get((backbone, prep), []))
    if not out:
        raise SystemExit(f"no configuration uses store {backbone}:{prep}")
    return sorted(out)


def geophys_commit():
    try:
        import geophys
        g = os.path.join(os.path.dirname(os.path.dirname(geophys.__file__)), ".git")
    except Exception:
        g = os.path.join(CK, "third_party", "GeoPhys", ".git")
    try:
        head = open(os.path.join(g, "HEAD")).read().strip()
        if head.startswith("ref: "):
            ref = head[5:]
            p = os.path.join(g, ref)
            if os.path.exists(p):
                return open(p).read().strip()[:12]
            for l in open(os.path.join(g, "packed-refs")):
                if l.strip().endswith(ref):
                    return l.split()[0][:12]
        return head[:12]
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------------------------------- clips --
def parse_vid(vid):
    """'<task>__ctl<k>' / '<task>__t2v<k>' -> (task, k)."""
    t, tail = vid.rsplit("__", 1)
    for p in ("ctl", "t2v", "piq"):
        if tail.startswith(p) and tail[len(p):].isdigit():
            return t, int(tail[len(p):])
    raise ValueError(vid)


E56 = f"{CK}/EXP-056"          # c056 = EXP-056 Cosmos pool (240 x 16 frozen slots, 3,822 clips; 11-01): items from freeze/manifest_056.jsonl, tars from measure/clip_tars.json


def tasks_of(split):
    if split == "c056":
        return sorted({json.loads(l)["task_id"] for l in open(f"{E56}/freeze/manifest_056.jsonl") if l.strip()})
    sp = {"t2v": "test", "t2vsel": "sel"}.get(split, split)
    return sorted(json.load(open(l.strip()))["task_id"] for l in open(f"{C2}/{sp}/tasks_all.txt") if l.strip())


def items(split):
    """[{video_id, task, k, member (basename in the archives), hint (tar the item belongs to)}] for every candidate."""
    out = []
    if split == "c056":
        ct = json.load(open(f"{E56}/measure/clip_tars.json"))
        for l in open(f"{E56}/freeze/manifest_056.jsonl"):
            if l.strip():
                r = json.loads(l)
                if r["outcome"] != "done":
                    continue                       # guardrail-blocked slots have no clip: they stay missing (fault list), no row
                vid = r["name"][:-5] if r["name"].endswith("__cos") else r["name"]
                out.append({"video_id": vid, "task": r["task_id"], "k": int(r["k"]), "member": r["name"] + ".mp4",
                            "hint": os.path.basename(ct[r["name"]])})
    elif split in ("sel", "test"):
        for l in open(f"{C2}/{split}/ctl/items.jsonl"):
            if l.strip():
                it = json.loads(l)
                t, k = it["video_id"].rsplit("__ctl", 1)
                out.append({"video_id": it["video_id"], "task": t, "k": int(k), "member": os.path.basename(it["path"]),
                            "hint": it.get("node")})
    elif split in ("t2v", "t2vsel"):
        src = f"{C2}/test/t2v/t2v_test_items.jsonl" if split == "t2v" else f"{C2}/sel/t2v/t2v_sel_items.jsonl"
        for l in open(src):
            if l.strip():
                it = json.loads(l)
                t, k = it["video_id"].rsplit("__t2v", 1)
                part = [p for p in it["path"].split("/") if p.startswith("p") and p[1:].isdigit()]
                out.append({"video_id": it["video_id"], "task": t, "k": int(k), "member": it["video_id"] + ".mp4",
                            "hint": f"t2v_{part[0][1:]}_videos.tar" if part else None})
    else:
        raise SystemExit(f"unknown split {split}")
    return out


def archives(split):
    if split == "c056":
        return sorted(set(json.load(open(f"{E56}/measure/clip_tars.json")).values()))
    if split == "t2v":
        return sorted(glob.glob(f"{C2}/test/t2v/t2v_*_videos.tar"))
    if split == "t2vsel":
        return sorted(glob.glob(f"{C2}/sel/t2v/t2v_*_videos.tar"))
    return sorted(glob.glob(f"{C2}/{split}/ctl/videos/*.tar"))


def resolve(split, rows):
    """basename -> (tar, member name): the copy from the item's own tar (node for ctl, part for t2v), latest if several
    (tar names <node>_<UTC stamp>.tar sort by node then time; the EXP-007c mp4_audit rule)."""
    need = {r["member"]: r for r in rows}
    copies = {}
    for t in archives(split):
        with tarfile.open(t) as tf:
            for m in tf.getmembers():
                b = os.path.basename(m.name)
                if b in need and m.size > 0:
                    copies.setdefault(b, []).append((t, m.name))
    where = {}
    for b, cs in copies.items():
        h = need[b]["hint"]
        own = [c for c in cs if h and (os.path.basename(c[0]).split("_")[0] == h or os.path.basename(c[0]) == h)]
        where[b] = (own or cs)[-1]
    return where, {b: len(cs) for b, cs in copies.items()}


def cmd_plan(a):
    rows = items(a.split)
    where, ncopy = resolve(a.split, rows)
    tasks = tasks_of(a.split)
    per_task = {}
    for r in rows:
        per_task[r["task"]] = per_task.get(r["task"], 0) + 1
    res = {"split": a.split, "items": len(rows), "tasks": len(tasks), "tasks_in_items": len(per_task),
           "items_per_task": sorted(set(per_task.values())), "tasks_not_in_items": [t for t in tasks if t not in per_task][:5],
           "archives": len(archives(a.split)), "found": len(where), "missing": len(rows) - len(where),
           "missing_share": round((len(rows) - len(where)) / max(1, len(rows)), 4),
           "multi_copy": sum(1 for v in ncopy.values() if v > 1),
           "missing_examples": [r["video_id"] for r in rows if r["member"] not in where][:5]}
    print(json.dumps(res))
    return res


def manifest_path(split):
    return os.path.join(WORK, f"manifest_{split}.json")


def load_manifest(split):
    p = manifest_path(split)
    if not os.path.exists(p):
        raise SystemExit(f"no manifest {p}: run `stage --split {split}` first")
    return json.load(open(p))


def frame_hist(videos):
    try:                                    # frame count from the container header (no decode): LEDGER evidence for D-110
        import cv2
        nframes = [int(cv2.VideoCapture(v).get(cv2.CAP_PROP_FRAME_COUNT)) for v in videos]
    except ImportError:
        nframes = [None] * len(videos)
    hist = {}
    for n in nframes:
        hist[str(n)] = hist.get(str(n), 0) + 1
    return nframes, hist


def stage_piq(a):
    """Physics-IQ candidates <dir>/<scenario>/candidate_XXX.mp4, indexed by the repo's index_physicsiq (the order the 10-15
    check stores were built in; prefix v2v). Default dir = /tmp/srm_e7d_piq/candidates, the path in those stores' meta, so
    they are reused as they are (ensure_store compares the video lists); unpacked from the HF tar if absent."""
    cand = os.path.abspath(a.candidates or PIQ_DIR)
    if not os.path.isdir(cand):
        if os.path.basename(cand) != "candidates":
            raise SystemExit(f"{cand} missing (the tar unpacks to <dir>/candidates)")
        os.makedirs(os.path.dirname(cand), exist_ok=True)
        with tarfile.open(PIQ_TAR) as tf:
            try:
                tf.extractall(os.path.dirname(cand), filter="data")
            except TypeError:
                tf.extractall(os.path.dirname(cand))
    g = geo("first60")
    scen, vids, idx = g.E.index_physicsiq(cand)
    p = manifest_path("piq")
    if os.path.exists(p):
        man = json.load(open(p))
        if man["videos"] != vids:
            raise SystemExit(f"{p} was made from other videos ({man.get('candidates')}); move it (and the piq stores) away")
        print(json.dumps({"split": "piq", "manifest": p, "videos": len(vids), "reused": True}))
        return
    index = [{"scen": e["scen"], "cand": int(e["cand"]), "vi": e["vi"], "video_id": f"{e['scen']}__piq{int(e['cand'])}"}
             for e in idx]
    nframes, hist = frame_hist(vids)
    per = {}
    for e in index:
        per[e["scen"]] = per.get(e["scen"], 0) + 1
    man = {"split": "piq", "created": utc(), "candidates": cand, "tasks": scen, "videos": vids,
           "video_ids": [e["video_id"] for e in index], "index": index, "missing": [], "expected": len(scen) * K,
           "n_frames": nframes, "n_frames_hist": hist}
    wjson(p, man)
    print(json.dumps({"split": "piq", "manifest": p, "scenarios": len(scen), "videos": len(vids),
                      "per_scenario": sorted(set(per.values())), "n_frames_hist": hist}))


def cmd_stage(a):
    """extract the split's clips (original bytes) and freeze the manifest: tasks sorted, k ascending, present clips only
    (ensure_store refuses a store whose video list changed, so the manifest is never rewritten once it exists)."""
    if a.split == "piq":
        return stage_piq(a)
    p = manifest_path(a.split)
    if os.path.exists(p):
        man = json.load(open(p))
        lost = [v for v in man["videos"] if not os.path.isfile(v)]
        if lost:
            raise SystemExit(f"manifest {p} exists but {len(lost)} staged clips are gone (e.g. {lost[:2]}); "
                             f"remove {WORK}/stores and the manifest, then stage again")
        print(json.dumps({"split": a.split, "manifest": p, "videos": len(man["videos"]), "missing": len(man["missing"]),
                          "n_frames_hist": man.get("n_frames_hist"), "reused": True}))
        return
    rows = items(a.split)
    tasks = tasks_of(a.split)
    where, _ = resolve(a.split, rows)
    miss = [r["video_id"] for r in rows if r["member"] not in where]
    expected = len(tasks) * K
    n_missing = expected - (len(rows) - len(miss))
    share = n_missing / expected
    if share > 0.05:
        print(json.dumps({"split": a.split, "stop": "missing clips > 5% (spec stop condition)", "missing": n_missing,
                          "expected": expected}))
        sys.exit(3)
    d = os.path.join(WORK, "videos", a.split)
    by_tar = {}
    for r in rows:
        if r["member"] in where:
            dst = os.path.join(d, r["task"], r["video_id"] + ".mp4")
            r["path"] = dst
            if not os.path.isfile(dst):
                t, name = where[r["member"]]
                by_tar.setdefault(t, []).append((name, dst))
    for t, lst in sorted(by_tar.items()):
        with tarfile.open(t) as tf:
            for name, dst in lst:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst + ".part", "wb") as f:
                    f.write(tf.extractfile(name).read())
                os.replace(dst + ".part", dst)
    by_vid = {(r["task"], r["k"]): r for r in rows if "path" in r}
    videos, index, vids = [], [], []
    for t in tasks:
        for k in range(K):
            r = by_vid.get((t, k))
            if r is None:
                continue
            index.append({"scen": t, "cand": k, "vi": len(videos), "video_id": r["video_id"]})
            videos.append(r["path"])
            vids.append(r["video_id"])
    missing = [f"{t}__{'t2v' if a.split in ('t2v', 't2vsel') else 'ctl'}{k}" for t in tasks for k in range(K) if (t, k) not in by_vid]
    try:                                    # frame count from the container header (no decode): LEDGER evidence for D-110
        import cv2
        nframes = [int(cv2.VideoCapture(v).get(cv2.CAP_PROP_FRAME_COUNT)) for v in videos]
    except ImportError:
        nframes = [None] * len(videos)
    hist = {}
    for n in nframes:
        hist[str(n)] = hist.get(str(n), 0) + 1
    man = {"split": a.split, "created": utc(), "tasks": tasks, "videos": videos, "video_ids": vids, "index": index,
           "missing": missing, "expected": expected, "n_frames": nframes, "n_frames_hist": hist}
    wjson(p, man)
    print(json.dumps({"split": a.split, "manifest": p, "videos": len(videos), "missing": len(missing),
                      "missing_share": round(share, 4), "n_frames_hist": hist}))


# ------------------------------------------------------------------------------------------------ extraction --
def prefix(split):
    return "v2v" if split == "piq" else f"e7d_{split}"       # piq: the prefix of the 10-15 check stores


def store_name(split, backbone, prep, seed=None):
    """seed 0 / None: today's name; VOneNet seed s >= 1: <prefix>_vonenet_<prep>_s<s>."""
    n = f"{prefix(split)}_{backbone}_{prep}"
    return f"{n}_s{seed}" if backbone == VONE and seed else n


def vone_view(g, split, seed):
    """a store root holding <prefix>_vonenet_<prep> -> seed s's store, so the repo's open_store / compute_member read it
    under the canonical name (the repo names stores <prefix>_<backbone>_<prep>). Seed 0 links today's store."""
    d = os.path.join(WORK, "vviews", g.frames, f"{prefix(split)}_s{seed}")
    os.makedirs(d, exist_ok=True)
    for p in ("direct", "hf"):
        src = os.path.join(g.root, store_name(split, VONE, p, seed))
        dst = os.path.join(d, f"{prefix(split)}_{VONE}_{p}")
        if os.path.isdir(src) and not os.path.lexists(dst):
            os.symlink(src, dst)
    return d


def check_store(g, split, backbone, prep, layers, man, seed=None):
    sd = os.path.join(g.root, store_name(split, backbone, prep, seed))
    dn = os.path.join(sd, "done.npy")
    tag = f"{backbone}:{prep}" + (f" --vone_seed {seed}" if backbone == VONE and seed is not None else "")
    if not (os.path.exists(dn) and bool(np.load(dn, mmap_mode="r").all())):
        raise SystemExit(f"store {sd} incomplete: run `extract --split {split} --store {tag}` first")
    m = json.load(open(os.path.join(sd, "meta.json")))
    if m["videos"] != man["videos"] or not set(layers) <= set(m["layers"]):
        raise SystemExit(f"store {sd} does not match the manifest / layers")
    return sd


def seed_members(g, split, cfg, seeds):
    """{seed: member value vectors in config order}: members of other encoders computed once from the shared stores,
    VOneNet members from each seed's store (seeds [None]: every member from the shared root, no VOneNet seeds)."""
    pre = prefix(split)
    g.M._CACHE.clear()
    shared = {j: g.M.compute_member(spec, pre) for j, spec in enumerate(cfg["members"])
              if spec["backbone"] != VONE or seeds == [None]}
    out = {}
    for s in seeds:
        view = vone_view(g, split, s) if s is not None else None
        out[s] = [shared[j] if j in shared else g.M.compute_member(spec, pre, root=view)
                  for j, spec in enumerate(cfg["members"])]
    return out


def ensure_store_at(g, out, backbone, prep, vids, meta_extra, layers, device):
    """geophys.extract.ensure_store with an explicit folder (seed-suffixed VOneNet stores: the repo builds the folder name
    from prefix / backbone / prep only). Same checks and resume, then the repo's extract()."""
    meta = os.path.join(out, "meta.json")
    if os.path.exists(meta):
        m = json.load(open(meta))
        if m.get("videos") != list(vids):
            raise SystemExit("%s was extracted from a different set of videos" % out)
        if not set(layers) <= set(m.get("layers", [])):
            raise SystemExit("%s holds layers %s but %s are needed" % (out, m.get("layers"), layers))
        done = os.path.join(out, "done.npy")
        if os.path.exists(done) and bool(np.load(done, mmap_mode="r").all()):
            print("  cached: %s" % os.path.basename(out))
            return out
        layers = m["layers"]
    print("  extracting %s / %s (layers %s) -> %s" % (backbone, prep, ",".join(layers), os.path.basename(out)))
    g.E.extract(backbone, prep, vids, meta_extra, out, device, list(layers))
    return out


def cmd_jobs(a):
    seeds = vone_seeds(a)
    jobs = []
    for c in a.configs:
        d = ALLCFG[c]
        if d["kind"] == "rate":
            js = [f"signals --backbone {d['backbone']}"]
        else:
            js = []
            for (b, p) in sorted(config_stores(c)):
                js += [f"extract --store {b}:{p} --vone_seed {s}" for s in seeds] if b == VONE else [f"extract --store {b}:{p}"]
        for j in js:
            if j not in jobs:
                jobs.append(j)
    print("\n".join(jobs))


def cmd_extract(a):
    backbone, prep = a.store.split(":")
    seed = None
    if backbone == VONE:
        seed = 0 if a.vone_seed is None else int(a.vone_seed)
        os.environ["GEOPHYS_SEED"] = str(seed)      # read at call time: construction draw (seeded get_backbone) + per-clip noise
    g = geo(a.frames)
    man = load_manifest(a.split)
    meta_extra = dict(scenarios=man["tasks"], index=[{k: e[k] for k in ("scen", "cand", "vi")} for e in man["index"]])
    t0 = time.time()
    if not seed:            # other encoders, or VOneNet seed 0: the repo's ensure_store, today's store name
        out = g.E.ensure_store(prefix(a.split), backbone, prep, man["videos"], meta_extra, store_layers(backbone, prep), a.device)
    else:
        out = ensure_store_at(g, os.path.join(g.root, store_name(a.split, backbone, prep, seed)), backbone, prep,
                              man["videos"], meta_extra, store_layers(backbone, prep), a.device)
    if seed is not None and not os.path.exists(os.path.join(out, "e7d_vone_seed.json")):
        import torch
        wjson(os.path.join(out, "e7d_vone_seed.json"), {
            "vone_seed": seed, "geophys_seed_env": os.environ["GEOPHYS_SEED"], "written": utc(), "torch": torch.__version__,
            "device": a.device, "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "controls": "torch.manual_seed(seed) before VOneNet construction (GFB.initialize input-channel draws, q0 and q1) "
                        "and before every clip's forward (neuronal noise; repo extract._forward). Not controlled: Gabor "
                        "parameters (vonenet gabor_seed=0, numpy), ResNet-50 back end (ImageNet weights, not read)."})
    print(json.dumps({"store": out, "vone_seed": seed, "videos": len(man["videos"]), "wall_s": round(time.time() - t0, 1)}))


def signal_files(split, backbone, frames):
    return sorted(glob.glob(os.path.join(WORK, "cache", frames, f"signals_{split}_{backbone}*.jsonl")))


def cmd_signals(a):
    g = geo(a.frames)
    man = load_manifest(a.split)
    layer, prep = g.B.READOUT[a.backbone], "direct"
    setting = f"{a.backbone}|{layer}|{prep}|{a.frames}"
    i, n = (int(x) for x in a.shard.split("/"))
    cache = os.path.join(WORK, "cache", a.frames, f"signals_{a.split}_{a.backbone}" + (f"_s{i}of{n}" if n > 1 else "") + ".jsonl")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    done = set()
    for f in signal_files(a.split, a.backbone, a.frames):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                if r.get("setting") == setting:
                    done.add(r["video_id"])
    todo = [(vid, p) for j, (vid, p) in enumerate(zip(man["video_ids"], man["videos"])) if j % n == i and vid not in done]
    t0 = time.time()
    if todo:
        ext = g.B.get_backbone(a.backbone, a.device)
        with open(cache, "a") as fh:
            for vid, p in todo:
                s = g.S.video_signals(ext, p, layer, prep, a.device)
                fh.write(json.dumps({"video_id": vid, "path": p, "setting": setting, "signals": s, "t": utc()}) + "\n")
                fh.flush()
    print(json.dumps({"signals": cache, "setting": setting, "new": len(todo), "wall_s": round(time.time() - t0, 1)}))


# ------------------------------------------------------------------------------------------------- combining --
def gdef_scores(X):
    """geophys.rate's last two lines on one task: X [n_clips, 5] raw signals (NaN = video skipped) -> [n_clips] scores
    (mean of the 5 within-task percentiles). Called with the geophys.score module's percentiles."""
    S = geo_module_score()
    return np.nanmean(S.percentiles(X, X), 1)


def geo_module_score():
    if _GEO:
        return next(iter(_GEO.values())).S
    import geophys.score as S          # numpy-only import (CPU smoke)
    return S


def gens_matrix(member_values, index, tasks):
    """member value vectors (one value per manifest video) -> [tasks, K] matrices by (task, k), as pick() fills M."""
    ti = {t: i for i, t in enumerate(tasks)}
    out = []
    for v in member_values:
        Mx = np.full((len(tasks), K), np.nan)
        for e in index:
            Mx[ti[e["scen"]], int(e["cand"])] = v[e["vi"]]
        out.append(Mx)
    return out


def gens_fused(members, fusion):
    """pick()'s fusion: fuse(members, rule); cells that are NaN in every member (missing clips) -> inf."""
    from geophys.ensemble import fuse
    S = fuse(members, fusion)
    S[np.all([np.isnan(Mx) for Mx in members], 0)] = np.inf
    return S


def fnum(x):
    return None if x is None or not np.isfinite(x) else float(x)


def cmd_combine(a, write=True):
    d = CONFIGS[a.config]
    man = load_manifest(a.split)
    tasks = man["tasks"]
    pos = {(e["scen"], int(e["cand"])): e for e in man["index"]}
    base = {"split": a.split, "config": a.config, "version": d["version"], "frames": a.frames,
            "geophys": geophys_commit(), "seed": int(os.environ.get("GEOPHYS_SEED", "0")), "scored_at": utc()}
    rows = []
    if d["kind"] == "rate":
        g = geo(a.frames)
        layer = g.B.READOUT[d["backbone"]]
        setting = f"{d['backbone']}|{layer}|direct|{a.frames}"
        sig = {}
        for f in signal_files(a.split, d["backbone"], a.frames):
            for l in open(f):
                if l.strip():
                    r = json.loads(l)
                    if r.get("setting") == setting:
                        sig[r["video_id"]] = r["signals"]
        lack = [v for v in man["video_ids"] if v not in sig]
        if lack:
            raise SystemExit(f"{len(lack)} clips have no signals yet (e.g. {lack[:2]}): run `signals` first")
        base.update(backbone=d["backbone"], layer=layer, prep="direct")
        for t in tasks:
            present = [pos[(t, k)] for k in range(K) if (t, k) in pos]
            X = np.array([[sig[e["video_id"]][s] if sig[e["video_id"]] else np.nan for s in SIGNALS] for e in present])
            sc = gdef_scores(X) if len(present) else np.array([])
            P = g.S.percentiles(X, X) if len(present) else None
            for j, e in enumerate(present):
                rows.append({**base, "video_id": e["video_id"], "task_id": t, "k": int(e["cand"]), "score": fnum(sc[j]),
                             "vone_seeds": None, "missing": False, "n_in_task": len(present),
                             "signals": sig[e["video_id"]], "percentiles": {s: fnum(P[j, q]) for q, s in enumerate(SIGNALS)}})
    else:
        g = geo(a.frames)
        cfg = json.load(open(config_file(a.config, g)))
        vj = [j for j, m in enumerate(cfg["members"]) if m["backbone"] == VONE]
        seeds = vone_seeds(a) if vj else [None]
        for (b, p), layers in sorted(config_stores(a.config).items()):
            for s in (seeds if b == VONE else [None]):
                check_store(g, a.split, b, p, layers, man, s)
        mv = seed_members(g, a.split, cfg, seeds)
        mats, S_by = {}, {}
        for s in seeds:
            mats[s] = gens_matrix(mv[s], man["index"], tasks)
            S_by[s] = gens_fused(mats[s], cfg["fusion"])
        # D-110 addendum 4: per clip the mean over the VOneNet seeds of its fused score (one seed: that seed's score)
        # (float64: the repo's rank fusion returns float32 sums; ties are judged on tie_key, exact integers)
        S = S_by[seeds[0]] if len(seeds) == 1 else np.mean(np.stack([S_by[s].astype(np.float64) for s in seeds]), 0)
        rank = cfg["fusion"] == "rank"
        base.update(fusion=cfg["fusion"], n_members=len(cfg["members"]), config_file=os.path.basename(config_file(a.config)),
                    vone_seeds=seeds if vj else None)
        for i, t in enumerate(tasks):
            n_in = sum((t, k) in pos for k in range(K))
            for k in range(K):
                if (t, k) not in pos:
                    continue
                fin = all(np.isfinite(S_by[s][i, k]) for s in seeds)
                r = {**base, "video_id": pos[(t, k)]["video_id"], "task_id": t, "k": k, "score": fnum(S[i, k]),
                     "tie_key": int(sum(int(round(15 * float(S_by[s][i, k]))) for s in seeds)) if rank and fin else None,
                     "missing": False, "n_in_task": n_in, "members": [fnum(Mx[i, k]) for Mx in mats[seeds[0]]]}
                if vj:
                    r["members_seed"] = seeds[0]
                    r["seed_scores"] = {str(s): fnum(S_by[s][i, k]) for s in seeds}
                    if len(seeds) > 1:
                        r["vone_members_by_seed"] = {str(s): [fnum(mats[s][j][i, k]) for j in vj] for s in seeds}
                rows.append(r)
    for vid in man["missing"]:
        t, k = parse_vid(vid)
        rows.append({**base, "video_id": vid, "task_id": t, "k": k, "score": None, "missing": True})
    rows.sort(key=lambda r: (r["task_id"], r["k"]))
    if write:
        wlines(score_path(a.split, a.config, a.frames), rows)
    n_none = sum(r["score"] is None for r in rows)
    print(json.dumps({"scores": score_path(a.split, a.config, a.frames), "rows": len(rows), "no_score": n_none}))
    return rows


# ------------------------------------------------------------------------------------------------ self-checks --
def cmd_selfcheck(a):
    """the repo's own entry points on the first N tasks (all 16 clips present) vs combine's rows: geophys.rate per task
    (gdef*) or one geophys.pick call over the N sets (gens*, with its own api<md5> stores)."""
    d = CONFIGS[a.config]
    rows = {}
    for l in open(score_path(a.split, a.config, a.frames)):
        if l.strip():
            r = json.loads(l)
            rows[r["video_id"]] = r
    # multi-seed rows: compare the repo's pick (VOneNet built and run with GEOPHYS_SEED) with the first seed's own scores
    s0 = next((r["vone_seeds"][0] for r in rows.values() if r.get("vone_seeds")), None)
    if s0 is not None:
        os.environ["GEOPHYS_SEED"] = str(s0)

    def own(r):
        return r["seed_scores"][str(s0)] if s0 is not None and r.get("seed_scores") else r["score"]
    g = geo(a.frames)
    man = load_manifest(a.split)
    by_task = {}
    for e in man["index"]:
        by_task.setdefault(e["scen"], []).append(e)
    tasks = [t for t in man["tasks"] if len(by_task.get(t, [])) == K][:a.tasks]
    res = {"split": a.split, "config": a.config, "frames": a.frames, "tasks": tasks}
    if d["kind"] == "rate":
        diffs, sig_diffs, rel = [], [], []
        for t in tasks:
            es = sorted(by_task[t], key=lambda e: e["cand"])
            out = g.A.rate([man["videos"][e["vi"]] for e in es], backbone=d["backbone"], device=a.device)
            for e, o in zip(es, out):
                r = rows[e["video_id"]]
                diffs.append(abs(o["score"] - r["score"]))
                for s in SIGNALS:
                    x, y = o[s], r["signals"][s]
                    sig_diffs.append(abs(x - y))
                    rel.append(abs(x - y) / max(abs(x), abs(y), 1e-12))
        exact = max(diffs) == 0.0
        # two processes under fp16 autocast may differ in the last bits; signals equal to 1e-3 relative means any score
        # change is a near-tie percentile flip (float noise), not a wrapper error (wrong layer / frames / pooling)
        res.update(n=len(diffs), max_abs_score_diff=float(max(diffs)), max_abs_signal_diff=float(max(sig_diffs)),
                   max_rel_signal_diff=float(max(rel)), n_scores_differ=sum(x > 0 for x in diffs), exact=bool(exact),
                   ok=bool(exact or max(rel) <= 1e-3))
    else:
        sets = [[man["videos"][e["vi"]] for e in sorted(by_task[t], key=lambda e: e["cand"])] for t in tasks]
        chosen = g.A.pick(sets, config=config_file(a.config, g), device=a.device)
        ours, gaps = [], []
        for t, c in zip(tasks, chosen):
            sc = np.array([own(rows[e["video_id"]]) for e in sorted(by_task[t], key=lambda e: e["cand"])], float)
            ours.append(int(np.argmin(sc)))
            gaps.append(int(round(15 * (sc[c] - sc.min()))))       # rank-sum units between the repo's pick and our best
        # equal picks, or (fp16 noise between processes) the repo's pick within 2 rank units of our minimum
        res.update(vone_seed=s0, repo_pick=chosen, ours_argmin=ours, rank_gap_of_repo_pick=gaps, exact=bool(chosen == ours),
                   ok=bool(chosen == ours or max(gaps) <= 2))
    print(json.dumps(res))
    if not res["ok"]:
        sys.exit(4)


def cmd_primary(a):
    """D-113: the original version is the main readout if its test-set scores (selected config) are complete before
    2026-10-18T00:00Z; otherwise the no-DINOv3 version. Prints `<version> <config>` (config chosen on the selection set)."""
    ch = json.load(open(a.choice))
    o = ch.get("orig", {}).get("chosen")
    ver, why = "nov3", "original test scores missing / incomplete / after the deadline"
    if o and os.path.exists(score_path("test", o)):
        rs = [json.loads(l) for l in open(score_path("test", o)) if l.strip()]
        if len(rs) == len(tasks_of("test")) * K and max(r["scored_at"] for r in rs) < D113_DEADLINE:
            ver, why = "orig", f"scores_test_{o}.jsonl complete, scored_at {max(r['scored_at'] for r in rs)} < {D113_DEADLINE}"
    cfg = ch[ver]["chosen"]
    print(f"{ver} {cfg}")
    print(json.dumps({"primary": ver, "config": cfg, "why": why}), file=sys.stderr)


def cmd_check(a):
    """Repo example runs (spec: implementation check). (1) the LikePhys six pairs shipped in notebooks/examples, rated together with
    geophys.rate (demo.ipynb cell: DINOv2; here also DINOv3) and judged with geophys.compare (GeoPhys+ detection config);
    the README / notebook give no number for these, only that the implausible video should score higher. (2) --members:
    geophys.verify.run on the released member arrays (members.tar.gz) -> README Physics-IQ score-table numbers.
    (3) --candidates: the repo's own extraction (prefix v2v, our seeding / offline guard) on the 3,168 MAGI-1 candidates,
    then geophys.verify.run -> the same table, end to end."""
    g = geo("first60")
    res = {"geophys": geophys_commit(), "when": utc()}
    ex = os.path.join(os.path.dirname(g.A.CONFIGS), "notebooks", "examples", "likephys")
    cases = sorted(os.listdir(ex))
    pairs = {c: {n: glob.glob(os.path.join(ex, c, n + ".*"))[0] for n in ("plausible", "implausible")} for c in cases}
    paths = [pairs[c][n] for c in cases for n in ("plausible", "implausible")]
    for bb in ("dinov2", "dinov3"):
        sc = {r["video"]: r["score"] for r in g.A.rate(paths, backbone=bb, device=a.device)}
        tab = {c: [round(sc[os.path.abspath(pairs[c]["plausible"])], 4), round(sc[os.path.abspath(pairs[c]["implausible"])], 4)]
               for c in cases}
        res[f"likephys_rate_{bb}"] = {"pairs": tab, "implausible_higher": sum(v[1] > v[0] for v in tab.values())}
    if not a.skip_compare:
        v = g.A.compare([(pairs[c]["plausible"], pairs[c]["implausible"]) for c in cases], device=a.device)
        res["likephys_compare_plus"] = {c: os.path.basename(x["implausible"]) for c, x in zip(cases, v)}
        res["likephys_compare_correct"] = sum(os.path.basename(x["implausible"]).startswith("implausible") for x in v)
    if a.members:
        res["physicsiq_members"] = {m: round(g.V.run(m, g.V.GT, None, a.members)[0], 2) for m in g.V.METHODS}
    if a.candidates:
        scen, vids, idx = g.E.index_physicsiq(a.candidates)
        need = {}
        for m in g.V.METHODS:
            for k, v in g.E.manifest_from_config(os.path.join(g.A.CONFIGS, f"{m}_physicsiq.json")).items():
                need.setdefault(k, set()).update(v)
        for (b, p), layers in sorted(need.items()):
            g.E.ensure_store("v2v", b, p, vids, dict(scenarios=scen, index=idx), sorted(layers), a.device)
        g.M._CACHE.clear()
        res["physicsiq_from_videos"] = {m: round(g.V.run(m)[0], 2) for m in g.V.METHODS}
    res["readme_score_table"] = {"first_candidate": 53.25, "geophys_plusplus": 65.51, "best_candidate": 73.14}
    if a.out:
        wjson(a.out, res)
    print(json.dumps(res))


# ------------------------------------------------------------------------------------- D-110 addendum 4 gate --
def piq_mats(g, cfg, vals, seed, tasks):
    """geophys.members.verification_members' fill on the manifest's scenarios: [tasks, 16] per member from each store's
    meta index (scen, cand, vi); VOneNet members read from the seed's store."""
    ti = {t: i for i, t in enumerate(tasks)}
    out = []
    for spec, v in zip(cfg["members"], vals):
        root = vone_view(g, "piq", seed) if spec["backbone"] == VONE else None
        st = g.M.open_store("v2v", spec["backbone"], spec["prep"], root)
        Mx = np.full((len(tasks), K), np.nan)
        for e in st.meta["index"]:
            c = int(e["cand"])
            if e["scen"] in ti and 0 <= c < K:
                Mx[ti[e["scen"]], c] = v[e["vi"]]
        out.append(Mx)
    return out


def gate_verdict(per_seed, avg, seeds):
    """D-110 addendum 4: PASS if README 65.51 in [min, max] of the 8 per-seed GeoPhys++ or |averaged - 65.51| <= 1.0."""
    def judge(vals, av):
        lo, hi = min(vals), max(vals)
        in_range, near = lo <= README_GPP <= hi, round(abs(av - README_GPP), 9) <= GATE_TOL
        return {"min": lo, "max": hi, "averaged": av, "in_range": bool(in_range), "averaged_within_1": bool(near),
                "pass": bool(in_range or near)}
    vals = [per_seed[s] for s in seeds]
    r2 = judge([round(v, 2) for v in vals], round(avg, 2))
    ex = judge(vals, avg)
    complete = seeds == GATE_SEEDS
    return {"rule": "D-110 addendum 4: pass if 65.51 (README GeoPhys++) lies within [min, max] of the per-seed GeoPhys++ "
                    "over VOneNet seeds 0-7, or the 8-seed-averaged version's GeoPhys++ is within 1.0 of 65.51",
            "seeds_required": GATE_SEEDS, "seeds_used": seeds, "complete": complete, "compared_on": "values rounded to 2 "
            "decimals (as geophys.verify prints and the README reports); exact values below", "rounded2": r2, "exact": ex,
            "verdict": ("PASS" if r2["pass"] else "FAIL") if complete else f"INCOMPLETE ({len(seeds)} of 8 seeds)",
            "verdict_exact": ("PASS" if ex["pass"] else "FAIL") if complete else None}


def cmd_gate(a):
    import contextlib
    import io
    import pandas as pd
    g = geo("first60")
    man = load_manifest("piq")
    seeds = vone_seeds(a)
    tasks = man["tasks"]
    GT = pd.read_csv(g.V.GT)
    scen = list(GT["scenario_id"])
    T = GT.iloc[:, 1:17].values.astype(np.float64)
    lack = [t for t in tasks if t not in scen]
    if lack:
        raise SystemExit(f"{len(lack)} manifest scenarios not in the score table, e.g. {lack[:2]}")
    Ts = T[[scen.index(t) for t in tasks]]
    res = {"when": utc(), "geophys": geophys_commit(), "manifest": manifest_path("piq"), "candidates": man.get("candidates"),
           "n_scenarios": len(tasks), "n_videos": len(man["videos"]), "vone_seeds": seeds, "score_table": g.V.GT,
           "first_candidate": round(float(np.nanmean(Ts[:, 0])), 4), "oracle": round(float(np.nanmean(np.nanmax(Ts, 1))), 4),
           "seed_controls": "GEOPHYS_SEED=s in the extraction process: torch.manual_seed(s) before VOneNet construction "
                            "(GFB.initialize input-channel draws) and before every clip's forward (neuronal noise). Other "
                            "encoders shared (no randomness).", "methods": {}}
    sels = {}
    for m in PIQ_CONFIGS:
        cfg = json.load(open(config_file(m, g)))
        for (b, p), layers in sorted(config_stores(m).items()):
            for s in (seeds if b == VONE else [None]):
                check_store(g, "piq", b, p, layers, man, s)
        mv = seed_members(g, "piq", cfg, seeds)
        F, per, per_sel = {}, {}, {}
        for s in seeds:
            F[s] = g.EN.fuse(piq_mats(g, cfg, mv[s], s, tasks), cfg["fusion"])
            per_sel[s] = np.argmin(F[s], 1)
            per[s] = g.V.score_selection(Ts, per_sel[s])
        # per clip the mean over seeds of the fused score (float64), then argmin as geophys.verify does (ties: first
        # index; near-ties of the rank fusion fall as the float32 sums fall, as in verify); one seed == that seed
        sel_avg = np.argmin(np.mean(np.stack([F[s].astype(np.float64) for s in seeds]), 0), 1)
        avg = g.V.score_selection(Ts, sel_avg)
        v = np.array([per[s] for s in seeds])
        res["methods"][m] = {"fusion": cfg["fusion"], "n_members": len(cfg["members"]),
                             "n_vonenet_members": sum(x["backbone"] == VONE for x in cfg["members"]),
                             "per_seed": {str(s): round(per[s], 4) for s in seeds},
                             "mean": round(float(v.mean()), 4), "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
                             "min": round(float(v.min()), 4), "max": round(float(v.max()), 4),
                             "averaged_version": round(avg, 4),
                             "picks_differ_from_seed%d" % seeds[0]: {str(s): int((per_sel[s] != per_sel[seeds[0]]).sum()) for s in seeds},
                             "averaged_picks_differ_from_seed%d" % seeds[0]: int((sel_avg != per_sel[seeds[0]]).sum())}
        sels[m] = {"per_seed": {str(s): per_sel[s].tolist() for s in seeds}, "averaged": sel_avg.tolist()}
        if 0 in seeds and len(tasks) == len(scen) == 198:
            # seed 0 == the repo's own verify on the same stores (today's names): numbers and picks
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rs, rsel, _ = g.V.run(m)
            res["methods"][m]["seed0_vs_repo_verify"] = {"repo": round(rs, 4), "ours": round(per[0], 4),
                                                         "same_score": rs == per[0],
                                                         "same_picks": bool((np.asarray(rsel) == per_sel[0]).all())}
    gpp = res["methods"]["geophys_plusplus"]
    res["gate"] = gate_verdict({s: gpp["per_seed"][str(s)] for s in seeds}, gpp["averaged_version"], seeds)
    out = a.out or os.path.join(OUT, "gate_vone.json")
    wjson(out, res)
    wjson(out.replace(".json", "_picks.json"), sels)
    short = {m: {"per_seed": v["per_seed"], "mean": v["mean"], "sd": v["sd"], "min": v["min"], "max": v["max"],
                 "averaged": v["averaged_version"], **({"seed0_vs_repo": v["seed0_vs_repo_verify"]} if "seed0_vs_repo_verify" in v else {})}
             for m, v in res["methods"].items()}
    print(json.dumps({"out": out, "methods": short, "verdict": res["gate"]["verdict"],
                      "verdict_exact": res["gate"]["verdict_exact"]}))


def cmd_vcheck(a):
    """run-to-run reproducibility of one store: re-extract its first N clips (same seed) into a scratch store and compare
    every array with the existing store. Report only."""
    b, p = a.store.split(":")
    seed = (0 if a.vone_seed is None else int(a.vone_seed)) if b == VONE else None
    if seed is not None:
        os.environ["GEOPHYS_SEED"] = str(seed)
    g = geo(a.frames)
    man = load_manifest(a.split)
    ref = os.path.join(g.root, store_name(a.split, b, p, seed))
    m = json.load(open(os.path.join(ref, "meta.json")))
    if m["videos"] != man["videos"]:
        raise SystemExit(f"{ref} does not match the manifest")
    n = min(a.n, len(man["videos"]))
    out = os.path.join(WORK, "vcheck", a.frames, f"{store_name(a.split, b, p, seed)}_first{n}")
    shutil.rmtree(out, ignore_errors=True)
    t0 = time.time()
    g.E.extract(b, p, man["videos"][:n], {"vcheck_of": ref}, out, a.device, list(m["layers"]))
    res = {"store": ref, "vone_seed": seed, "n": n, "device": a.device, "when": utc(), "arrays": {}}
    for name in ["gram"] + [f"t2_{v}_{k}" for v in ("raw", "l2", "spd") for k in ("sq", "dot")]:
        A = np.asarray(np.load(os.path.join(ref, name + ".npy"), mmap_mode="r")[:n], np.float64)
        B = np.asarray(np.load(os.path.join(out, name + ".npy")), np.float64)
        rel = np.linalg.norm((B - A).reshape(n, -1), axis=1) / (np.linalg.norm(A.reshape(n, -1), axis=1) + 1e-30)
        res["arrays"][name] = {"exact": bool((A == B).all()), "max_abs": float(np.abs(B - A).max()),
                               "rel_median": float(np.median(rel)), "rel_max": float(rel.max())}
    res["exact"] = all(v["exact"] for v in res["arrays"].values())
    res["wall_s"] = round(time.time() - t0, 1)
    wjson(os.path.join(OUT, f"vcheck_{store_name(a.split, b, p, seed)}_{a.frames}.json"), res)
    shutil.rmtree(out, ignore_errors=True)
    print(json.dumps({k: v for k, v in res.items() if k != "arrays"} | {"rel_max": max(v["rel_max"] for v in res["arrays"].values())}))


# ------------------------------------------------------------------------- H300 join (report only, CPU only) --
H300_LIST = os.path.join(PV, "exp", "results", "EXP-003c", "h300_list.jsonl")


def h300_pool(video_id):
    """H300 video id -> the split whose 16-candidate pool scored it: <task>__ctl<k> -> sel, <task>__t2v<k> -> t2vsel, for
    selection-split tasks (<prefix>-sel-<n>) only; anything else (QC clips: truth renders, t2v_cal) -> None."""
    if "__" not in video_id:
        return None
    task, tail = video_id.rsplit("__", 1)
    if task.split("-")[1:2] != ["sel"]:
        return None
    for p, sp in (("ctl", "sel"), ("t2v", "t2vsel")):
        if tail.startswith(p) and tail[len(p):].isdigit():
            return sp
    return None


def file_md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def h300_rows(config, h300_path=H300_LIST, out=None, work=None):
    """one row per H300 clip: its row of scores_<pool>_<config> unchanged (score = the file score, i.e. for gens the
    8-seed average, tie_key, seed_scores), QC clips score null / no_pool. If the clip is staged under <work>/videos/<pool>
    (this node staged that pool), its sha256 is compared with the H300 list's (the bytes scored == the bytes rated)."""
    import hashlib
    work = work or WORK
    pools = {}
    for sp in ("sel", "t2vsel"):
        p = score_path(sp, config, out=out)
        if os.path.exists(p):
            pools[sp] = {"path": p, "md5": file_md5(p),
                         "rows": {r["video_id"]: r for r in (json.loads(l) for l in open(p) if l.strip())}}
    rows = []
    for l in open(h300_path):
        if not l.strip():
            continue
        h = json.loads(l)
        base = {k: h.get(k) for k in ("video_id", "item_code", "task_id", "condition", "role", "stratum")}
        base["config"] = config
        sp = h300_pool(h["video_id"])
        if sp is None:
            rows.append({**base, "pool": None, "no_pool": True, "score": None,
                         "why": "no 16-candidate pool (QC clip); GEOPHYS scores a clip only within its task's batch"})
            continue
        if sp not in pools:
            raise SystemExit(f"{score_path(sp, config, out=out)} missing (needed for {h['video_id']})")
        r = pools[sp]["rows"].get(h["video_id"])
        if r is None:
            raise SystemExit(f"{h['video_id']} not in {pools[sp]['path']}")
        t, _ = parse_vid(h["video_id"])
        staged = os.path.join(work, "videos", sp, t, h["video_id"] + ".mp4")
        sha_ok = None
        if os.path.isfile(staged) and h.get("sha256"):
            sha_ok = hashlib.sha256(open(staged, "rb").read()).hexdigest() == h["sha256"]
        rows.append({**base, "pool": sp, "no_pool": False, "pool_scores": pools[sp]["path"], "pool_md5": pools[sp]["md5"],
                     "k": r["k"], "score": r["score"], "tie_key": r.get("tie_key"), "seed_scores": r.get("seed_scores"),
                     "vone_seeds": r.get("vone_seeds"), "n_in_task": r.get("n_in_task"), "pool_missing": r.get("missing"),
                     "frames": r.get("frames"), "geophys": r.get("geophys"), "scored_at": r.get("scored_at"),
                     "staged_sha256_ok": sha_ok})
    return rows


def cmd_h300(a):
    rows = h300_rows(a.config, a.h300)
    bad = [r["video_id"] for r in rows if r.get("staged_sha256_ok") is False]
    if not bad:                     # a staged clip whose bytes differ from the rated clip: no score file, exit 5
        wlines(score_path("h300", a.config), rows)
    res = {"scores": score_path("h300", a.config), "rows": len(rows), "with_score": sum(r["score"] is not None for r in rows),
           "no_pool": sum(r["no_pool"] for r in rows),
           "by_pool": {sp: sum(r["pool"] == sp for r in rows) for sp in ("sel", "t2vsel")},
           "sha256_checked": sum(r.get("staged_sha256_ok") is not None for r in rows), "sha256_mismatch": len(bad),
           "sha256_mismatch_examples": bad[:3],
           "pool_md5": sorted({(r["pool"], r["pool_md5"]) for r in rows if r["pool"]})}
    print(json.dumps(res))
    if bad:
        sys.exit(5)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, split=True, frames=False, device=False):
        p = sub.add_parser(name)
        if split:
            p.add_argument("--split", required=True, choices=SPLITS)
        if frames:
            p.add_argument("--frames", default="first60", choices=FRAMES)
        if device:
            p.add_argument("--device", default="cuda")
        return p
    add("plan")
    p = add("stage")
    p.add_argument("--candidates", default=None, help="piq: <scenario>/candidate_XXX.mp4 (default %s)" % PIQ_DIR)
    p = add("jobs", split=False)
    p.add_argument("--configs", nargs="+", required=True, choices=list(ALLCFG))
    p.add_argument("--vone_seeds", default=None, help="VOneNet seeds, e.g. 0-7 (default $E7D_VONE_SEEDS or 0)")
    p = add("extract", frames=True, device=True)
    p.add_argument("--store", required=True, help="backbone:prep, e.g. dinov3:direct")
    p.add_argument("--vone_seed", type=int, default=None, help="VOneNet only: seed (default 0)")
    p = add("vcheck", frames=True, device=True)
    p.add_argument("--store", required=True)
    p.add_argument("--vone_seed", type=int, default=None)
    p.add_argument("--n", type=int, default=16)
    p = add("gate", split=False)
    p.add_argument("--vone_seeds", default=None)
    p.add_argument("--out", default=None)
    p = add("signals", frames=True, device=True)
    p.add_argument("--backbone", required=True, choices=["dinov3", "dinov2"])
    p.add_argument("--shard", default="0/1")
    p = add("combine", frames=True)
    p.add_argument("--config", required=True, choices=list(CONFIGS))
    p.add_argument("--vone_seeds", default=None)
    p = add("selfcheck", frames=True, device=True)
    p.add_argument("--config", required=True, choices=list(CONFIGS))
    p.add_argument("--tasks", type=int, default=2)
    p = add("primary", split=False)
    p.add_argument("--choice", default=os.path.join(PV, "exp", "results", "EXP-007d", "config_choice.json"))
    p = add("h300", split=False)
    p.add_argument("--config", required=True, choices=list(CONFIGS))
    p.add_argument("--h300", default=H300_LIST)
    p = add("check", split=False, device=True)
    p.add_argument("--members", default=None, help="unpacked members.tar.gz (released member arrays)")
    p.add_argument("--candidates", default=None, help="<scenario>/candidate_XXX.mp4 (the 3,168 MAGI-1 videos)")
    p.add_argument("--skip_compare", action="store_true")
    p.add_argument("--out", default=None)
    a = ap.parse_args()
    {"plan": cmd_plan, "stage": cmd_stage, "jobs": cmd_jobs, "extract": cmd_extract, "signals": cmd_signals,
     "combine": cmd_combine, "selfcheck": cmd_selfcheck, "primary": cmd_primary, "check": cmd_check,
     "gate": cmd_gate, "vcheck": cmd_vcheck, "h300": cmd_h300}[a.cmd](a)


if __name__ == "__main__":
    main()
