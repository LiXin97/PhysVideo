"""Task E v0.6 package (docs/ANNOTATION.md top section): ANNOT-E2 = 300 delivered clips of test2 (EXP-034, 150 tasks) of
A-locked (arm restricted) and sim_only (D-199 v2 re-pick), + the 20 G1 anchors of ANNOT-E (A01-A10, A12-A21, same clips, same codes) + 10 practice
clips. Same click page / sprites / items format as tools/annot_e (page copied from tools/annot_e/page/index.html).
Blinding: opaque item codes F001-F300 = position in ONE global random order (default_rng(4772) permutation of the 300 clips sorted by (task, arm); the same
task never sits on adjacent positions; both annotators click in this order); codes and clip files carry no task / arm / re-render information.
Key (research only, NEVER in the package): exp/results/ANNOT-E2/key.jsonl  item_code -> (task, arm, rerender, video_id, sha256, ...).
Re-rendered clips: --rerender_dir/<video_id>.mp4 for each clip the inventory lacks (tools/annot_e2/e2_inventory.py); a clip with neither a synced copy
nor a re-render is listed in exp/results/ANNOT-E2/unrenderable.json and the package is NOT built unless --allow_missing (then those tasks drop out of both arms).
Practice P11-P20 (P01-P08 are retired / used in ANNOT-E): EXP-002 test sim_only pool clips (the R3 pool, CK/EXP-024/r3/sim_only_pool_clips.tar) judged pass
by m0.1.4 + g0.1 in the R3 offline re-measurement (r3b_reselect_m014_offline.json), on EXP-002 test tasks (not test2); single-phenomenon: one clip per
phenomenon (5), compound: 5 clips of collision_projectile; each on a different task, default_rng(4772+1) permutation of the eligible clips sorted by clip id.
Idempotent per call: rewrites the package from scratch (clips are copied by content, sha256 recorded). Run make_sprites.py on the package afterwards.
usage: python3 tools/annot_e2/e2_pack.py [--pkg CK/ANNOT-E2/package] [--rerender_dir CK/ANNOT-E2/rerender] [--allow_missing]"""
import argparse
import collections
import hashlib
import json
import os
import shutil
import tarfile

import numpy as np

PV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
OUT = f"{PV}/exp/results/ANNOT-E2"
OLD = f"{CK}/ANNOT-E/package"
SEED = 4772
POOL_TAR = f"{CK}/EXP-024/r3/sim_only_pool_clips.tar"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
sha = lambda b: hashlib.sha256(b).hexdigest()


def atomic(path, data, mode="w"):
    with open(path + ".tmp", mode) as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def objects(vis):
    return [{"id": o["id"], "query": o.get("query"), "diameter_m": o.get("diameter_m")} for o in vis["objects"]]


def read_members(tar_paths, wanted):
    """{(tar basename key): bytes} for members whose basename is in wanted (a dict name -> tar)."""
    out = {}
    by_tar = collections.defaultdict(set)
    for n, t in wanted.items():
        by_tar[t].add(n)
    for t, names in by_tar.items():
        with tarfile.open(t) as tf:
            for m in tf:
                b = os.path.basename(m.name)
                if b in names and b not in out:
                    out[b] = tf.extractfile(m).read()
    return out


def adjacent_fix(order, task_of):
    order = list(order)
    for i in range(1, len(order)):
        if task_of[order[i]] == task_of[order[i - 1]]:
            for j in range(i + 1, len(order)):
                if task_of[order[j]] != task_of[order[i - 1]] and (j + 1 >= len(order) or task_of[order[j + 1]] != task_of[order[i]]):
                    order[i], order[j] = order[j], order[i]
                    break
            else:
                raise SystemExit(f"cannot separate same-task clips at position {i}")
    assert all(task_of[order[i]] != task_of[order[i + 1]] for i in range(len(order) - 1))
    return order


def practice_rows():
    r3 = json.load(open(f"{PV}/exp/results/EXP-024/r3/r3b_reselect_m014_offline.json"))["per_task"]
    names = collections.defaultdict(list)
    with tarfile.open(POOL_TAR) as tf:
        for m in tf:
            names[m.name.rsplit("-sim_only-", 1)[0]].append(m.name[:-4])
    elig = []
    for t, info in sorted(r3.items()):
        vids = sorted(names.get(t, []), key=lambda v: int(v.rsplit("-v", 1)[1]))
        if len(vids) != info["n_clips"] or not vids:
            continue
        for v, ok in zip(vids, info["clip_pass"]):
            if ok:
                elig.append({"clip_id": f"ctl__{v}", "video_id": v, "task_id": t, "phenomenon": info["phenomenon"]})
    rng = np.random.default_rng(SEED + 1)
    picked, used = [], set()
    for ph in ("freefall", "projectile", "bounce", "pendulum", "collision", "collision_projectile", "collision_projectile",
               "collision_projectile", "collision_projectile", "collision_projectile"):
        pool = sorted((e for e in elig if e["phenomenon"] == ph and e["task_id"] not in used), key=lambda e: e["clip_id"])
        pick = pool[int(rng.permutation(len(pool))[0])]
        picked.append(pick)
        used.add(pick["task_id"])
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default=f"{CK}/ANNOT-E2/package")
    ap.add_argument("--rerender_dir", default=f"{CK}/ANNOT-E2/rerender")
    ap.add_argument("--allow_missing", action="store_true")
    a = ap.parse_args()
    inv = json.load(open(f"{PV}/exp/results/EXP-034/e2_inventory.json"))["rows"]
    os.makedirs(OUT, exist_ok=True)
    rows, unrender = [], []
    for r in sorted(inv, key=lambda r: (r["task_id"], r["arm"])):
        r = dict(r)
        rp = f"{a.rerender_dir}/{r['video_id']}.mp4"
        if r["sha_ok"]:
            r["rerender"] = False
        elif os.path.isfile(rp):
            r["rerender"] = True
        else:
            unrender.append((r["arm"], r["task_id"], r["video_id"]))
            continue
        rows.append(r)
    atomic(f"{OUT}/unrenderable.json", json.dumps({"n": len(unrender), "clips": unrender}, indent=1))
    if unrender and not a.allow_missing:
        raise SystemExit(f"{len(unrender)} clips have neither a synced copy nor a re-render: {unrender}")
    drop = {r[1] for r in unrender}
    rows = [r for r in rows if r["task_id"] not in drop]       # a task lacking one arm's clip drops out of both arms
    # clip bytes
    want = {r["video_id"] + ".mp4": r["tar"] for r in rows if not r["rerender"]}
    data = read_members(None, want)
    for r in rows:
        if r["rerender"]:
            data[r["video_id"] + ".mp4"] = open(f"{a.rerender_dir}/{r['video_id']}.mp4", "rb").read()
        else:
            assert sha(data[r["video_id"] + ".mp4"]) == r["render_sha256"], r["video_id"]
    # blinded order
    task_of = {i: r["task_id"] for i, r in enumerate(rows)}
    order = adjacent_fix(np.random.default_rng(SEED).permutation(len(rows)).tolist(), task_of)
    if os.path.isdir(a.pkg):
        shutil.rmtree(a.pkg)
    os.makedirs(f"{a.pkg}/clips")
    shutil.copy2(f"{PV}/tools/annot_e/page/index.html", f"{a.pkg}/index.html")
    key, items = [], []
    # batch 0: practice
    prac = practice_rows()
    pdata = {}
    with tarfile.open(POOL_TAR) as tf:
        for m in tf:
            if m.name[:-4] in {p["video_id"] for p in prac}:
                pdata[m.name[:-4]] = tf.extractfile(m).read()
    for n, p in enumerate(prac):
        code = f"P{11 + n}"
        vis = json.load(open(f"{PV}/data/physspec/v1/visible/test/{p['task_id']}.json"))
        atomic(f"{a.pkg}/clips/{code}.mp4", pdata[p["video_id"]], "wb")
        items.append({"item_code": code, "clip": f"clips/{code}.mp4", "phenomenon": p["phenomenon"], "objects": objects(vis), "fps": vis["render"]["fps"],
                      "frames": vis["render"]["frames"], "resolution": vis["render"]["resolution"], "batch": 0, "practice": True})
        key.append({"item_code": code, "group": "practice", **p, "sha256": sha(pdata[p["video_id"]]), "compound": p["phenomenon"] == "collision_projectile"})
    # batch 1: the 20 anchors, same codes / clips as ANNOT-E
    old_items = {it["item_code"]: it for it in json.load(open(f"{OLD}/items.json"))}
    old_key = [r for r in jl(f"{PV}/exp/results/ANNOT-E/key.jsonl") if r["group"] == "A"]
    assert len(old_key) == 20, len(old_key)
    for r in old_key:
        c = r["item_code"]
        shutil.copy2(f"{OLD}/clips/{c}.mp4", f"{a.pkg}/clips/{c}.mp4")
        it = {k: v for k, v in old_items[c].items() if k not in ("sprite", "sprite_frames", "tile")}
        it["batch"] = 1
        items.append(it)
        key.append({"item_code": c, "group": "anchor", "clip_id": r["clip_id"], "task_id": r["task_id"], "phenomenon": r["phenomenon"],
                    "sha256": sha(open(f"{a.pkg}/clips/{c}.mp4", "rb").read())})
    # batch 1 (cont.): 5 compound anchors A22-A26 (10-22): Blender RGB truth clips of EXP-002 c3val (C3-selpool-0120..0159, the physical
    # quantities are known), default_rng(4772) permutation of the sorted ids, first 5; compound anchors are reported separately (not in the 90 % line)
    c3 = sorted(l.strip() for l in open(f"{CK}/EXP-002/c3val/C3val.txt") if l.strip())
    pick_c3 = [c3[i] for i in np.random.default_rng(SEED).permutation(len(c3))[:5]]
    with tarfile.open(f"{CK}/EXP-002/c3val/c3val_out.tar") as tf:
        for n, t in enumerate(pick_c3):
            code = f"A{22 + n}"
            d = tf.extractfile(f"assets/{t}_rgb.mp4").read()
            vis = json.load(open(f"{PV}/data/physspec/v1/visible/{t.split('-')[1]}/{t}.json"))
            atomic(f"{a.pkg}/clips/{code}.mp4", d, "wb")
            items.append({"item_code": code, "clip": f"clips/{code}.mp4", "phenomenon": "collision_projectile", "objects": objects(vis), "fps": vis["render"]["fps"],
                          "frames": vis["render"]["frames"], "resolution": vis["render"]["resolution"], "batch": 1})
            key.append({"item_code": code, "group": "anchor_compound", "clip_id": f"c3val__{t}", "task_id": t, "phenomenon": "collision_projectile",
                        "source": "EXP-002/c3val/c3val_out.tar", "sha256": sha(d)})
    # batch 2: the 300 in the blinded order
    for pos, i in enumerate(order):
        r = rows[i]
        code = f"F{pos + 1:03d}"
        vis = json.load(open(f"{PV}/data/physspec/v1/visible/test2/{r['task_id']}.json"))
        d = data[r["video_id"] + ".mp4"]
        atomic(f"{a.pkg}/clips/{code}.mp4", d, "wb")
        items.append({"item_code": code, "clip": f"clips/{code}.mp4", "phenomenon": r["phenomenon"], "objects": objects(vis), "fps": vis["render"]["fps"],
                      "frames": vis["render"]["frames"], "resolution": vis["render"]["resolution"], "batch": 2})
        key.append({"item_code": code, "group": "E2", "arm": "A_locked" if r["arm"] == "restricted" else "sim_only", "arm_name": r["arm"], "task_id": r["task_id"],
                    "phenomenon": r["phenomenon"], "compound": r["phenomenon"] == "collision_projectile", "video_id": r["video_id"], "episode_id": r["episode_id"],
                    "rerender": r["rerender"], "rerender_sha_equals_original": (sha(d) == r["render_sha256"]) if r["rerender"] else None, "delivered_changed_v2": r["delivered_changed_v2"], "sha256": sha(d), "position": pos + 1})
    atomic(f"{a.pkg}/items.json", json.dumps(items, ensure_ascii=False, indent=0))
    atomic(f"{a.pkg}/items.js", "window.ITEMS = " + json.dumps(items, ensure_ascii=False) + ";\n")
    atomic(f"{OUT}/key.jsonl", "".join(json.dumps(k, ensure_ascii=False) + "\n" for k in key))
    atomic(f"{OUT}/sha256.txt", "".join(f"{k['sha256']}  clips/{k['item_code']}.mp4\n" for k in sorted(key, key=lambda k: k["item_code"])))
    meta = {"seed": SEED, "n_E2": sum(k["group"] == "E2" for k in key), "n_anchor": 20, "n_anchor_compound": 5, "n_practice": len(prac), "n_rerender": sum(r["rerender"] for r in rows),
            "dropped_tasks": sorted(drop), "package": a.pkg}
    atomic(f"{OUT}/meta.json", json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
