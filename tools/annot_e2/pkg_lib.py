"""Helpers shared by the v0.7 annotation packs (click page tools/annot_e2/page): one clip -> clips/<code>.mp4 + sprites/<code>.jpg (even frames 0,2,..,80)
+ sprites_odd/<code>.jpg (odd frames 1,3,..,79; two strips because one 81-frame strip is 38,880 px high, over the ~32,767 px source-image limit of Firefox / Safari)."""
import json, os, shutil, subprocess


def atomic(path, text):
    open(path + ".tmp", "w", encoding="utf-8").write(text); os.replace(path + ".tmp", path)


def add_clip(dst, code, src_mp4, frames=81):
    for d in ("clips", "sprites", "sprites_odd"): os.makedirs(f"{dst}/{d}", exist_ok=True)
    c = f"{dst}/clips/{code}.mp4"
    if not os.path.exists(c): shutil.copy2(src_mp4, c)
    for sub, sel, n in (("sprites", "not(mod(n\\,2))", (frames + 1) // 2), ("sprites_odd", "mod(n\\,2)", frames // 2)):
        out = f"{dst}/{sub}/{code}.jpg"
        if not os.path.exists(out):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", c, "-vf", f"select='{sel}',tile=1x{n}", "-frames:v", "1", "-q:v", "3", out + ".tmp.jpg"], check=True)
            os.replace(out + ".tmp.jpg", out)


def item(code, visible_task, batch=1):
    """items.json row (what the page shows: no group / arm / verdict / target / task text)."""
    r = visible_task["render"]
    return {"item_code": code, "clip": f"clips/{code}.mp4", "phenomenon": visible_task["phenomenon"], "objects": visible_task["objects"], "fps": r["fps"], "frames": r["frames"],
            "resolution": r["resolution"], "batch": batch, "sprite": f"sprites/{code}.jpg", "sprite_odd": f"sprites_odd/{code}.jpg", "sprite_frames": list(range(0, r["frames"], 2)), "tile": r["resolution"]}


def write_items(dst, items, page):
    atomic(f"{dst}/items.json", json.dumps(items, ensure_ascii=False, indent=0))
    atomic(f"{dst}/items.js", "window.ITEMS = " + json.dumps(items, ensure_ascii=False) + ";\n")
    shutil.copy2(page, f"{dst}/index.html")
