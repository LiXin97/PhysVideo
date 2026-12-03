"""ANNOT-E2v7 package = ANNOT-E2 (task E v0.6, same 335 items / clips / item codes / key.jsonl) with the v0.7 page
(event frames -> +-5 frames one by one, tools/annot_e2/page/index.html). New directory; CK/ANNOT-E2/package is not touched.
clips: hard links to the E2 clips (copy if links fail); sprites (even frames) hard-linked; NEW sprites_odd/<code>.jpg = the odd frames
(1,3,...,79) of each clip, one JPEG strip each (<= 40 x 480 = 19,200 px high; a single 81-frame strip would be 38,880 px, over the
~32,767 px source-image limit of Firefox / Safari). items.json / items.js gain "sprite_odd".
usage: python3 tools/annot_e2/e2v7_pack.py"""
import hashlib, json, os, shutil, subprocess, sys
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
SRC = f"{CK}/ANNOT-E2/package"; DST = f"{CK}/ANNOT-E2v7/package"; RES = f"{PV}/exp/results/ANNOT-E2v7"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
def link(a, b):
    if os.path.exists(b): return
    try: os.link(a, b)
    except OSError: shutil.copy2(a, b)
for d in ("clips", "sprites", "sprites_odd"): os.makedirs(f"{DST}/{d}", exist_ok=True)
os.makedirs(RES, exist_ok=True)
items = json.load(open(f"{SRC}/items.json"))
for it in items:
    c = it["item_code"]
    link(f"{SRC}/{it['clip']}", f"{DST}/{it['clip']}"); link(f"{SRC}/{it['sprite']}", f"{DST}/{it['sprite']}")
    out = f"{DST}/sprites_odd/{c}.jpg"
    if not os.path.exists(out):
        n = (it["frames"] - 1) // 2          # odd frames 1..frames-2 (80 frames -> 1..79 = 40)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{DST}/{it['clip']}", "-vf", f"select='mod(n\\,2)',tile=1x{n}", "-frames:v", "1", "-q:v", "3", out + ".tmp.jpg"], check=True)
        os.replace(out + ".tmp.jpg", out)
    it["sprite_odd"] = f"sprites_odd/{c}.jpg"
shutil.copy2(f"{PV}/tools/annot_e2/page/index.html", f"{DST}/index.html")
for fn, txt in (("items.json", json.dumps(items, ensure_ascii=False, indent=0)), ("items.js", "window.ITEMS = " + json.dumps(items, ensure_ascii=False) + ";\n")):
    open(f"{DST}/{fn}.tmp", "w", encoding="utf-8").write(txt); os.replace(f"{DST}/{fn}.tmp", f"{DST}/{fn}")
# analysis-only files stay in exp/results (not in the package): key.jsonl copied from E2 unchanged
for fn in ("key.jsonl", "sha256.txt", "meta.json"):
    shutil.copy2(f"{PV}/exp/results/ANNOT-E2/{fn}", f"{RES}/{fn}")
assert sha(f"{RES}/key.jsonl") == sha(f"{PV}/exp/results/ANNOT-E2/key.jsonl")
print(json.dumps({"items": len(items), "key_sha256": sha(f"{RES}/key.jsonl"), "index_sha256": sha(f"{DST}/index.html")}))
