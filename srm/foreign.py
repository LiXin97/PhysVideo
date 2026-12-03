"""Foreign-clip preprocessing (EXP-009 Seedance, D-093 / docs/exp009_seedance/RECEIVE.md §4) onto the measurer's canvas.
Opt-in only: nothing on the default path (T-render, T-measure, T-gate, scorer, agent loop) calls this module.

  space: scale proportionally to height 480 (1280x720 -> 853x480; if that is narrower than 832, to width 832 instead),
         then centre-crop to 832x480 (x0 = (853 - 832) // 2 = 10: 10 px off the left, 11 off the right); square pixels.
  time:  native frame rate kept (no resampling); the first keep_frames(fps) frames are kept = the frames whose time
         k / fps <= 5.0 s, the span of the 16 fps / 81-frame clips (RECEIVE "first 5.0625 s"; 121 at 24 fps, 81 at 16);
         a shorter clip is kept whole and its length recorded.
  codec: H.264 crf 12, preset medium, yuv420p (as render_blender.write_mp4); audio, subtitles and metadata dropped.
The measurer / gate then get the new file plus "fps" (items.jsonl), e.g. python -m srm.measure --fps 24.
ffmpeg: imageio_ffmpeg.get_ffmpeg_exe() (nodes have no ffmpeg on PATH), else ffmpeg on PATH (controller).

CLI: python -m srm.foreign --items in.jsonl --out_dir DIR --out_items out.jsonl [--fps F]
     in rows {"video_id", "path", "task"[, "fps"]} -> DIR/<video_id>.mp4 and out rows {"video_id", "path", "task",
     "fps", "frames", "prep": {...}}; resumable (rows already in out.jsonl with an existing file are kept).
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess

from .consts import FPS, FRAMES, HEIGHT, WIDTH

CRF = 12


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 -- fall back to PATH (controller)
        p = shutil.which("ffmpeg")
        if p:
            return p
        raise RuntimeError("no ffmpeg: install imageio-ffmpeg or put ffmpeg on PATH")


def _half_up(x):
    return int(math.floor(x + 0.5))


def keep_frames(fps):
    """frames with k / fps <= (FRAMES - 1) / FPS = 5.0 s: 81 at 16 fps, 121 at 24, 151 at 30."""
    return 1 + int(math.floor((FRAMES - 1) * fps / FPS + 1e-9))


def probe(path):
    """stream facts from ffmpeg's log (no ffprobe on the nodes); every frame is decoded (frame count from -progress:
    ffmpeg 7 reports no frame count with -c copy) and decoder error lines are collected."""
    cmd = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", path, "-map", "0:v:0", "-f", "null", "-progress", "pipe:1", "-"]
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    err = p.stderr
    out = {"path": path, "ok": p.returncode == 0, "returncode": p.returncode}
    line = next((ln for ln in err.splitlines() if re.search(r"Stream #\S+.*Video:", ln)), None)
    if line is None:
        out.update(ok=False, error="no video stream", log_tail=err[-400:])
        return out
    m = re.search(r"Video: (\w+)", line)
    out["codec"] = m.group(1) if m else None
    m = re.search(r", (\d{2,5})x(\d{2,5})", line)
    out["width"], out["height"] = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    m = re.search(r"SAR (\d+):(\d+) DAR (\d+):(\d+)", line)
    out["sar"], out["dar"] = (f"{m.group(1)}:{m.group(2)}", f"{m.group(3)}:{m.group(4)}") if m else (None, None)
    m = re.search(r"([\d.]+)(k?) fps", line)
    t = re.search(r"([\d.]+)(k?) tbr", line)
    for key, mm in (("fps", m), ("tbr", t)):
        out[key] = (float(mm.group(1)) * (1000 if mm.group(2) else 1)) if mm else None
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    out["duration_s"] = (int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))) if m else None
    fr = re.findall(r"^frame=\s*(\d+)", p.stdout, re.M)
    out["frames"] = int(fr[-1]) if fr else None
    m = re.search(r", (yuv\w+|rgb\w+|gray\w*|nv12)", line)
    out["pix_fmt"] = m.group(1) if m else None
    out["audio"] = bool(re.search(r"Stream #\S+.*Audio:", err))
    out["decode_errors"] = [ln for ln in err.splitlines() if re.search(r"error|corrupt|invalid", ln, re.I)][:10]
    if out["fps"] and out["duration_s"] and out["frames"]:
        out["vfr_suspect"] = abs(out["frames"] - out["duration_s"] * out["fps"]) > 1.5
    return out


def canvas_filter(w, h, out_w=WIDTH, out_h=HEIGHT):
    """ffmpeg -vf for: scale to height out_h keeping the aspect (to width out_w if that is narrower), centre crop."""
    sw, sh = _half_up(w * out_h / h), out_h
    if sw < out_w:
        sw, sh = out_w, _half_up(h * out_w / w)
    x0, y0 = (sw - out_w) // 2, (sh - out_h) // 2
    flags = "area" if sh < h else "bicubic"
    return f"scale={sw}:{sh}:flags={flags},crop={out_w}:{out_h}:{x0}:{y0},setsar=1", {"scaled": [sw, sh], "crop_xy": [x0, y0]}


def prep(src, dst, fps=None):
    """src clip -> dst 832x480 clip at the native rate, first keep_frames(fps) frames. Returns the record."""
    info = probe(src)
    if not info.get("ok"):
        raise RuntimeError(f"cannot read {src}: {info.get('error') or info.get('log_tail')}")
    fps = fps or info["fps"]
    n_keep = min(info["frames"], keep_frames(fps))
    vf, geo = canvas_filter(info["width"], info["height"])
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = dst + ".part.mp4"
    cmd = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-y", "-v", "error", "-i", src, "-map", "0:v:0", "-an", "-sn", "-dn",
           "-map_metadata", "-1", "-vf", vf, "-frames:v", str(n_keep), "-fps_mode", "passthrough",
           "-c:v", "libx264", "-crf", str(CRF), "-preset", "medium", "-pix_fmt", "yuv420p", tmp]
    subprocess.run(cmd, check=True, capture_output=True)
    os.replace(tmp, dst)
    oi = probe(dst)
    if (oi.get("width"), oi.get("height"), oi.get("frames")) != (WIDTH, HEIGHT, n_keep):
        raise RuntimeError(f"prep check failed for {dst}: {oi}")
    return {"src": src, "dst": dst, "fps": fps, "frames": n_keep, "src_frames": info["frames"],
            "src_size": [info["width"], info["height"]], "src_fps": info["fps"], "src_sar": info["sar"],
            "vfr_suspect": info.get("vfr_suspect"), "filter": vf, **geo, "crf": CRF, "ffmpeg": ffmpeg_exe(),
            "short_clip": info["frames"] < keep_frames(fps)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_items", required=True)
    ap.add_argument("--fps", type=float, default=None, help="override; default: the item's 'fps', else the clip's")
    a = ap.parse_args(argv)
    done = {}
    if os.path.exists(a.out_items):
        for ln in open(a.out_items):
            if ln.strip():
                r = json.loads(ln)
                if os.path.exists(r["path"]):
                    done[r["video_id"]] = r
    rows = []
    for ln in open(a.items):
        if not ln.strip():
            continue
        it = json.loads(ln)
        if it["video_id"] in done:
            rows.append(done[it["video_id"]])
            continue
        dst = os.path.join(a.out_dir, it["video_id"] + ".mp4")
        rec = prep(it["path"], dst, a.fps or it.get("fps"))
        rows.append({**{k: v for k, v in it.items() if k not in ("path", "fps")}, "path": dst, "fps": rec["fps"],
                     "frames": rec["frames"], "prep": rec})
        with open(a.out_items + ".tmp", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(a.out_items + ".tmp", a.out_items)
    with open(a.out_items + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(a.out_items + ".tmp", a.out_items)
    print(json.dumps({"prepped": len(rows), "out_items": a.out_items}))


if __name__ == "__main__":
    main()
