"""Frame grids for the model judges of EXP-006d / EXP-003c (CPU only, ffmpeg + PIL; no measurement is read).
grid_images(path, n_frames=8, rows=2, cols=4): frames evenly spaced over the whole clip (np.linspace(0, N-1, n)
rounded), tiled rows x cols per image with the frame number in the top-left corner; n_frames > rows*cols gives
several images (EXP-003c: 16 frames -> 2 images). Returns a list of PIL images; data_url() makes a JPEG data URL.
"""
import base64
import io
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TILE_W = 416          # 832x480 source -> 416x240 tiles (runtime knob: resolution)


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=width,height,nb_read_packets", "-of", "json", path],
                         check=True, capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"]), int(s["nb_read_packets"])


def read_frames(path, tile_w=TILE_W):
    w, h, _ = probe(path)
    th = int(round(h * tile_w / w / 2)) * 2
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", "scale=%d:%d" % (tile_w, th),
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, th, tile_w, 3)


def grid_images(path, n_frames=8, rows=2, cols=4, tile_w=TILE_W):
    fr = read_frames(path, tile_w)
    idx = np.linspace(0, len(fr) - 1, n_frames).round().astype(int)
    font = ImageFont.load_default(size=22)
    th, tw = fr.shape[1:3]
    per = rows * cols
    ims = []
    for s in range(0, n_frames, per):
        im = Image.new("RGB", (cols * tw, rows * th), (0, 0, 0))
        d = ImageDraw.Draw(im)
        for j, i in enumerate(idx[s:s + per]):
            x, y = (j % cols) * tw, (j // cols) * th
            im.paste(Image.fromarray(fr[i]), (x, y))
            lab = "#%d" % i
            bx = d.textbbox((x + 4, y + 2), lab, font=font)
            d.rectangle((bx[0] - 3, bx[1] - 2, bx[2] + 3, bx[3] + 2), fill=(0, 0, 0))
            d.text((x + 4, y + 2), lab, fill=(255, 255, 0), font=font)
        ims.append(im)
    return ims, idx.tolist(), len(fr)


def data_url(im, quality=90):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
