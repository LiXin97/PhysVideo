"""Synthetic two-ball side-view clips for unit tests of the m-new tracker (no Blender; discs with shading, a textured
background, anti-aliasing). Test fixtures only: never used for tuning thresholds."""
import cv2
import numpy as np

W, H, N, FPS = 832, 480, 81, 16


def _bg(seed=0):
    rng = np.random.default_rng(seed)
    y = np.linspace(90, 140, H, dtype=np.float32)[:, None] * np.ones((1, W), np.float32)
    tex = cv2.GaussianBlur(rng.normal(0, 6, (H, W)).astype(np.float32), (0, 0), 6)
    bg = np.stack([y * 0.8 + tex, y * 0.9 + tex, y + tex], -1)
    cv2.rectangle(bg, (60, 330), (770, 420), (110, 150, 190), -1)       # a table-like band
    return bg


def disc(img, cx, cy, r, grey=205.0):
    S = 4
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    y0, y1, x0, x1 = int(max(0, cy - r - 3)), int(min(H, cy + r + 4)), int(max(0, cx - r - 3)), int(min(W, cx + r + 4))
    if y1 <= y0 or x1 <= x0:
        return
    cov = np.zeros((y1 - y0, x1 - x0), np.float32)
    for a in range(S):
        for b in range(S):
            px = xx[y0:y1, x0:x1] + (a + 0.5) / S - 0.5
            py = yy[y0:y1, x0:x1] + (b + 0.5) / S - 0.5
            cov += ((px - cx) ** 2 + (py - cy) ** 2 <= r * r)
    cov /= S * S
    sh = 0.65 + 0.35 * np.clip(1 - np.hypot((xx[y0:y1, x0:x1] - cx + 0.35 * r) / r, (yy[y0:y1, x0:x1] - cy + 0.35 * r) / r), 0, 1)
    val = (grey * sh)[..., None] * np.ones(3, np.float32)
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - cov[..., None]) + val * cov[..., None]


def collision_clip(path, r1=12.0, r2=13.0, x1=120.0, x2=420.0, v1=9.0, t_hit=30, e=0.7, y=300.0, seed=0, mutate=None):
    """Ball 1 slides right and hits ball 2 at frame t_hit (1-D elastic-ish, equal masses scaled by radius^3)."""
    m1, m2 = r1 ** 3, r2 ** 3
    # position of ball1 so that contact happens at t_hit: x1 + v1 * t_hit = x2 - (r1 + r2)
    x1 = x2 - (r1 + r2) - v1 * t_hit
    v1p = (m1 - e * m2) / (m1 + m2) * v1
    v2p = m1 * (1 + e) / (m1 + m2) * v1
    bg = _bg(seed)
    frames, truth = [], []
    for t in range(N):
        if t <= t_hit:
            a, b = x1 + v1 * t, x2
        else:
            a, b = x2 - (r1 + r2) + v1p * (t - t_hit), x2 + v2p * (t - t_hit)
        img = bg.copy()
        balls = [(a, y, r1), (b, y, r2)]
        if mutate:
            balls = mutate(t, balls, img)
        for (cx, cy, r) in balls:
            disc(img, cx, cy, r)
        frames.append(np.clip(img, 0, 255).astype(np.uint8))
        truth.append([(cx, cy, r) for cx, cy, r in balls])
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in frames:
        vw.write(f)
    vw.release()
    return truth, dict(v1=v1, v1p=v1p, v2p=v2p, t_hit=t_hit)
