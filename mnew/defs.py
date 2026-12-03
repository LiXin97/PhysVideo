"""m-new (EXP-074) conventions and measured-quantity definitions. Pure constants/docs; no srm import.

Pixel convention (agreed with tracking.py): continuous image coordinates, pixel (i, j) covers [i, i+1) x [j, j+1),
so a disc's centre is mean(pixel index) + 0.5. x right, y DOWN. r = fitted circle radius in px. t = frame index (0 = first
frame), time = t / fps; fps comes from the whitelist (render.fps), never from a constant.

Roles (whitelist object order and query text): ball1 = incoming ball (moves first), ball2 = struck ball (at rest at frame 0).

Quantities (task-defined, re-implemented here; PLAN sec. 3 item 4 and sec. 2.2, EXP-074 sec. 1 / sec. 2):
  P5  collision             struck_speed_ratio = |v2'| / |v1|     approach_speed_mps = |v1| (m/s)
  C3  collision_projectile  struck_speed_ratio = |vx2'| / |v1|    approach_speed_mps = |v1| (m/s)
  v1 = ball1 speed before contact; v2' = ball2 speed after contact (C3: horizontal speed before it leaves the table edge).
  Metres per pixel = whitelist diameter_m / (2 * median fitted radius) of that ball (balls move in one plane facing the camera).
  Windows exclude the contact frame +/- CONTACT_MARGIN frames; fewer than MIN_FIT_FRAMES frames in a fit window -> unmeasurable.
Pass criterion (EXP-074 sec. 2): a clip is "accurate" only if ALL primary quantities are within 5 % relative of the truth.
"""
VERSION = "m-new-0.0.dev"
PRIMARY = {"collision": ("struck_speed_ratio", "approach_speed_mps"),
           "collision_projectile": ("struck_speed_ratio", "approach_speed_mps")}
FAMILY_OF = {"collision": "P5", "collision_projectile": "C3"}
REL_TOL = 0.05
# tuning knobs: frozen together with the code in freeze.json (set on the tune split only)
PARAMS = {
    "contact_margin": 2,        # frames excluded each side of the contact time
    "min_fit_frames": 4,
    "rest_n": 4,               # struck ball rest position = median of its first rest_n points
    "onset_r": 0.1,
    "onset_min_px": 1.5,
    "onset_k": 2,
    "min_conf": 0.0,            # track points below this confidence are not used in fits (tuned on tune split)
    "edge_drop_r": 0.5,         # C3: ball2 is "off the table" when its centre has dropped this many radii below its rolling line ...
    "edge_drop_k": 2,           # ... for this many consecutive frames
    "frame_margin_r": 1.0,      # ball2 post window stops when its centre is within this many radii of the image border
    "min_r2": 0.0,              # reject linear fits with R^2 below this (0 = off until tuned)
    "shared_scale": True,       # True: one metres/pixel = (d1+d2)/(2(r1+r2)) for both balls (same plane); False: each ball by its own radius
}
