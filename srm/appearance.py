"""Appearance tables of the Blender renderer (PLAN §1.2): appearance keyword -> material spec, colour words, and
`material_spec(appearance, ball)`. Pure Python (no bpy / cv2), so the control machine can use the renderer's own
material parser (EXP-011 harness: material words unchanged). Moved verbatim from render_blender.py, which re-exports
these names; rendering is unchanged."""


BALL_MATS = [  # keyword -> material spec (order matters: first match wins)
    ("glass", {"base": (0.55, 0.85, 0.80), "rough": 0.06, "transmission": 0.92, "ior": 1.5, "coat": 0.5}),
    ("steel", {"base": (0.80, 0.80, 0.82), "rough": 0.07, "metallic": 1.0}),
    ("metal", {"base": (0.70, 0.70, 0.72), "rough": 0.15, "metallic": 1.0}),
    ("wood", {"base": (0.30, 0.14, 0.05), "base2": (0.20, 0.08, 0.03), "rough": 0.30, "coat": 0.6, "tex": "wood"}),
    ("tennis", {"base": (0.62, 0.85, 0.05), "base2": (0.50, 0.72, 0.04), "rough": 0.9, "sheen": 1.0, "tex": "fuzz"}),
    ("basketball", {"base": (0.85, 0.24, 0.03), "rough": 0.6, "tex": "basketball"}),
    ("beach", {"base": (0.92, 0.92, 0.90), "rough": 0.25, "coat": 0.4, "tex": "beach"}),
    ("medicine", {"base": (0.12, 0.08, 0.05), "base2": (0.08, 0.05, 0.03), "rough": 0.75, "tex": "clay"}),
    ("billiard", {"base": (0.90, 0.90, 0.86), "rough": 0.08, "coat": 1.0}),
    ("bowling", {"base": (0.02, 0.05, 0.30), "base2": (0.06, 0.12, 0.45), "rough": 0.10, "coat": 1.0, "tex": "marble"}),
    ("clay", {"base": (0.46, 0.45, 0.43), "base2": (0.38, 0.37, 0.35), "rough": 0.95, "tex": "clay"}),
    ("rubber", {"base": (0.70, 0.03, 0.03), "rough": 0.30, "coat": 0.3}),
]
COLOR_WORDS = {"red": (0.70, 0.03, 0.03), "orange": (0.85, 0.30, 0.03), "yellow": (0.85, 0.75, 0.05),
               "green": (0.08, 0.50, 0.10), "blue": (0.04, 0.12, 0.60), "purple": (0.35, 0.08, 0.50),
               "white": (0.88, 0.88, 0.86), "black": (0.02, 0.02, 0.02), "grey": (0.40, 0.40, 0.40),
               "gray": (0.40, 0.40, 0.40), "brown": (0.35, 0.18, 0.07), "pink": (0.85, 0.35, 0.50)}
GENERIC_MATS = [("metal", {"base": (0.12, 0.12, 0.13), "rough": 0.35, "metallic": 0.9}),
                ("wood", {"base": (0.45, 0.28, 0.14), "base2": (0.36, 0.21, 0.10), "rough": 0.5, "tex": "wood"}),
                ("plastic", {"base": (0.6, 0.6, 0.6), "rough": 0.4}),
                ("stone", {"base": (0.45, 0.44, 0.42), "rough": 0.9, "tex": "clay"}),
                ("concrete", {"base": (0.5, 0.5, 0.48), "rough": 0.9, "tex": "clay"})]


def material_spec(appearance, ball=True):
    a = (appearance or "").lower()
    for kw, spec in (BALL_MATS + GENERIC_MATS if ball else GENERIC_MATS + BALL_MATS):
        if kw in a:
            spec = dict(spec)
            for cw, col in COLOR_WORDS.items():  # explicit colour word overrides the base colour of generic entries
                if cw in a and kw in ("metal", "plastic", "wood", "rubber") and not (kw == "rubber" and cw == "red"):
                    spec["base"] = col
                    spec.pop("base2", None)
            return spec
    for cw, col in COLOR_WORDS.items():
        if cw in a:
            return {"base": col, "rough": 0.35, "coat": 0.2}
    return {"base": (0.55, 0.55, 0.55), "rough": 0.5}
