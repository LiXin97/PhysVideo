"""Tracker behaviour on synthetic clips (EXP-074, detection / tracking / temporal gate part)."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from mnew import synth, tracking  # noqa: E402

OBJ = [{"id": "ball1", "query": "ball (incoming)", "diameter_m": 0.24}, {"id": "ball2", "query": "ball (struck)", "diameter_m": 0.26}]


def _run(mutate=None, **kw):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "c.mp4")
        truth, info = synth.collision_clip(p, mutate=mutate, **kw)
        return tracking.track(p, OBJ, render={"fps": 16, "frames": 81}), truth, info


def _err(res, truth, oid, k):
    return [np.hypot(c["cx"] - (truth[c["t"]][k][0] + 0.5), c["cy"] - (truth[c["t"]][k][1] + 0.5)) for c in res["tracks"][oid]]


def test_clean_clip_tracks_both_balls_and_passes_gate():
    res, truth, _ = _run()
    assert res["gate"]["pass"], res["gate"]["reasons"]
    for k, oid in enumerate(("ball1", "ball2")):
        e = _err(res, truth, oid, k)
        assert len(e) >= 76 and np.percentile(e, 90) < 1.0, (oid, len(e), np.percentile(e, 90))


def test_roles_follow_motion_not_position():
    res, _, _ = _run()
    assert res["tracks"]["ball1"][0]["cx"] < res["tracks"]["ball2"][0]["cx"]
    assert res["diag"]["role"] == {"A": "ball1", "B": "ball2"}


def test_missing_event_gate_does_not_invent_objects():
    def hide(t, balls, img):          # ball 2 disappears from frame 40 on, in mid-frame
        return balls[:1] + [(-500.0, -500.0, balls[1][2])] if t >= 40 else balls
    res, _, _ = _run(mutate=hide)
    assert not res["gate"]["pass"]


def test_duplicate_object_is_flagged():
    def dup(t, balls, img):           # a third, ball-like circle that moves through the view (static scenery is background)
        if 10 <= t < 50:
            synth.disc(img, 560.0 + 2.0 * t, 300.0 + 0.5 * t, 12.5)
        return balls
    res, _, _ = _run(mutate=dup)
    assert not res["gate"]["pass"]
