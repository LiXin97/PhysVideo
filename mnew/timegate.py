"""Independent temporal gate for m-new (EXP-074): object persistence, identity continuity, duplicate / split, out of
frame. Works on the tracker output only; "the trajectory fits" is not a content-integrity test here.
Thresholds are fixed constants, set on the tuning set only and frozen with the candidate code.

A ball that leaves through the border (last seen within `exit_r` radii of it) is an exit, not a failure: its track ends
there. The same ball vanishing in mid-frame is `vanished`. Exits are reported in `events` for the caller, whose window
decides whether an exit matters. `window=(t0, t1)` restricts every check to frames t0 <= t < t1 and, because the caller
says it needs those frames, an exit before t1 is an out_of_frame failure (without a window an exit only ends the track)."""
import numpy as np

VERSION = "mnew-gate-0.3"
PARAMS = dict(
    min_presence=0.85,      # fraction of window frames (before an exit) each ball must be tracked in
    max_gap=4,              # longest allowed run of missing frames
    max_jump_r=3.5,         # centre jump per frame in radii (identity continuity)
    min_sup_pin=0.5,        # edge support of the circle at the clip-level radius
    max_lowsup_frac=0.25,   # share of window frames allowed below it
    max_r_cv=0.2,           # coefficient of variation of the radius inside the window
    extra_frames=3,         # frames with an unassigned ball-like candidate => duplicate / split
    exit_r=2.5,             # last seen within this many radii of the border => exit
    size_tau=0.15,          # |log((r1/r2)/(d1/d2))| above this => size_ratio_mismatch (whitelist only)
    exch_ratio=0.5,         # identity_exchange: cross / self displacement of the two balls between consecutive sightings
    exch_min_r=1.5,         # ... only when the self displacement exceeds this many (r1 + r2)
    border_r=0.5,           # centre closer than this many radii to the border => out_of_frame (inside the window)
)


def _runs(missing):
    best = cur = 0
    for m in missing:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def object_events(tracks, ids, n, size, gone, p=PARAMS):
    """Per object: first frame of the absorbing 'gone' state and whether the last sighting was at the border."""
    W, H = size
    ev = {}
    for oid in ids:
        tr = tracks.get(oid, [])
        g = gone.get(oid)
        if not tr:
            ev[oid] = {"gone_t": 0, "exit": False, "last_t": None}
            continue
        last = tr[-1]
        m = p["exit_r"] * last["r"]
        near = last["cx"] < m or last["cx"] > W - m or last["cy"] < m or last["cy"] > H - m
        ev[oid] = {"gone_t": g, "exit": bool(g is not None and near), "last_t": last["t"]}
    return ev


def _exchange(tracks, ids, t0, t1, p):
    """Two balls that trade places between consecutive sightings (each lands where the other was) is not a collision: in a
    collision they stay in contact, so the cross displacement is about r1 + r2 while each ball's own displacement is small."""
    if len(ids) != 2:
        return None
    A = {c["t"]: c for c in tracks.get(ids[0], []) if t0 <= c["t"] < t1}
    B = {c["t"]: c for c in tracks.get(ids[1], []) if t0 <= c["t"] < t1}
    ts = sorted(set(A) & set(B))
    for a, b in zip(ts[:-1], ts[1:]):
        if b - a > 3:
            continue
        d = lambda u, v: np.hypot(u["cx"] - v["cx"], u["cy"] - v["cy"])
        own = d(A[b], A[a]) + d(B[b], B[a])
        cross = d(A[b], B[a]) + d(B[b], A[a])
        if own > p["exch_min_r"] * (A[a]["r"] + B[a]["r"]) and cross < p["exch_ratio"] * own:
            return b
    return None


def temporal_gate(tracks, ids, n, size, fps, extras=None, gone=None, window=None, p=PARAMS, size_lr=None):
    W, H = size
    t0, t1 = window if window else (0, n)
    t1 = min(t1, n)
    ev = object_events(tracks, ids, n, size, gone or {}, p)
    reasons = []
    for oid in ids:
        tr = [c for c in tracks.get(oid, []) if t0 <= c["t"] < t1]
        if not tr:
            reasons.append(f"missing_object:{oid}")
            continue
        end = t1
        g = ev[oid]["gone_t"]
        if g is not None and ev[oid]["exit"]:
            if window is None:
                end = min(t1, g)                      # whole-clip default: an exit just ends the track
            elif g < t1:
                reasons.append(f"out_of_frame:{oid}@{g}")   # the caller's window still needs this object
        have = np.zeros(n, bool)
        for c in tr:
            have[c["t"]] = True
        span = max(1, end - t0)
        if have[t0:end].sum() / span < p["min_presence"]:
            reasons.append(f"vanished:{oid}" if ev[oid]["gone_t"] is not None and not ev[oid]["exit"] else f"presence_low:{oid}")
        if _runs(~have[t0:end]) > p["max_gap"]:
            reasons.append(f"long_gap:{oid}")
        rr = np.array([c.get("r_raw", c["r"]) for c in tr])
        if rr.std() / max(rr.mean(), 1e-6) > p["max_r_cv"]:
            reasons.append(f"radius_unstable:{oid}")
        for a, b in zip(tr[:-1], tr[1:]):
            dt = b["t"] - a["t"]
            if np.hypot(b["cx"] - a["cx"], b["cy"] - a["cy"]) / (0.5 * (a["r"] + b["r"])) > p["max_jump_r"] * dt:
                reasons.append(f"identity_jump:{oid}@{b['t']}")
                break
        # appearance at the pinned radius: a ball swapped for a different-sized one stops fitting the clip-level circle
        lowsup = np.mean([c.get("sup_pin", 1.0) < p["min_sup_pin"] for c in tr])
        if lowsup > p["max_lowsup_frac"]:
            reasons.append(f"appearance_mismatch:{oid}")
        for c in tr:
            m = p["border_r"] * c["r"]
            if c["cx"] < m or c["cx"] > W - m or c["cy"] < m or c["cy"] > H - m:
                reasons.append(f"out_of_frame:{oid}@{c['t']}")
                break
    tx = _exchange(tracks, ids, t0, t1, p)
    if tx is not None:
        reasons.append(f"identity_exchange@{tx}")
    if size_lr is not None and abs(size_lr) > p["size_tau"]:
        reasons.append(f"size_ratio_mismatch:{size_lr:+.3f}")
    if extras is not None and sum(1 for t, e in enumerate(extras) if e and t0 <= t < t1) >= p["extra_frames"]:
        reasons.append("duplicate_or_split")
    return {"pass": not reasons, "reasons": reasons, "version": VERSION, "window": [t0, t1], "events": ev, "params": p}
