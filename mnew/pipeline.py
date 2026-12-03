"""m-new end to end: video + whitelist -> {quantities, gate, events, tracks, version}. Tracking and gating are mnew.tracking / mnew.timegate
(line 1); the quantities are mnew.quantities (line 2). Input is the video and the whitelist only."""
from . import quantities, tracking
from .defs import PRIMARY, VERSION


def combine(res, meas, phenomenon):
    q = meas["quantities"]
    ok = all(q[n]["status"] == "ok" for n in PRIMARY[phenomenon])
    gate = res["gate"]
    return {"quantities": q, "events": meas["events"], "diag": meas.get("diag", {}), "gate": gate,
            "measurable": bool(ok and gate.get("pass")), "version": f"{VERSION}+{gate.get('version', 'gate')}"}


def run(video_path, whitelist, params=None):
    phen = whitelist["phenomenon"]
    res = tracking.track(video_path, whitelist["objects"], phenomenon=phen, render=whitelist["render"])
    meas = quantities.measure(res["tracks"], phen, whitelist, res["fps"], params)
    we = meas["events"].get("window_end")
    if we is not None:
        # gate only the frames the quantities need: a ball leaving the frame or falling off the table after the last
        # used frame is not a failure, one leaving inside the window is
        res = tracking.track(video_path, whitelist["objects"], phenomenon=phen, render=whitelist["render"], window=(0, int(we) + 1))
    out = combine(res, meas, phen)
    out["tracks"] = res["tracks"]
    out["fps"] = res["fps"]
    return out
