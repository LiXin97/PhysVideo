"""Class of a render request relative to an earlier render: program / control / seed only / identical request.

Shared by the EXP-008c readout (rule 3, "what changed after a failed judgement"; this function is its change_type, copied
verbatim) and the EXP-008c2 render guard of the agent harness (neither is in this package), so the guard's refusal and the
readout's classification are the same code (exp/queue/EXP-008c2.md, guard rules).

a, b = video records of an episode's state.json (one per render call: {"sim_id", "seed", "render": {prompt, seed,
control, segment, base_video_id, steps, preview}, ...}), or for b the pending request in the same shape.
  program            different sim_id (the agent re-simulated a different program); fields = render fields that differ
  control            same sim_id, some render field other than seed differs (prompt-only is one of these); fields listed
  seed only          same sim_id, render fields equal except the seed
  identical request  same sim_id, same seed, same render fields
"""

RENDER_FIELDS_IGNORED = ("seed",)
RENDER_RECORD_KEYS = ("prompt", "seed", "control", "segment", "base_video_id", "steps", "preview")


def change_type(a, b):
    """(class, sorted list of differing render fields other than seed)."""
    if a.get("sim_id") != b.get("sim_id"):
        return "program", sorted(k for k in set(a.get("render") or {}) | set(b.get("render") or {})
                                 if k not in RENDER_FIELDS_IGNORED and (a.get("render") or {}).get(k) != (b.get("render") or {}).get(k))
    ra, rb = a.get("render") or {}, b.get("render") or {}
    diff = sorted(k for k in set(ra) | set(rb) if k not in RENDER_FIELDS_IGNORED and ra.get(k) != rb.get(k))
    if diff:
        return "control", diff
    if ra.get("seed") != rb.get("seed") or a.get("seed") != b.get("seed"):
        return "seed only", []
    return "identical request", []


def pending_record(n):
    """the video record a normalized render request would get (the same shape as a video record of state.json)."""
    return {"sim_id": n["sim_id"], "seed": n["seed"], "render": {k: n[k] for k in RENDER_RECORD_KEYS}}
