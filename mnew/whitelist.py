"""The ONLY reader of a visible task json. m-new may see: phenomenon, objects[].id / query / diameter_m, render fps / frames /
resolution. Everything else (text, targets, frozen, free_vars, camera, ...) is dropped here and never reaches measurement code."""
import json

_OBJ_KEYS = ("id", "query", "diameter_m")
_RENDER_KEYS = ("fps", "frames", "resolution")


def extract(task):
    """task: path to a visible json or an already-loaded dict -> whitelist dict (a new dict, only the allowed fields)."""
    if isinstance(task, (str, bytes)) or hasattr(task, "__fspath__"):
        with open(task) as f:
            task = json.load(f)
    objs = [{k: o[k] for k in _OBJ_KEYS} for o in task["objects"]]
    render = {k: task["render"][k] for k in _RENDER_KEYS}
    return {"phenomenon": task["phenomenon"], "objects": objs, "render": render}
