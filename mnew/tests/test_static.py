"""EXP-074 sec. 1 static check: mnew must not import srm or any forbidden model, must not mention hidden-reference /
program fields, and only whitelist.py opens task json. AST-based (comments and docstrings do not count)."""
import ast
import glob
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
FORBIDDEN = re.compile(r"srm|groundingdino|grounding_dino|owlv2|owl-v2|sam2|cotracker|key_quantities|sim_id|hidden|frozen|"
                       r"free_vars|targets|visibility_window|truth_camera", re.I)
ALLOWED_IMPORTS = {"numpy", "scipy", "cv2", "json", "os", "math", "sys", "typing", "collections", "itertools", "functools", "dataclasses",
                   "__future__", "time", "re", "hashlib", "argparse", "heapq", "bisect", "statistics", "warnings", "random", "subprocess",
                   "tempfile", "shutil", "pathlib"}


def _docstring_nodes(tree):
    ids = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.body:
            b = n.body[0]
            if isinstance(b, ast.Expr) and isinstance(getattr(b, "value", None), ast.Constant) and isinstance(b.value.value, str):
                ids.add(id(b.value))
    return ids


def test_no_forbidden_imports_or_names():
    files = [f for f in glob.glob(f"{PKG}/*.py")]
    assert files
    bad = []
    for f in files:
        tree = ast.parse(open(f).read(), f)
        docs = _docstring_nodes(tree)
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                        bad.append((f, "import", a.name))
            elif isinstance(n, ast.ImportFrom):
                if n.level == 0 and (n.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                    bad.append((f, "from", n.module))
            elif isinstance(n, ast.Name) and FORBIDDEN.search(n.id):
                bad.append((f, "name", n.id))
            elif isinstance(n, ast.Attribute) and FORBIDDEN.search(n.attr):
                bad.append((f, "attr", n.attr))
            elif isinstance(n, ast.keyword) and n.arg and FORBIDDEN.search(n.arg):
                bad.append((f, "kwarg", n.arg))
            elif isinstance(n, ast.arg) and FORBIDDEN.search(n.arg):
                bad.append((f, "arg", n.arg))
            elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs and FORBIDDEN.search(n.value):
                bad.append((f, "string", n.value[:40]))
    assert not bad, bad


def test_only_whitelist_opens_files():
    for f in glob.glob(f"{PKG}/*.py"):
        if os.path.basename(f) == "whitelist.py":
            continue
        for n in ast.walk(ast.parse(open(f).read(), f)):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "open":
                raise AssertionError(f"{f}: open() outside whitelist.py")
            if isinstance(n, ast.Attribute) and n.attr in ("load", "loads") and isinstance(n.value, ast.Name) and n.value.id == "json":
                raise AssertionError(f"{f}: json.{n.attr} outside whitelist.py")


def test_whitelist_drops_everything_else():
    from mnew import whitelist
    task = {"task_id": "x", "phenomenon": "collision", "text": "secret 0.787 text", "targets": [{"name": "a", "value": 1}],
            "objects": [{"id": "ball1", "query": "q1", "diameter_m": 0.3, "extra": 1}, {"id": "ball2", "query": "q2", "diameter_m": 0.2}],
            "render": {"fps": 16, "frames": 81, "resolution": [832, 480], "seed": 3}, "frozen": {"camera": 1}, "free_vars": []}
    w = whitelist.extract(task)
    assert set(w) == {"phenomenon", "objects", "render"}
    assert all(set(o) == {"id", "query", "diameter_m"} for o in w["objects"])
    assert set(w["render"]) == {"fps", "frames", "resolution"}
