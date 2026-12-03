import json, os, sys
from decimal import Decimal, ROUND_HALF_UP
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
OUTD = f"{PV}/readouts/tab4_floor_ceiling/rows"
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY  # noqa
from srm.tolerance import within  # noqa

jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
DATA = f"{PV}/data/physspec/v1"
_h = {}


def hidden(t):
    if t not in _h:
        _h[t] = json.load(open(f"{DATA}/hidden/{t.split('-')[1]}/{t}.json"))
    return _h[t]


def pq_of(t, m):
    h = hidden(t)
    phen, kq = h["phenomenon"], h["key_quantities"]
    q = (m or {}).get("quantities") or {}
    out = {}
    for name in PRIMARY[phen]:
        qq = q.get(name)
        if qq is None:
            out[name] = {"measured": None, "status": "missing", "ref": kq[name]}
        else:
            v = qq.get("value")
            out[name] = {"measured": (float(v) if isinstance(v, (int, float)) else None), "status": qq.get("status") or "missing", "ref": kq[name]}
    return out


def rejudge(r):
    if not r["delivered"] or not r["gate_pass"]:
        return False
    return all(d["status"] == "ok" and within(q, d["measured"], d["ref"]) for q, d in r["per_quantity"].items())


def unmeas(r):
    return (not r["delivered"]) or any(d["status"] != "ok" for d in r["per_quantity"].values())


def pct(x):
    return str(Decimal(repr(round(100 * x, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def write_rows(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def check(rows, n_tasks, printed_pass=None, printed_unm=None, name=""):
    from collections import defaultdict
    wsum = defaultdict(float)
    a_mis = a_n = 0
    num = unm = 0.0
    for r in rows:
        wsum[r["task_id"]] += r["weight"]
        rj = rejudge(r)
        if r["pass_recorded"] is not None:
            a_n += 1
            a_mis += (rj != bool(r["pass_recorded"]))
        num += r["weight"] * rj
        unm += r["weight"] * unmeas(r)
    bad_w = [t for t, w in wsum.items() if abs(w - 1) > 1e-9]
    rate, urate = num / n_tasks, unm / n_tasks
    res = {"row": name, "n_tasks": len(wsum), "n_records": len(rows), "weights_bad": len(bad_w),
           "a_mismatch": a_mis, "a_checked": a_n, "num": num, "rate": rate, "printed_calc": pct(rate),
           "printed": printed_pass, "b_ok": (pct(rate) == printed_pass) if printed_pass else None,
           "unmeas": urate, "unmeas_calc": pct(urate), "unmeas_printed": printed_unm,
           "c_ok": (pct(urate) == printed_unm) if printed_unm else None}
    assert len(wsum) == n_tasks, (name, len(wsum))
    print(json.dumps(res))
    return res
