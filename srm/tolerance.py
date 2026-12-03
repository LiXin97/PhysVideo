"""Tolerance arithmetic (PLAN §2.3), shared by the harness (against the VISIBLE targets) and the scorer (against the
hidden reference). This module holds no reference values itself."""
import math

from .consts import PRIMARY, TOLERANCE


def scaled_err(q, measured, ref):
    """e_rel on the common scale: |m - ref| / |ref|; the bounce ratio r uses |m - ref| / 0.06 * 0.10.
    None / non-finite measured -> inf."""
    if measured is None or not math.isfinite(measured):
        return float("inf")
    kind, tol = TOLERANCE[q]
    if kind == "abs":
        return abs(measured - ref) / tol * 0.10
    return abs(measured - ref) / abs(ref)


def within(q, measured, ref):
    if measured is None or not math.isfinite(measured):
        return False
    kind, tol = TOLERANCE[q]
    return abs(measured - ref) <= tol + 1e-12 if kind == "abs" else abs(measured - ref) / abs(ref) <= tol + 1e-12


def tol_text(q):
    kind, tol = TOLERANCE[q]
    return f"±{tol:g} absolute" if kind == "abs" else f"±{100 * tol:g}% relative"


def primaries(phenomenon):
    return PRIMARY[phenomenon]
