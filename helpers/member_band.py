"""Range of a set of contours on the mass nodes they share.

Used by the figure scripts to shade the region between the lowest and the
highest contour of several foreground models. Pure numpy, no plotting.

Rules
-----
* A contour is a set of (m_chi, Lambda) points. Non-finite and non-positive
  points are dropped before anything else.
* Only mass nodes present in every contour are used. There is no
  interpolation and no extrapolation.
* The band covers the interval that all contours cover. Beyond the end of the
  shortest contour the band stops. A node inside that interval that one
  contour lacks gives an undefined (NaN) entry, so a plot leaves a gap there.
* The lower and upper edge are the pointwise minimum and maximum of log10
  Lambda, returned as Lambda.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _clean(m, lam):
    m = np.asarray(m, dtype=float)
    lam = np.asarray(lam, dtype=float)
    ok = np.isfinite(m) & np.isfinite(lam) & (m > 0.0) & (lam > 0.0)
    m, lam = m[ok], lam[ok]
    order = np.argsort(m, kind="stable")
    m, lam = m[order], lam[order]
    if m.size > 1 and np.any(np.diff(m) == 0.0):
        raise ValueError("contour has repeated mass nodes")
    return m, lam


def _value_at(m, lam, node, rtol):
    """Lambda of a contour at a node, or NaN when the contour has no such node."""
    i = int(np.searchsorted(m, node))
    for j in (i - 1, i):
        if 0 <= j < m.size and abs(m[j] - node) <= rtol * abs(node):
            return lam[j]
    return np.nan


def range_on_shared_nodes(curves, *, rtol=1e-9):
    """(m, lo, hi) for a list of (m_chi, Lambda) contours.

    ``m`` holds the nodes of the first contour inside the interval covered by
    all contours. ``lo`` and ``hi`` are NaN at a node that any contour lacks.
    Returns three empty arrays when the contours share no interval.
    """
    cleaned = [_clean(m, lam) for m, lam in curves]
    if not cleaned or any(m.size == 0 for m, _ in cleaned):
        e = np.array([])
        return e, e.copy(), e.copy()
    start = max(m[0] for m, _ in cleaned)
    stop = min(m[-1] for m, _ in cleaned)
    m0, _ = cleaned[0]
    nodes = m0[(m0 >= start * (1.0 - rtol)) & (m0 <= stop * (1.0 + rtol))]
    if nodes.size == 0:
        e = np.array([])
        return e, e.copy(), e.copy()
    vals = np.array([[_value_at(m, lam, x, rtol) for x in nodes] for m, lam in cleaned])
    complete = np.all(np.isfinite(vals), axis=0)
    with np.errstate(invalid="ignore"):
        logs = np.log10(vals)
    lo = np.where(complete, np.min(logs, axis=0), np.nan)
    hi = np.where(complete, np.max(logs, axis=0), np.nan)
    return nodes, 10.0 ** lo, 10.0 ** hi


def member_file(folder, profile, kind, dm_type, operator, majorana, suffix):
    """Boundary file of one member, named as the production grids are."""
    maj = "_majorana" if majorana else ""
    return Path(folder) / f"mcmc_{profile}_halo_{kind}_{dm_type}_{operator}{maj}{suffix}_90cl.npz"


def load_member_range(paths, *, lambda_key="lambda_GeV", rtol=1e-9):
    """(m, lo, hi) over the contour files in ``paths``. A missing file raises."""
    curves = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            raise FileNotFoundError(f"band member file missing: {p}")
        with np.load(p, allow_pickle=True) as d:
            curves.append((d["mchi_GeV"], d[lambda_key]))
    return range_on_shared_nodes(curves, rtol=rtol)
