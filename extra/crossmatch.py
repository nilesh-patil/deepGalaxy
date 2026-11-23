"""All pairs of sky positions closer than a radius, by a grid join in plain numpy.

The unit sphere sits in a cubic grid, so a point's partners are in its own cell or in one of the 26 around it. Two
points are a pair if their squared chord (float64, ``extra/coords.py``) is at most that of the radius. The order of
the output follows the order of the points, so callers sort their rows by key first.

``margin`` is the smallest distance in arcsec between a candidate's separation and the radius. Below a thousandth
rounding could decide differently on another machine, and ``extra/manifest.py`` refuses to build. The cells are a
little wider than the radius (``BAND_ARCSEC``, twice that thousandth) so that pairs just outside it are seen as well.
"""

from __future__ import annotations

import numpy as np

from . import coords

OFFSETS = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
SPAN = 1 << 20   # cells per axis that fit into the packed key
BAND_ARCSEC = 0.002   # added to the radius for the cell size


def _cells(points: np.ndarray, edge: float) -> np.ndarray:
    cells = np.floor(points / edge).astype(np.int64) + SPAN // 2
    if cells.min() < 1 or cells.max() >= SPAN - 1:
        raise ValueError("radius too small for the cell packing")
    return cells


def _pack(cells: np.ndarray) -> np.ndarray:
    return (cells[:, 0] * SPAN + cells[:, 1]) * SPAN + cells[:, 2]


def pairs_within(a: np.ndarray, b: np.ndarray | None, radius_arcsec: float, band_arcsec: float = BAND_ARCSEC):
    """Pairs (i, j, separation in arcsec) with a[i] and b[j] at most ``radius_arcsec`` apart, sorted by (i, j), and the
    margin. With ``b`` None the pairs are within ``a``, each once (i < j)."""
    same = b is None
    b = a if same else b
    edge, limit = coords.chord(radius_arcsec + band_arcsec), coords.chord(radius_arcsec) ** 2
    if len(a) == 0 or len(b) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), float("inf")
    cells_a, packed_b = _cells(a, edge), _pack(_cells(b, edge))
    order_b = np.argsort(packed_b, kind="stable")
    sorted_b = packed_b[order_b]
    out_i, out_j, out_s, margin = [], [], [], float("inf")
    for offset in OFFSETS:
        wanted = _pack(cells_a + np.array(offset, np.int64))
        lo, hi = np.searchsorted(sorted_b, wanted, "left"), np.searchsorted(sorted_b, wanted, "right")
        count = hi - lo
        rows = np.flatnonzero(count)
        if not len(rows):
            continue
        ends = np.cumsum(count[rows])
        for start in range(0, len(rows), 200_000):   # in chunks, to bound the memory
            part = rows[start:start + 200_000]
            c = count[part]
            total = int(c.sum())
            i = np.repeat(part, c)
            first = np.repeat(np.cumsum(c) - c, c)
            j = order_b[np.repeat(lo[part], c) + (np.arange(total) - first)]
            if same:
                keep = i < j
                i, j = i[keep], j[keep]
            d2 = coords.chord2(a[i], b[j])
            sep = coords.arcsec_of(d2)
            if len(sep):
                margin = min(margin, float(np.min(np.abs(sep - radius_arcsec))))
            close = d2 <= limit
            out_i.append(i[close]); out_j.append(j[close]); out_s.append(sep[close])
    if not out_i:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), margin
    i, j, s = np.concatenate(out_i), np.concatenate(out_j), np.concatenate(out_s)
    order = np.lexsort((j, i))
    return i[order], j[order], s[order], margin
