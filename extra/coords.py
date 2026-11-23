"""Row keys and sky positions of every set, and the geometry of the cross-match.

Keys are ``<set>:<id_str>``, because two sets may use the same id for different galaxies. A NaN position, or
ra = dec = 0, counts as missing. No image or vote count is read here, so the test splits of the other campaigns can go
through this module.

Separations are compared as squared chords between unit vectors, ``chord = 2 sin(separation / 2)``. The sums are
written out term by term so that every machine gives the same answer.
"""

from __future__ import annotations

import math
import unicodedata

import numpy as np

ARCSEC = math.pi / (180.0 * 3600.0)   # one arcsecond in radians


def key_of(set_name: str, id_str) -> str:
    """``<set>:<id_str>``, stripped and NFC. Tabs and line breaks would split the manifest lines."""
    text = unicodedata.normalize("NFC", str(id_str).strip())
    if not text or "\t" in text or "\n" in text or "\r" in text:
        raise ValueError(f"unusable id {id_str!r} in {set_name}")
    return f"{set_name}:{text}"


def missing(ra, dec) -> np.ndarray:
    ra, dec = np.asarray(ra, np.float64), np.asarray(dec, np.float64)
    return ~np.isfinite(ra) | ~np.isfinite(dec) | ((ra == 0.0) & (dec == 0.0))


def unit(ra, dec) -> np.ndarray:
    """Unit vectors (n, 3) from degrees."""
    ra, dec = np.radians(np.asarray(ra, np.float64)), np.radians(np.asarray(dec, np.float64))
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=1)


def chord(arcsec: float) -> float:
    return 2.0 * math.sin(arcsec * ARCSEC / 2.0)


def chord2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared chord between paired unit vectors, without a matrix product."""
    dx, dy, dz = a[:, 0] - b[:, 0], a[:, 1] - b[:, 1], a[:, 2] - b[:, 2]
    return dx * dx + dy * dy + dz * dz


def arcsec_of(chord_squared: np.ndarray) -> np.ndarray:
    return 2.0 * np.arcsin(np.minimum(np.sqrt(chord_squared) / 2.0, 1.0)) / ARCSEC


def read(set_name: str, split: str, files: list[str]):
    """keys, ra, dec of one published split, in file order. The caller sorts."""
    import pyarrow.parquet as pq

    keys, ra, dec = [], [], []
    for path in files:
        table = pq.read_table(path, columns=["id_str", "ra", "dec"])
        keys += [key_of(set_name, i) for i in table.column("id_str").to_pylist()]
        ra.append(table.column("ra").to_numpy(zero_copy_only=False).astype(np.float64))
        dec.append(table.column("dec").to_numpy(zero_copy_only=False).astype(np.float64))
    return keys, np.concatenate(ra) if ra else np.zeros(0), np.concatenate(dec) if dec else np.zeros(0)
