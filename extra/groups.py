"""Groups of rows that are the same galaxy: union-find over the pairs within the identity radius.

If A matches B and B matches C, all three form one group, however far A is from C. The radius therefore has to be
small. A group is named by its smallest key, whatever the row order.
"""

from __future__ import annotations

import numpy as np

MAX_GROUP = 8   # a larger group points to a fault in the catalogue or the radius


def find(parent: np.ndarray, x: int) -> int:
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:
        parent[x], x = root, parent[x]
    return root


def group_keys(keys: list[str], i: np.ndarray, j: np.ndarray) -> list[str]:
    """Group key of every row, for rows sorted by key and pairs (i, j) of row numbers."""
    if any(keys[n] >= keys[n + 1] for n in range(len(keys) - 1)):
        raise ValueError("rows must be sorted by key, without repeats")
    parent = np.arange(len(keys), dtype=np.int64)
    for a, b in zip(i.tolist(), j.tolist()):
        ra, rb = find(parent, a), find(parent, b)
        if ra != rb:   # smaller row number = smaller key, which stays the root
            parent[max(ra, rb)] = min(ra, rb)
    return [keys[find(parent, n)] for n in range(len(keys))]


def size_histogram(group: list[str]) -> dict[str, int]:
    """Groups per size, as {"1": n1, "2": n2, ...}."""
    _, counts = np.unique(np.array(group, dtype=object), return_counts=True)
    sizes, n = np.unique(counts, return_counts=True)
    return {str(int(s)): int(c) for s, c in zip(sizes, n)}


def too_large(group: list[str], keys: list[str]) -> dict[str, list[str]]:
    members: dict[str, list[str]] = {}
    for g, k in zip(group, keys):
        members.setdefault(g, []).append(k)
    return {g: m for g, m in members.items() if len(m) > MAX_GROUP}
