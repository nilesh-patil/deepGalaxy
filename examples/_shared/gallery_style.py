"""Colours, matplotlib settings and the table reader shared by the examples.

This folder has no README.rst, so sphinx-gallery does not treat it as part of the gallery.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from search.readme_figures import MODEL_NAMES, THEMES

ROOT = Path(__file__).resolve().parents[2]
LIGHT = THEMES["light"]
BLUE, ORANGE, GREEN = LIGHT["a"], LIGHT["b"], LIGHT["c"]
INK, SOFT, GRID, RULE = LIGHT["ink"], LIGHT["soft"], LIGHT["grid"], LIGHT["rule"]
NAMES = MODEL_NAMES | {"baseline": "2018 network"}


def use() -> None:
    """Apply the settings. sphinx-gallery resets matplotlib before each example, so every script calls this."""
    plt.rcParams.update({
        "figure.dpi": 150, "figure.facecolor": "white", "savefig.facecolor": "white", "axes.facecolor": "white",
        "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.1,
        "figure.constrained_layout.w_pad": 0.12, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT,
        "ytick.color": SOFT, "axes.edgecolor": RULE, "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "legend.frameon": False,
    })


def table(name: str) -> pd.DataFrame:
    """A table of results/tables as a data frame."""
    return pd.read_csv(ROOT / "results" / "tables" / name)
