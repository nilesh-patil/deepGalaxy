"""Draw the figures of the README and docs/ as SVG from ``results/tables``, with the standard library only.

    pixi run readme-figures            write docs/figures/<name>-light.svg and <name>-dark.svg
    pixi run readme-figures --check    compare with the files there; exit status 1 if any differs

``approaches``  full-test score of every approach and model (approaches.csv, lfm3_ladder.csv)
``votes``       where the remaining error is, by number of votes (noise_floor*.csv)
``readings``    validation score every 5 minutes of the 2-hour runs, with and without the extra data (readings.csv)
``size``        parameters against the score of the 2-hour finals (models.csv, approaches.csv, lfm3_ladder.csv)
``lfm3``        LFM3-VL-2B step by step, next to the score of its own average answer (lfm3_ladder.csv)
``banner``      a drawing made by the script, without data or an image of the dataset

Rings in ``approaches`` were decided after test scores had been seen, crosses collapsed to a constant answer.
"""

from __future__ import annotations

import csv
import math
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TABLES = REPO / "results" / "tables"
OUT = REPO / "docs" / "figures"
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

# a, b and c can be told apart with the common colour-vision deficiencies and have a contrast of at least 3:1 on their
# surface, ink and soft (for text) of at least 4.5:1
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", soft="#666666", grid="#e7e7e7", rule="#8a8a8a",
                  a="#257de0", b="#d9541a", c="#00957a",
                  few=("#0f4a96", "#257de0", "#84b9f3"), on_few=("#ffffff", "#ffffff", "#0b0b0b")),
    "dark": dict(surface="#0d1117", ink="#efefef", soft="#9c9c9c", grid="#262c36", rule="#7d8590",
                 a="#338ced", b="#e76624", c="#00a888",
                 few=("#b6d5f8", "#338ced", "#1757ac"), on_few=("#0b0b0b", "#0b0b0b", "#ffffff")),
}

MODEL_NAMES = {
    "gemma4-e2b": "Gemma 4 E2B", "lfm25-vl-16b": "LFM2.5-VL 1.6B", "lfm25-vl-450m": "LFM2.5-VL 450M",
    "qwen35-08b": "Qwen3.5 0.8B", "qwen35-2b": "Qwen3.5 2B", "qwen35-4b": "Qwen3.5 4B", "qwen35-9b": "Qwen3.5 9B",
    "smolvlm-256m": "SmolVLM 256M", "smolvlm2-22b": "SmolVLM2 2.2B", "lfm3-vl-2b": "LFM3-VL-2B",
    "enc-siglip2": "SigLIP 2", "enc-dinov3": "DINOv3", "cnn-search": "CNN search", "tf-search": "transformer search",
}


def table(name: str) -> list[dict]:
    with open(TABLES / name, newline="") as f:
        return list(csv.DictReader(f))


# the numbers

def references() -> dict:
    rows = table("approaches.csv")
    net = next(r for r in rows if r["job"] == "baseline" and r["stage"] == "recomputed_bn_best")
    mean = next(r for r in table("lfm3_pairs.csv") if r["reference"] == "mean predictor" and r["split"] == "full test")
    return {"network_2018": float(net["test_rmse"]), "average": float(mean["rmse_reference"])}


APPROACH_ROWS = [  # label, line under it, order in approaches.csv, row in lfm3_ladder.csv
    ("Plain prompt", "model as shipped", "1", "rung 1"),
    ("Optimised prompt", "rewritten by DSPy GEPA", "2", "rung 2"),
    ("Searched program", "prompt and parser as code", "3", "rung 3"),
    ("Prompt on an adapter", "20 minutes of training", "4", "rung 4"),
    ("Text route", "2 hours, answer letters read", "5", "rung 5"),
    ("Regression head", "2 hours, no text", "10", "rung 7 seed 0"),
    ("Image encoder + head", "no language model", "9", None),
    ("Transformer search", "random weights", "7", None),
    ("CNN search", "open choice of network", "8", None),
]


def approaches_data() -> list[dict]:
    """One entry per row of the chart. The runs of the searched networks on the shared loader are left out, they are
    in the readings chart."""
    rows, lfm3 = table("approaches.csv"), {r["row"]: r for r in table("lfm3_ladder.csv") if r["split"] == "full test"}
    out = []
    for label, under, order, rung in APPROACH_ROWS:
        points = [{"job": r["job"], "stage": r["stage"], "rmse": float(r["test_rmse"]),
                   "collapsed": r["collapsed_to_constant"] == "True", "later": r["decided_after_test_scores_seen"] == "yes"}
                  for r in rows if r["order"] == order and r["test_rmse"] and not r["stage"].startswith("shared_")
                  and not r["stage"].endswith("_last")]
        extra = lfm3.get(rung) if rung else None
        out.append({"label": label, "under": under, "points": points,
                    "lfm3": extra and {"rmse": float(extra["rmse"]), "collapsed": extra["collapsed"] == "True"}})
    return out


VOTE_GROUPS = (("C1", "1 vote"), ("C2-9", "2 to 9 votes"), ("C10+", "10 or more"))
VOTE_SETS = (("mean predictor/train_answer_means", "always the average", "rule"),
             ("baseline/recomputed_bn_best", "2018 network", "c"), ("cnn-search-repeat/f_bestval_kept", "searched CNN", "a"))


def votes_data() -> dict:
    """Share of the scored answers, share of the squared error and RMSE by number of votes. The searched CNN shown has
    the lowest RMSE on the validation pool."""
    sets = {r["set"]: r for r in table("noise_floor_by_model.csv") if r["split"] == "full test split"}
    floor = {r["stratum"]: r for r in table("noise_floor.csv") if r["split"] == "full test split" and r["question"] == "all"}
    cells = {g: int(floor[g]["n_cells"]) for g, _ in VOTE_GROUPS}
    best = sets["cnn-search-repeat/f_bestval_kept"]
    return {"cells": {g: v / sum(cells.values()) for g, v in cells.items()},
            "error": {g: float(best[f"share_sq_error_{g}"]) for g, _ in VOTE_GROUPS},
            "rmse": {name: {g: float(sets[name][f"rmse_{g}"]) for g, _ in VOTE_GROUPS} for name, _, _ in VOTE_SETS},
            "floor": {g: float(floor[g]["F_lo_rmse"]) for g, _ in VOTE_GROUPS if g != "C1"}}


LFM3_STEPS = (("rung 1", "1  Plain prompt"), ("rung 2", "2  Optimised prompt"), ("rung 3", "3  Searched program"),
              ("rung 4", "4  Prompt on a 20-minute adapter"), ("rung 5", "5  Text route, 2 hours"),
              ("rung 7 seed 0", "7  Regression head, 2 hours"))


def lfm3_data() -> list[dict]:
    rows = {r["row"]: r for r in table("lfm3_ladder.csv") if r["split"] == "full test"}
    return [{"label": label, "rmse": float(rows[key]["rmse"]), "constant": float(rows[key]["rmse_own_constant"]),
             "collapsed": rows[key]["collapsed"] == "True"} for key, label in LFM3_STEPS]


def size_data() -> list[dict]:
    """The first 2-hour final of every trained model, and for three of them the second run whose best reading was
    kept. Qwen3.5 0.8B is drawn at its second start because the first one collapsed."""
    params = {r["job"]: float(r["parameters"]) for r in table("models.csv") if r["parameters"]}
    rows = {(r["job"], r["stage"]): r for r in table("approaches.csv") if r["order"] != "11"}   # 11: post-training steps
    out = []
    for job in MODEL_NAMES:
        if job == "lfm3-vl-2b":
            rmse, kept = next(float(r["rmse"]) for r in table("lfm3_ladder.csv")
                              if r["row"] == "rung 7 seed 0" and r["split"] == "full test"), None
            failed = None
        else:
            stage = "f_second_start" if job == "qwen35-08b" else "f"
            rmse = float(rows[job, stage]["test_rmse"])
            failed = float(rows[job, "f"]["test_rmse"]) if stage != "f" else None
            again = rows.get((job, "f_bestval_kept"))
            kept = float(again["test_rmse"]) if again else None
        kind = "encoder" if job.startswith("enc-") else "search" if job.endswith("-search") else "vlm"
        out.append({"job": job, "kind": kind, "params": params.get(job) or lfm3_parameters(), "rmse": rmse, "kept": kept,
                    "failed": failed})
    return out


def lfm3_parameters() -> float:
    """LFM3-VL-2B is not in models.csv, its protocol states the count."""
    text = (REPO / "results" / "protocol_lfm3.md").read_text()
    return float(re.search(r"([\d,]+) parameters", text).group(1).replace(",", ""))


def readings_data() -> dict:
    """Validation-pool RMSE by minute of the shared-loader runs."""
    out = {}
    for r in table("readings.csv"):
        if r["job"] in ("cnn-search", "tf-search") and r["stage"].startswith(("shared_f_bestval", "shared_f_moredata_all")):
            line = out.setdefault(r["job"], {}).setdefault(r["stage"], [])
            line.append({"minute": float(r["minute"]), "rmse": float(r["val_pool_rmse"]), "kept": r["kept"] in ("True", "yes")})
    return out


# drawing

class Svg:
    def __init__(self, width: int, height: int, theme: dict, title: str, desc: str):
        self.w, self.h, self.t = width, height, theme
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
                      f'height="{height}" role="img" aria-labelledby="t d" font-family="{FONT}">',
                      f'<title id="t">{esc(title)}</title>', f'<desc id="d">{esc(desc)}</desc>',
                      f'<rect width="{width}" height="{height}" rx="8" fill="{theme["surface"]}"/>']

    def add(self, text: str):
        self.parts.append(text)

    def text(self, x, y, s, size: float = 13, fill="ink", anchor="start", weight=400, halo=False):
        ring = f' stroke="{self.t["surface"]}" stroke-width="4" stroke-linejoin="round" paint-order="stroke"' if halo else ""
        self.add(f'<text x="{n(x)}" y="{n(y)}" font-size="{size}" font-weight="{weight}" fill="{self.t[fill]}" '
                 f'text-anchor="{anchor}"{ring}>{esc(s)}</text>')

    def line(self, x1, y1, x2, y2, stroke="grid", width=1.0, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{n(x1)}" y1="{n(y1)}" x2="{n(x2)}" y2="{n(y2)}" stroke="{self.t[stroke]}" '
                 f'stroke-width="{width}"{d}/>')

    def dot(self, x, y, colour, r=5.0, hollow=False):
        if hollow:
            self.add(f'<circle cx="{n(x)}" cy="{n(y)}" r="{r - 0.8}" fill="{self.t["surface"]}" stroke="{self.t[colour]}" '
                     f'stroke-width="1.8"/>')
        else:
            self.add(f'<circle cx="{n(x)}" cy="{n(y)}" r="{r}" fill="{self.t[colour]}" stroke="{self.t["surface"]}" '
                     f'stroke-width="1.5"/>')

    def diamond(self, x, y, colour, r=6.5, hollow=False):
        fill, stroke, width = ((self.t["surface"], self.t[colour], 1.8) if hollow else
                               (self.t[colour], self.t["surface"], 1.5))
        self.add(f'<path d="M{n(x)} {n(y - r)}L{n(x + r)} {n(y)}L{n(x)} {n(y + r)}L{n(x - r)} {n(y)}Z" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{width}"/>')

    def cross(self, x, y, colour, r=4.2):
        self.add(f'<path d="M{n(x - r)} {n(y - r)}L{n(x + r)} {n(y + r)}M{n(x - r)} {n(y + r)}L{n(x + r)} {n(y - r)}" fill="none" '
                 f'stroke="{self.t[colour]}" stroke-width="2.2" stroke-linecap="round"/>')

    def done(self) -> str:
        return "\n".join(self.parts + ["</svg>"]) + "\n"


def n(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".")


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def draw_approaches(theme: dict) -> str:
    data, ref = approaches_data(), references()
    left, right, top, step = 210, 850, 122, 56
    low, high = 0.16, 0.42
    height = top + step * len(data) + 48
    svg = Svg(880, height, theme, "Test error of every approach",
              "; ".join(f"{d['label']}: " + ", ".join(f"{p['rmse']:.3f}" for p in d["points"]) for d in data))
    x = lambda v: left + (v - low) / (high - low) * (right - left)
    svg.text(24, 32, "Test error of every approach", 17, weight=600)
    svg.dot(29, 56, "a"); svg.text(40, 60, "first comparison", 12, "soft")
    svg.dot(163, 56, "a", hollow=True); svg.text(174, 60, "decided after test scores were seen", 12, "soft")
    svg.cross(407, 56, "a"); svg.text(418, 60, "collapsed to a constant answer", 12, "soft")
    svg.diamond(621, 56, "b", 5.5, hollow=True); svg.text(632, 60, "LFM3-VL-2B (after the others)", 12, "soft")
    bottom = top + step * len(data) - 8
    for tick in (0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40):
        svg.line(x(tick), top - 14, x(tick), bottom)
        svg.text(x(tick), bottom + 18, f"{tick:.2f}", 12, "soft", "middle")
    svg.text((left + right) / 2, bottom + 38, "RMSE over the 30 vote shares, 18,797 test galaxies (lower is better)", 12,
             "soft", "middle")
    for value, name in ((ref["network_2018"], f"2018 network {ref['network_2018']:.3f}"),
                        (ref["average"], f"always the average {ref['average']:.3f}")):
        svg.line(x(value), top - 14, x(value), bottom, "rule", 1.5, "5 4")
        svg.text(x(value), top - 21, name, 12, "ink", "middle", 600)
    for i, d in enumerate(data):
        y = top + step * i + step / 2 - 12
        if i:
            svg.line(24, y - step / 2, 856, y - step / 2)
        svg.text(24, y - 1, d["label"], 13.5, weight=600)
        svg.text(24, y + 15, d["under"], 11.5, "soft")
        svg.line(x(low), y, x(high), y)
        placed = []
        for p in sorted(d["points"] + ([d["lfm3"] | {"lfm3": True}] if d["lfm3"] else []), key=lambda p: p["rmse"]):
            dy = next(dy for dy in (0, -7.6, 7.6, -15.2, 15.2, -22.8, 22.8)   # no mark covers another
                      if all(math.hypot(x(p["rmse"]) - px, dy - py) > 7.5 for px, py in placed))
            placed.append((x(p["rmse"]), dy))
            colour = "b" if p.get("lfm3") else "a"
            if p["collapsed"]:
                svg.cross(x(p["rmse"]), y + dy, colour, 3)
            elif p.get("lfm3"):
                svg.diamond(x(p["rmse"]), y + dy, colour, 5, hollow=True)
            else:
                svg.dot(x(p["rmse"]), y + dy, colour, 4.2, hollow=p["later"])
    return svg.done()


def draw_votes(theme: dict) -> str:
    data = votes_data()
    svg = Svg(880, 330, theme, "Where the remaining error is",
              "; ".join(f"{name}: {data['cells'][g]:.1%} of the scored answers, {data['error'][g]:.1%} of the squared error"
                        for g, name in VOTE_GROUPS))
    svg.text(24, 32, "Where the remaining error is", 17, weight=600)
    svg.text(24, 54, "by how many volunteers answered the question for that galaxy", 12, "soft")
    left, width = 24, 404
    for key, label, y in (("cells", "Share of the scored answers", 108), ("error", "Share of the searched CNN's squared error", 196)):
        svg.text(left, y - 12, label, 13, weight=600)
        x = left
        for k, (g, name) in enumerate(VOTE_GROUPS):
            w = data[key][g] * width
            svg.add(f'<rect x="{n(x)}" y="{y}" width="{n(w - 2)}" height="34" rx="3" fill="{theme["few"][k]}"/>')
            svg.add(f'<text x="{n(x + 5)}" y="{y + 22}" font-size="11.5" font-weight="600" fill="{theme["on_few"][k]}">{data[key][g]:.1%}</text>')
            x += w
    x = left
    for k, (_, name) in enumerate(VOTE_GROUPS):
        svg.add(f'<rect x="{n(x)}" y="258" width="12" height="12" rx="3" fill="{theme["few"][k]}"/>')
        svg.text(x + 18, 268, name, 12, "soft")
        x += 86 if k == 0 else 120
    left, right, top, bottom = 560, 850, 92, 262
    px = lambda v: left + v / 0.4 * (right - left)
    svg.text(462, 54, "RMSE in each group", 13, weight=600)
    for tick in (0, 0.1, 0.2, 0.3, 0.4):
        svg.line(px(tick), top - 8, px(tick), bottom)
        svg.text(px(tick), bottom + 18, f"{tick:.1f}", 12, "soft", "middle")
    for k, (g, name) in enumerate(VOTE_GROUPS):
        y = top + 24 + k * 58
        svg.text(462, y + 4, name, 13)
        svg.line(left, y, right, y)
        if g in data["floor"]:
            svg.line(px(data["floor"][g]), y - 13, px(data["floor"][g]), y + 13, "ink", 2.4)
        for name, _, colour in VOTE_SETS:
            svg.dot(px(data["rmse"][name][g]), y, colour, 5.5)
    lx = 462
    for _, name, colour in VOTE_SETS:
        svg.dot(lx + 5, 304, colour); svg.text(lx + 15, 308, name, 12, "soft")
        lx += 146 if "average" in name else 108
    svg.line(lx + 5, 296, lx + 5, 312, "ink", 2.4); svg.text(lx + 13, 308, "floor", 12, "soft")
    return svg.done()


def draw_lfm3(theme: dict) -> str:
    data, ref = lfm3_data(), references()
    left, right, top, step, low, high = 270, 850, 112, 40, 0.16, 0.36
    height = top + step * len(data) + 46
    svg = Svg(880, height, theme, "LFM3-VL-2B, step by step",
              "; ".join(f"{d['label']}: {d['rmse']:.3f}, its own average answer {d['constant']:.3f}" for d in data))
    x = lambda v: left + (v - low) / (high - low) * (right - left)
    svg.text(24, 32, "LFM3-VL-2B, step by step", 17, weight=600)
    svg.diamond(30, 56, "b", 5.5); svg.text(42, 60, "score", 12, "soft")
    svg.line(100, 49, 100, 63, "ink", 2.4); svg.text(108, 60, "its own average answer, given to every galaxy", 12, "soft")
    svg.cross(408, 56, "b"); svg.text(420, 60, "collapsed: no better than that average", 12, "soft")
    bottom = top + step * len(data) - 10
    for tick in (0.16, 0.20, 0.24, 0.28, 0.32, 0.36):
        svg.line(x(tick), top - 12, x(tick), bottom)
        svg.text(x(tick), bottom + 18, f"{tick:.2f}", 12, "soft", "middle")
    svg.text((left + right) / 2, bottom + 38, "RMSE, 18,797 test galaxies (lower is better)", 12, "soft", "middle")
    for value, name in ((ref["network_2018"], f"2018 network {ref['network_2018']:.3f}"),
                        (ref["average"], f"always the average {ref['average']:.3f}")):
        svg.line(x(value), top - 12, x(value), bottom, "rule", 1.5, "5 4")
        svg.text(x(value), top - 19, name, 12, "ink", "middle", 600)
    for i, d in enumerate(data):
        y = top + step * i + 8
        svg.text(24, y + 4, d["label"], 13.5)
        svg.line(x(d["rmse"]), y, x(d["constant"]), y, "b", 2.2)
        svg.line(x(d["constant"]), y - 8, x(d["constant"]), y + 8, "ink", 2.4)
        if d["collapsed"]:
            svg.cross(x(d["rmse"]), y, "b", 4.4)
        else:
            svg.diamond(x(d["rmse"]), y, "b", 6)
        svg.text(x(d["rmse"]) + (-12 if d["rmse"] <= d["constant"] else 12), y + 4, f"{d['rmse']:.3f}", 13,
                 anchor="end" if d["rmse"] <= d["constant"] else "start", weight=600, halo=True)
    return svg.done()


SIZE_LABELS = {  # dx, dy, anchor of a name; a thin line leads to the dot if dy is above 21 px
    "smolvlm-256m": (0, 20, "middle"), "lfm25-vl-450m": (0, -11, "middle"), "qwen35-08b": (0, 20, "middle"),
    "lfm25-vl-16b": (10, 36, "middle"), "lfm3-vl-2b": (-4, -10, "end"), "qwen35-2b": (6, 19, "start"),
    "smolvlm2-22b": (12, -30, "middle"), "qwen35-4b": (0, -11, "middle"), "gemma4-e2b": (0, 20, "middle"),
    "qwen35-9b": (0, -11, "middle"), "enc-siglip2": (4, 21, "middle"), "enc-dinov3": (10, 4, "start"),
    "cnn-search": (10, 4, "start"), "tf-search": (10, 4, "start"),
}


def draw_size(theme: dict) -> str:
    data, ref = size_data(), references()
    left, right, top, bottom = 70, 850, 78, 400
    low, high, x0, x1 = 0.168, 0.226, math.log10(2.5e6), math.log10(1.5e10)
    svg = Svg(880, 452, theme, "Model size against test error",
              "; ".join(f"{MODEL_NAMES[d['job']]}: {d['params'] / 1e6:.0f} million parameters, {d['rmse']:.3f}" for d in data))
    x = lambda v: left + (math.log10(v) - x0) / (x1 - x0) * (right - left)
    y = lambda v: bottom - (v - low) / (high - low) * (bottom - top)
    svg.text(24, 32, "Model size against test error, 2-hour training budget", 17, weight=600)
    for tick in (0.17, 0.18, 0.19, 0.20, 0.21, 0.22):
        svg.line(left, y(tick), right, y(tick))
        svg.text(left - 8, y(tick) + 4, f"{tick:.2f}", 12, "soft", "end")
    for tick, name in ((1e7, "10M"), (1e8, "100M"), (1e9, "1B"), (1e10, "10B")):
        svg.text(x(tick), bottom + 18, name, 12, "soft", "middle")
        svg.line(x(tick), bottom, x(tick), bottom + 5, "rule")
    svg.line(left, bottom, right, bottom, "rule")
    svg.text((left + right) / 2, bottom + 38, "parameters (log scale)", 12, "soft", "middle")
    svg.text(24, 60, "RMSE, full test", 12, "soft")   # the axis starts at 0.168
    svg.line(left, y(ref["network_2018"]), right, y(ref["network_2018"]), "rule", 1.5, "5 4")
    svg.text(right, y(ref["network_2018"]) - 7, f"2018 network {ref['network_2018']:.3f} (5.8M)", 12, "ink", "end", 600, halo=True)
    lx = 150
    for colour, name, dx in (("a", "vision-language model + head", 0), ("b", "image encoder + head", 206),
                             ("c", "searched network", 366)):
        svg.dot(lx + dx, 56, colour); svg.text(lx + dx + 10, 60, name, 12, "soft")
    svg.dot(lx + 494, 56, "rule", hollow=True); svg.text(lx + 504, 60, "second run, best reading kept", 12, "soft")
    colour = {"vlm": "a", "encoder": "b", "search": "c"}
    for d in data:
        c = colour[d["kind"]]
        if d["kept"]:
            svg.line(x(d["params"]), y(d["rmse"]), x(d["params"]), y(d["kept"]), c, 1.8)
            svg.dot(x(d["params"]), y(d["kept"]), c, hollow=True)
        if d["failed"]:
            svg.cross(x(d["params"]), top + 8, c)
            svg.text(x(d["params"]) + 11, top + 12, f"first start of {MODEL_NAMES[d['job']]}: {d['failed']:.3f}, collapsed", 12,
                     "ink", halo=True)
        svg.dot(x(d["params"]), y(d["rmse"]), c)
    for d in data:
        dx, dy, anchor = SIZE_LABELS[d["job"]]
        if abs(dy) > 21:
            up = -1 if dy < 0 else 1
            svg.line(x(d["params"]) + dx * 0.2, y(d["rmse"]) + 6 * up, x(d["params"]) + dx * 0.8, y(d["rmse"]) + dy + (4 if dy < 0 else -11), "rule")
        svg.text(x(d["params"]) + dx, y(d["rmse"]) + dy, MODEL_NAMES[d["job"]], 12, "ink", anchor, halo=True)
    return svg.done()


def draw_readings(theme: dict) -> str:
    data = readings_data()
    svg = Svg(880, 380, theme, "Validation error during a 2-hour run",
              "Two panels, CNN and transformer: validation RMSE every 5 minutes, two seeds each, trained on Galaxy Zoo 2 "
              "alone and on all four campaigns; a ring marks the copy that was kept.")
    svg.text(24, 32, "Validation error during a 2-hour run", 17, weight=600)
    svg.line(24, 56, 46, 56, "b", 2.2); svg.text(52, 60, "Galaxy Zoo 2 alone", 12, "soft")
    svg.line(186, 56, 208, 56, "a", 2.2); svg.text(214, 60, "with three more campaigns", 12, "soft")
    svg.text(856, 32, "RMSE, 2,000 validation galaxies", 12, "soft", "end")
    svg.dot(394, 56, "rule", hollow=True); svg.text(404, 60, "the copy that was kept (two seeds per colour)", 12, "soft")
    top, bottom, low, high = 100, 322, 0.17, 0.22
    y = lambda v: bottom - (v - low) / (high - low) * (bottom - top)
    for (job, name), left in zip((("cnn-search", "CNN"), ("tf-search", "Transformer")), (70, 490)):
        right = left + 350
        x = lambda m: left + m / 120 * (right - left)
        svg.text(left, top - 14, name, 13.5, weight=600)
        for tick in (0.17, 0.18, 0.19, 0.20, 0.21, 0.22):
            svg.line(left, y(tick), right, y(tick))
            svg.text(left - 8, y(tick) + 4, f"{tick:.2f}", 12, "soft", "end")
        for tick in (0, 30, 60, 90, 120):
            svg.text(x(tick), bottom + 18, str(tick), 12, "soft", "middle")
        svg.text((left + right) / 2, bottom + 38, "minutes of training", 12, "soft", "middle")
        svg.line(x(20), top, x(20), bottom, "rule", 1.5, "5 4")
        svg.text(x(20) + 6, top + 14, "length of a search run", 11.5, "soft", halo=True)
        clip = f"clip-{job}"
        svg.add(f'<clipPath id="{clip}"><rect x="{left}" y="{top - 4}" width="{right - left + 8}" height="{bottom - top + 8}"/></clipPath>')
        for stage, line in sorted(data[job].items()):
            c = "a" if "moredata" in stage else "b"
            points = " ".join(f"{n(x(p['minute']))},{n(y(p['rmse']))}" for p in line)
            svg.add(f'<polyline points="{points}" fill="none" stroke="{theme[c]}" stroke-width="2.2" '
                    f'stroke-linejoin="round" clip-path="url(#{clip})"/>')
        for stage, line in sorted(data[job].items()):
            for p in line:
                if p["kept"]:
                    svg.dot(x(p["minute"]), y(p["rmse"]), "a" if "moredata" in stage else "b", 6, hollow=True)
    return svg.done()


def draw_banner(theme: dict) -> str:
    rng, width, height = random.Random(2018), 880, 220
    svg = Svg(width, height, theme | {"surface": "#0b1020"}, "deepGalaxy",
              "A drawing of three galaxies: a spiral, an edge-on disk and a smooth elliptical. Not data.")
    svg.add('<defs><radialGradient id="glow"><stop offset="0" stop-color="#fff6df"/><stop offset=".25" stop-color="#ffd9a0" '
            'stop-opacity=".85"/><stop offset="1" stop-color="#ffb060" stop-opacity="0"/></radialGradient>'
            '<radialGradient id="haze"><stop offset="0" stop-color="#9db8ff" stop-opacity=".45"/><stop offset="1" '
            'stop-color="#5b7cff" stop-opacity="0"/></radialGradient></defs>')
    for _ in range(170):
        sx, sy, size, shine = rng.uniform(4, width - 4), rng.uniform(4, height - 4), rng.choice((0.5, 0.7, 0.9, 1.3)), rng.uniform(0.25, 0.9)
        if not (30 < sx < 425 and 58 < sy < 172):   # keep the words clear
            svg.add(f'<circle cx="{n(sx)}" cy="{n(sy)}" r="{n(size)}" fill="#dfe7ff" opacity="{shine:.2f}"/>')

    def place(cx, cy, turn, flat, body):
        svg.add(f'<g transform="translate({cx} {cy}) rotate({turn}) scale(1 {flat})">{body}</g>')

    arms = ['<circle r="86" fill="url(#haze)"/>']
    for arm in range(2):
        for i in range(230):
            t = i / 229
            angle = arm * math.pi + 0.35 + t * 3.6
            radius = 11 * math.exp(0.52 * t * 3.6)
            spread = 1.5 + 6.5 * t
            px, py = radius * math.cos(angle) + rng.gauss(0, spread), radius * math.sin(angle) + rng.gauss(0, spread)
            tint = rng.choice(("#a9c1ff", "#c9d6ff", "#ffffff", "#ffc7d9"))
            arms.append(f'<circle cx="{n(px)}" cy="{n(py)}" r="{n(rng.uniform(0.6, 2.0))}" fill="{tint}" '
                        f'opacity="{0.95 - 0.5 * t:.2f}"/>')
    arms.append('<circle r="26" fill="url(#glow)"/>')
    place(560, 112, -20, 0.72, "".join(arms))
    place(712, 66, 24, 1, '<ellipse rx="62" ry="7" fill="url(#haze)"/><ellipse rx="54" ry="3.4" fill="#ffe3b8" opacity=".85"/>'
                          '<ellipse rx="14" ry="8" fill="url(#glow)"/><rect x="-50" y="-0.7" width="100" height="1.4" fill="#3a2418" opacity=".7"/>')
    place(806, 154, -12, 0.78, '<circle r="44" fill="url(#glow)" opacity=".8"/><circle r="20" fill="url(#glow)"/>')
    svg.add('<text x="40" y="104" font-size="46" font-weight="700" fill="#ffffff">deepGalaxy</text>')
    svg.add('<text x="42" y="136" font-size="17" fill="#c8d3f5">What did the volunteers see in this galaxy?</text>')
    svg.add('<text x="42" y="160" font-size="14" fill="#93a1cf">10 questions, 30 vote shares, one picture</text>')
    return svg.done()


FIGURES = {"banner": draw_banner, "approaches": draw_approaches, "votes": draw_votes, "readings": draw_readings,
           "size": draw_size, "lfm3": draw_lfm3}


def render() -> dict[str, str]:
    files = {f"{name}-{mode}.svg": draw(theme) for name, draw in FIGURES.items() if name != "banner"
             for mode, theme in THEMES.items()}
    files["banner.svg"] = draw_banner(THEMES["dark"])
    return files


def main(argv: list[str]) -> int:
    files = render()
    if "--check" in argv:
        stale = [name for name, text in files.items() if not (OUT / name).exists() or (OUT / name).read_text() != text]
        print(f"{len(files) - len(stale)} of {len(files)} figures are as the tables give them", *stale, sep="\n  ")
        return 1 if stale else 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (OUT / name).write_text(text)
        print(f"{OUT.relative_to(REPO) / name}  {len(text.encode())} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
