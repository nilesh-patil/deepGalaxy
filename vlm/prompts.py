"""Prompt texts, answer formats and the parser of the text route. Every stage uses the same parser."""

from __future__ import annotations

import re

import numpy as np

from .data import N_ANSWERS, QUESTION_SLICES, QUESTIONS

_FORMAT_LINES = "\n".join(
    f"{q}: " + " ".join(f"{a}=N" for a in answers) for q, answers in QUESTIONS.items()
)

SEED_PROMPT = (
    "This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers "
    "answered ten questions about its shape. For each question, estimate what percentage of "
    "volunteers chose each answer.\n\n"
    "Answer with exactly ten lines in this format, replacing each N with a whole number from "
    "0 to 100. The numbers on a line must add up to 100.\n\n" + _FORMAT_LINES
)

COMPACT_PROMPT = (
    "Galaxy Zoo vote percentages for this galaxy, ten lines, one per question, in the order: "
    + "; ".join(f"{q} ({', '.join(a)})" for q, a in QUESTIONS.items())
    + "."
)

HEAD_PROMPT = "Describe the morphology of this galaxy."

PROMPTS = {"seed": SEED_PROMPT, "compact": COMPACT_PROMPT, "head": HEAD_PROMPT}


def format_target(fractions: np.ndarray, style: str = "named") -> str:
    """Vote fractions (30 values, no NaN) as the text the model should write."""
    lines = []
    for q, sl in QUESTION_SLICES.items():
        pct = np.rint(np.clip(fractions[sl], 0.0, 1.0) * 100).astype(int)
        if style == "named":
            lines.append(f"{q}: " + " ".join(f"{a}={p}" for a, p in zip(QUESTIONS[q], pct)))
        elif style == "compact":
            lines.append(" ".join(str(p) for p in pct))
        else:
            raise ValueError(style)
    return "\n".join(lines)


_NUM = r"(\d+(?:\.\d+)?)"


def _to_fractions(tokens: list[str]) -> list[float]:
    vals = [float(t) for t in tokens]
    as_fraction = all(v <= 1.0 for v in vals) and any("." in t for t in tokens)
    return vals if as_fraction else [v / 100.0 for v in vals]


def parse_answer(text: str) -> np.ndarray:
    """Read a reply into 30 fractions. What cannot be read stays NaN."""
    out = np.full(N_ANSWERS, np.nan, dtype=np.float64)
    if not text:
        return out
    found_key = False
    for q, sl in QUESTION_SLICES.items():
        m = re.search(rf"^[^\S\n]*[\"'*`-]*{re.escape(q)}[\"'*`]*\s*:(.*)$", text, flags=re.M | re.I)
        if not m:
            continue
        found_key = True
        rest = m.group(1)
        answers = QUESTIONS[q]
        named = []
        for a in answers:
            mm = re.search(rf"(?<![\w.-]){re.escape(a)}[\"'*`]*\s*[=:]\s*{_NUM}", rest, flags=re.I)
            named.append(mm.group(1) if mm else None)
        if all(v is not None for v in named):
            out[sl] = _to_fractions(named)
            continue
        nums = re.findall(_NUM, rest)
        if not any(v is not None for v in named) and len(nums) == len(answers):
            out[sl] = _to_fractions(nums)
    if not found_key:
        rows = [re.findall(_NUM, line) for line in text.strip().splitlines() if line.strip()]
        if len(rows) == len(QUESTIONS) and all(
            len(r) == len(a) for r, a in zip(rows, QUESTIONS.values())
        ):
            for r, sl in zip(rows, QUESTION_SLICES.values()):
                out[sl] = _to_fractions(r)
    return out


def reply_after_reasoning(tok, ids) -> str | None:
    """The text after the reasoning block of a reply given as token ids, None if the block was never closed."""
    ids = [int(i) for i in ids]
    end = tok.convert_tokens_to_ids("</think>")
    if isinstance(end, int) and end != tok.unk_token_id and end in ids:
        last = len(ids) - 1 - ids[::-1].index(end)
        return tok.decode(ids[last + 1:], skip_special_tokens=True).strip()
    text = tok.decode(ids, skip_special_tokens=True)
    return text.rsplit("</think>", 1)[1].strip() if "</think>" in text else None
