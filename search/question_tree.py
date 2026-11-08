"""The Galaxy Zoo 2 question tree, for analyses that run without dspy.

A copy of ``FIRST_QUESTION`` and ``FOLLOW_UP`` in ``search/program_api.py``, which ``tests/test_question_tree.py``
checks.
"""

from __future__ import annotations

from vlm.data import QUESTIONS as _QUESTIONS

QUESTIONS: dict[str, tuple[str, ...]] = {q: tuple(a) for q, a in _QUESTIONS.items()}

FIRST_QUESTION = "smooth-or-featured"
# The questions each answer leads to. In the full tree "something-odd: yes" leads to an odd-feature question, which is
# not among the ten scored ones.
FOLLOW_UP: dict[tuple[str, str], tuple[str, ...]] = {
    ("smooth-or-featured", "smooth"): ("how-rounded",),
    ("smooth-or-featured", "featured-or-disk"): ("disk-edge-on",),
    ("smooth-or-featured", "artifact"): (),
    ("disk-edge-on", "yes"): ("bulge-shape",),
    ("disk-edge-on", "no"): ("bar",),
    ("bar", "yes"): ("has-spiral-arms",),
    ("bar", "no"): ("has-spiral-arms",),
    ("has-spiral-arms", "yes"): ("spiral-winding",),
    ("has-spiral-arms", "no"): ("bulge-size",),
    **{("spiral-winding", a): ("spiral-arm-count",) for a in QUESTIONS["spiral-winding"]},
    **{("spiral-arm-count", a): ("bulge-size",) for a in QUESTIONS["spiral-arm-count"]},
    **{("bulge-size", a): ("something-odd",) for a in QUESTIONS["bulge-size"]},
    **{("how-rounded", a): ("something-odd",) for a in QUESTIONS["how-rounded"]},
    **{("bulge-shape", a): ("something-odd",) for a in QUESTIONS["bulge-shape"]},
    ("something-odd", "yes"): (),
    ("something-odd", "no"): (),
}

assert set(FOLLOW_UP) == {(q, a) for q, answers in QUESTIONS.items() for a in answers}
