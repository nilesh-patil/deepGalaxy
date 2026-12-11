"""The copy of the question tree equals the original, and the analyses run without dspy."""

import subprocess
import sys
from pathlib import Path

import pytest


def test_copy_equals_the_tree_of_the_program_api():
    pytest.importorskip("dspy")
    from search import program_api, question_tree

    assert question_tree.FIRST_QUESTION == program_api.FIRST_QUESTION
    assert question_tree.FOLLOW_UP == program_api.FOLLOW_UP
    assert list(question_tree.FOLLOW_UP) == list(program_api.FOLLOW_UP)


def test_analyses_import_without_dspy():
    code = ("import sys; sys.modules['dspy'] = None\n"
            "import search.analyses as an, search.question_tree\n"
            "assert 'search.program_api' not in sys.modules\n"
            "import numpy as np; from vlm.data import QUESTION_SLICES\n"
            "f = np.full((2, max(s.stop for s in QUESTION_SLICES.values())), 0.5)\n"
            "an.tree_reach(f, False); an.tree_paths()\n"
            "assert 'search.program_api' not in sys.modules\n")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).resolve().parents[1])
