"""The source check of the search over programs (search/program_check.py), a test per rule."""

from pathlib import Path

import pytest

from search.program_check import check_source, declared

REPO = Path(__file__).resolve().parent.parent

GOOD = '''import dspy

from search import program_api as api

IDEA = "One call, the plain prompt."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(api.SEED_INSTRUCTIONS))

    def forward(self, image):
        return api.result(api.parse(api.ask(self.predict, image)))
'''


def with_line(line: str, where: str = "forward") -> str:
    """GOOD with one more line in ``forward`` or at the top of the file."""
    if where == "top":
        return line + "\n" + GOOD
    return GOOD.replace("    def forward(self, image):\n", f"    def forward(self, image):\n        {line}\n")


def refused(source: str, *words) -> list[str]:
    problems = check_source(source)
    assert problems, "the file was accepted"
    text = " ".join(problems)
    for w in words:
        assert w in text, (w, problems)
    return problems


@pytest.mark.parametrize("name", ["given_stage_d.py", "tree_fewshot.py"])
def test_the_files_of_search_programs_pass(name):
    text = (REPO / "search" / "programs" / name).read_text()
    assert check_source(text) == []
    assert declared(text)["idea"]


def test_a_plain_file_passes():
    assert check_source(GOOD) == []
    assert declared(GOOD) == {"idea": "One call, the plain prompt.", "has_optimise": False, "optimisers": []}


def test_what_a_file_must_hold():
    refused(GOOD.replace('IDEA = "One call, the plain prompt."\n', ""), "IDEA")
    refused(GOOD.replace("class Program(dspy.Module)", "class Other(dspy.Module)"), "class Program")
    refused(GOOD + "\n\ndef optimise(program, more):\n    return program\n", "optimise")
    refused("def broken(:\n", "syntax error")


@pytest.mark.parametrize("module", ["numpy", "scipy.optimize", "sklearn.linear_model", "torch", "peft", "os",
                                    "pathlib", "subprocess", "urllib.request", "datasets", "vlm.data",
                                    "search.program_run", "statistics", "pickle", "importlib"])
def test_imports_outside_the_whitelist(module):
    refused(with_line(f"import {module}", "top"), f"imports {module}")
    top, _, leaf = module.rpartition(".")
    if top:
        refused(with_line(f"from {top} import {leaf}", "top"), "imports")


def test_imports_inside_the_whitelist():
    for line in ("import re", "import math", "import json", "from concurrent.futures import ThreadPoolExecutor",
                 "from dspy.teleprompt import BootstrapFewShot", "import search.program_api as api2"):
        assert check_source(with_line(line, "top")) == [], line


@pytest.mark.parametrize("call", ["np.linalg.lstsq(a, b)", "curve_fit(f, x, y)", "scipy.optimize.minimize(f, x0)",
                                  "model.fit(x, y)", "loss.backward()", "LinearRegression()",
                                  "statistics.linear_regression(x, y)", "least_squares(f, x0)", "x.polyfit(1)"])
def test_fitting_functions(call):
    refused(with_line(call), "fits no numbers")


@pytest.mark.parametrize("name", ["BootstrapFinetune", "GRPO", "BetterTogether", "Embedder", "KNNFewShot",
                                  "PythonInterpreter", "LM", "BaseLM"])
def test_dspy_parts_that_train_embed_run_code_or_make_a_model(name):
    refused(with_line(f"x = dspy.{name}()"), f"dspy.{name}")


@pytest.mark.parametrize("literal", ["T = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]", "T = (1, 2, 3, 4, 5, 6)",
                                     "T = {'a': 0.3, 'b': 0.2, 'c': 0.1, 'd': 0.1, 'e': 0.1, 'f': 0.2}",
                                     "T = [[0.1, 0.2, 0.3], [0.4, 0.5, -0.6]]", "T = {1, 2, 3, 4, 5, 6}"])
def test_literal_with_more_than_five_numbers(literal):
    refused(with_line(literal, "top"), "literal holding 6 numbers")


def test_literal_with_five_numbers_is_allowed():
    assert check_source(with_line("T = [0.1, 0.2, 0.3, 0.4, 0.5]", "top")) == []
    assert check_source(with_line("T = ['a', 'b', 'c', 'd', 'e', 'f', 'g']", "top")) == []


@pytest.mark.parametrize("line", ["open('x.txt')", "exec('x = 1')", "eval('1')", "__import__('os')",
                                  "compile('1', 'f', 'eval')", "self.predict.save('p.json')", "dspy.load('p')",
                                  "x = dspy.Image.from_path('a.png')", "x = dspy.Image('a.png')", "p.read_text()",
                                  "globals()"])
def test_files_and_code_of_its_own(line):
    refused(with_line(line))


@pytest.mark.parametrize("line", ["ids = 'vlm/splits/val_ids.txt'", "s = 'val'", "s = 'test'", "s = 'test_subset'",
                                  "x = api.test_subset()", "x = GalaxySplit('train')", "f = 'train-0.parquet'",
                                  "d = 'GZ2_DIR'", "s = 'the validation pool'"])
def test_names_the_validation_or_test_splits(line):
    refused(with_line(line))


@pytest.mark.parametrize("line", ["x = api._ctx", "x = api.pool.__globals__", "x = getattr(api, '_ctx')",
                                  "x = getattr(api, name)", "x = __builtins__", "x = api.lm().__dict__",
                                  "x = api.handover.__closure__", "setattr(api, '_ctx', None)"])
def test_private_parts_of_what_it_is_handed(line):
    refused(with_line(line))


def test_own_private_state_is_allowed():
    assert check_source(with_line("self._calls = 1")) == []
    assert check_source(with_line("x = getattr(self, 'predict', None)")) == []


def test_declared_names_the_optimisers():
    text = (REPO / "search" / "programs" / "tree_fewshot.py").read_text()
    assert declared(text) == {"idea": declared(text)["idea"], "has_optimise": True, "optimisers": ["BootstrapFewShot"]}


# modules reached through other modules
@pytest.mark.parametrize("top, line", [
    ("import typing", "typing.sys.modules['subprocess'].run(['true'])"),
    ("", "x = api.os.environ"),
    ("import typing as t", "t.sys.modules"),
    ("from typing import sys", "sys.modules"),
    ("from typing import sys as s", "s.platform"),
    ("import typing", "x = typing\n        x.sys.modules"),
    ("import typing", "x = [typing][0]"),
    ("import json", "json.decoder.re"),
    ("import collections", "collections.abc.sys"),
    ("import re", "x = re.enum"),
    ("import functools", "functools.partial(print, functools)"),
    ("import operator", "operator.attrgetter('sys.modules')"),
    ("import operator", "operator.methodcaller('system', 'true')"),
    ("import typing", "getattr(typing, 'sys')"),
    ("", "x = '{0.sys}'.format(api)"),
    ("", "x = '{x.__class__}'.format(x=self)"),
    ("import typing", "typing.get_type_hints(self)"),
    ("", "x = self.forward.gi_frame.f_back.f_globals"),
    ("", "x = self.environ"),
    ("", "x = 'subprocess'"),
    ("import search.program_api as p", "p.os.environ"),
    ("from search import program_api as q", "q._ctx"),
    ("from search.program_api import _install", "x = 1"),
    ("from search.program_api import dspy as d", "x = 1"),
    ("import search.program_api", "search.program_run.child"),
    ("", "x = dspy.settings.lm"),
    ("", "x = dspy.utils"),
    ("from dspy import settings", "x = 1"),
    ("import concurrent.futures", "concurrent.interpreters"),
])
def test_modules_reached_through_other_modules(top, line):
    source = with_line(line)
    if top:
        source = source.replace("import dspy\n", top + "\nimport dspy\n", 1)
    refused(source)


def test_the_interface_and_dspy_names_that_are_allowed():
    for line in ("x = api.lm()", "x = api.pool()", "x = dspy.ChainOfThought(api.GalaxyVotes)",
                 "x = dspy.teleprompt.BootstrapFewShot(metric=api.metric)", "x = dspy.GEPA",
                 "x = 'smooth: {smooth} featured: {featured}'.format(smooth=1, featured=2)", "x = random.random()",
                 "x = time.time()", "x = collections.abc.Mapping", "x = concurrent.futures.ThreadPoolExecutor"):
        source = with_line(line).replace("import dspy\n", "import collections.abc\nimport concurrent.futures\n"
                                                           "import random\nimport time\nimport dspy\n", 1)
        assert check_source(source) == [], (line, check_source(source))


def test_dspy_names_exist():
    dspy = pytest.importorskip("dspy")
    from search.program_check import DSPY_NAMES

    assert [n for n in DSPY_NAMES if not hasattr(dspy, n)] == []


def test_api_names_are_the_interface():
    from search.program_check import API_NAMES

    assert {"lm", "pool", "proposer_lm", "handover", "ask", "result", "metric"} <= API_NAMES
    assert not any(n.startswith("_") for n in API_NAMES)
