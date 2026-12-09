"""Source check of a variant B candidate (``results/protocol_dspy_autoresearch.md``, "Variant B").

The file has to pass the check of variant A (``search/program_check.py``) and must also contain

* ``CONFIG = {...}``, a literal mapping with the fine-tuning settings of the text route. ``CONFIG_KEYS`` lists the
  fields, ``vlm/config.py`` their ranges and defaults. Prompt and answer format are missing there because the program
  writes its own requests and target replies.
* ``def target_reply(request_text, fractions)``, the reply expected for a galaxy with known vote fractions.
  ``request_text`` is the last user turn, ``fractions`` the 30 fractions in the order of ``api.ANSWERS``, ``None`` where
  nobody was asked. It must depend on these two alone. The harness also calls it twice and refuses differing replies.

Proposed candidates have no optimisation step. The given first candidate may keep that of its variant A file, which is
not run.

The check catches mistakes. It is no sandbox, candidates run on VMs without credentials.
"""

from __future__ import annotations

import ast

from .program_check import check_source

CONFIG_KEYS = ("image_size", "processor_kwargs", "lora_rank", "lora_layers", "train_vision", "lr", "batch_size",
               "grad_accum", "grad_checkpoint", "augment", "warmup_steps", "weight_decay", "seed")
PURE_API = frozenset({"QUESTIONS", "ANSWERS", "N_VALUES", "FIRST_QUESTION", "FOLLOW_UP", "NO_VALUE", "FORMAT_LINES",
                      "SEED_INSTRUCTIONS", "question_slice"})
IMPURE_NAMES = frozenset({"random", "time", "datetime", "secrets", "uuid", "os", "sys", "threading", "hash", "id",
                          "globals", "locals", "vars", "dspy", "Program", "itertools", "functools", "input"})


def config_of(tree: ast.Module) -> tuple[ast.stmt | None, dict | None, list[str]]:
    """The CONFIG statement, its value and the problems found."""
    found = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
             and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "CONFIG"]
    if len(found) != 1:
        return None, None, ["the file must assign CONFIG (the fine-tuning config) exactly once, at module level"]
    try:
        value = ast.literal_eval(found[0].value)
    except ValueError:
        return found[0], None, [f"line {found[0].lineno}: CONFIG must be a literal mapping"]
    if not isinstance(value, dict):
        return found[0], None, [f"line {found[0].lineno}: CONFIG must be a mapping"]
    return found[0], value, config_problems(value)


def config_problems(cfg: dict) -> list[str]:
    from vlm import config as vconfig

    unknown = sorted(set(cfg) - set(CONFIG_KEYS))
    if unknown:
        return [f"CONFIG holds fields that are not searched in variant B: {unknown} (allowed: {list(CONFIG_KEYS)})"]
    try:
        vconfig.validate({**cfg, "route": "text"})
    except ValueError as exc:
        return [f"CONFIG: {exc}"]
    return []


def full_config(cfg: dict, model: str) -> dict:
    """The complete training config: the candidate's fields, defaults for the rest, and the text route."""
    from vlm import config as vconfig

    return vconfig.validate({**cfg, "model": model, "route": "text"})


def _target_problems(tree: ast.Module) -> list[str]:
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "target_reply"]
    if len(defs) != 1:
        return ["the file must define target_reply(request_text, fractions) exactly once, at module level"]
    fn = defs[0]
    problems = []
    args = fn.args
    if len(args.args) != 2 or args.vararg or args.kwarg or args.kwonlyargs or args.defaults:
        problems.append(f"line {fn.lineno}: target_reply takes exactly two arguments (request_text, fractions)")
    if fn.decorator_list:
        problems.append(f"line {fn.lineno}: target_reply has no decorator")
    if not ast.get_docstring(fn):   # protocol, Revision 3: it must say what it writes for an unasked question
        problems.append(f"line {fn.lineno}: target_reply needs a docstring that says what it writes, including for a "
                        "question nobody was asked (its fractions are None)")
    for node in ast.walk(fn):
        line = getattr(node, "lineno", fn.lineno)
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            problems.append(f"line {line}: target_reply keeps no state (global/nonlocal)")
        elif isinstance(node, (ast.Yield, ast.YieldFrom, ast.Await)):
            problems.append(f"line {line}: target_reply returns its reply; it is not a generator")
        elif isinstance(node, ast.Name) and node.id in IMPURE_NAMES:
            problems.append(f"line {line}: target_reply uses {node.id}: a target reply is a fixed function of the "
                            "request and the fractions alone")
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "api" \
                and node.attr not in PURE_API:
            problems.append(f"line {line}: target_reply uses api.{node.attr}: only the question tree "
                            f"({', '.join(sorted(PURE_API))}) may be used there")
    return problems


def check_text_source(source: str, proposal: bool = True) -> list[str]:
    """Reasons to refuse a variant B candidate, empty if it is accepted."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error line {exc.lineno}: {exc.msg}"]
    stmt, _, problems = config_of(tree)
    rest = source
    if stmt is not None:   # blank out CONFIG, or its numbers look like a table built into the program
        lines = source.splitlines(True)
        first, last = stmt.lineno - 1, stmt.end_lineno
        rest = "".join(lines[:first] + ["CONFIG = {}\n"] + ["\n"] * (last - first - 1) + lines[last:])
    problems += check_source(rest)
    problems += _target_problems(tree)
    if proposal and any(isinstance(n, ast.FunctionDef) and n.name == "optimise" for n in tree.body):
        problems.append("variant B has no optimisation step during the search: remove optimise()")
    return problems
