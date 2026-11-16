"""The source check of the search over programs (variant A of ``results/protocol_dspy_autoresearch.md``).

It reads a candidate file without running it and lists the reasons to refuse it. This catches mistakes but is no
sandbox, so candidates run only on GPU VMs that hold no credentials. A file is refused if it

* is not valid Python, has no ``IDEA = "<one line>"`` or ``class Program``, or its ``optimise`` does not take one
  argument
* imports anything besides ``STDLIB``, ``search.program_api``, ``dspy`` and a few of its packages
* uses a part of DSPy outside ``DSPY_NAMES`` or of ``search.program_api`` outside its ``__all__``
* fits numbers (least squares, estimators, ``backward``), or uses DSPy to train weights, build embeddings, run code,
  touch files or make a language model of its own
* has a literal with more than five numbers in it
* opens files or runs code (``open``, ``exec``, ``eval``)
* names the validation or test splits or their files
* reaches private attributes, frames or code objects, or uses ``getattr`` or a format string to get at them
* reaches a module through another one (``typing.sys``), or names ``os``, ``subprocess`` and the like anywhere

What a program computes from the replies cannot be checked here. The winner's file is read by hand for that before it
is scored on more than the 300 (``winner_check.json``).
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

STDLIB = frozenset({"__future__", "collections", "concurrent", "copy", "dataclasses", "enum", "functools",
                    "itertools", "json", "math", "operator", "random", "re", "string", "textwrap", "threading",
                    "time", "typing"})
STDLIB_SUBMODULES = frozenset({"concurrent.futures", "collections.abc"})
DSPY_MODULES = frozenset({"dspy", "dspy.teleprompt", "dspy.predict", "dspy.adapters", "dspy.signatures",
                          "dspy.primitives", "dspy.evaluate"})
API_MODULE = "search.program_api"
# names of dspy a candidate may use
DSPY_NAMES = frozenset({"Module", "Predict", "ChainOfThought", "Parallel", "Refine", "BestOfN", "MultiChainComparison",
                        "majority", "Signature", "InputField", "OutputField", "Example", "Prediction", "Image",
                        "History", "context", "Adapter", "ChatAdapter", "JSONAdapter", "XMLAdapter",
                        "BootstrapFewShot", "BootstrapFewShotWithRandomSearch", "BootstrapRS", "LabeledFewShot",
                        "MIPROv2", "COPRO", "GEPA", "SIMBA", "InferRules", "Ensemble", "Evaluate", "teleprompt",
                        "predict", "adapters", "signatures", "primitives", "evaluate"})


def _api_names() -> frozenset:
    """``__all__`` of search/program_api.py, read without an import because dspy may be missing."""
    tree = ast.parse((Path(__file__).resolve().parent / "program_api.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            return frozenset(ast.literal_eval(node.value))
    raise RuntimeError("search/program_api.py has no __all__")


API_NAMES = _api_names()
# ways to files, processes, the network or the interpreter, refused as an attribute or an imported name (REACH_STRINGS
# also as a string)
REACH = frozenset({"os", "posix", "nt", "sys", "subprocess", "importlib", "builtins", "socket", "ssl", "pathlib",
                   "shutil", "ctypes", "multiprocessing", "pty", "runpy", "codeop", "pickle", "marshal", "shelve",
                   "copyreg", "urllib", "http", "ftplib", "smtplib", "asyncio", "tempfile", "fcntl", "mmap",
                   "zipimport", "pkgutil", "sysconfig", "getpass", "pwd", "webbrowser", "linecache", "requests",
                   "httpx", "urllib3", "aiohttp", "litellm", "huggingface_hub", "cloudpickle", "joblib",
                   "modules", "environ", "environb", "getenv", "putenv", "get_type_hints", "ForwardRef",
                   "evaluate_forward_ref", "get_annotations"})
REACH_STRINGS = frozenset({"os", "sys", "subprocess", "importlib", "builtins", "socket", "shutil", "pathlib",
                           "ctypes", "multiprocessing", "pty", "runpy", "posix", "pickle", "marshal", "environ",
                           "modules"})
# refused in an attribute chain that starts at a module
MODULE_NAMES = frozenset(sys.stdlib_module_names) | REACH | frozenset({
    "numpy", "torch", "scipy", "sklearn", "pandas", "datasets", "transformers", "peft", "jax", "gepa", "optuna",
    "pydantic", "diskcache", "tenacity", "anyio", "magicattr", "json_repair", "cachetools", "orjson", "ujson",
    "vlm", "search", "cnn", "encoders", "baseline"})
FRAME_ATTR = re.compile(r"^(f|gi|cr|ag|tb|co)_[a-z]")
NAME_GETTERS = frozenset({"attrgetter", "methodcaller"})
FORMAT_FIELD = re.compile(r"\{\s*(\d+|[A-Za-z_]\w*)?\s*[.\[]")

FITTING = frozenset({"fit", "fit_transform", "partial_fit", "fit_predict", "lstsq", "curve_fit", "minimize",
                     "minimize_scalar", "least_squares", "leastsq", "polyfit", "linear_regression", "backward",
                     "zero_grad", "LinearRegression", "LogisticRegression", "Ridge", "RidgeCV", "Lasso",
                     "ElasticNet", "IsotonicRegression", "GradientBoostingRegressor", "RandomForestRegressor",
                     "MLPRegressor", "SGDRegressor", "SVR", "KNeighborsRegressor", "differential_evolution",
                     "basinhopping", "nnls", "optimize"})
DSPY_REFUSED = frozenset({"BootstrapFinetune", "GRPO", "BetterTogether", "Embedder", "Embeddings", "KNN",
                          "KNNFewShot", "ColBERTv2", "Retrieve", "PythonInterpreter", "CodeAct",
                          "ProgramOfThought", "LM", "BaseLM", "configure_cache", "datasets", "load", "save",
                          "load_state", "from_path", "from_url", "from_file", "finetune", "streamify",
                          "Image", "Audio", "File"})
ANNOTATION_ONLY = frozenset({"Image"})   # allowed as a field type, not to be called
FILE_NAMES = frozenset({"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals",
                        "locals", "vars", "memoryview", "help", "exit", "quit"})
FILE_METHODS = frozenset({"open", "read_text", "read_bytes", "write_text", "write_bytes", "readlines", "loadtxt",
                          "read_csv", "read_parquet", "load_dataset", "urlopen", "system", "popen"})
NAME_ATTRS = frozenset({"getattr", "setattr", "hasattr", "delattr"})
SPLIT_WORDS = frozenset({"val", "valid", "validation", "test", "test_subset", "full_test", "testset_full"})
SPLIT_PATTERN = re.compile(
    r"val_ids|val_pool|validation_pool|validation pool|test_subset|test_ids|test split|test_split|"
    r"vlm[./]splits|splits/|GalaxySplit|read_val|read_test|\.parquet|GZ2_DIR|galaxy-data|mwalmsley|"
    r"program_pool_ids", re.I)
MAX_NUMBERS = 5
OPTIMISERS = ("GEPA", "MIPROv2", "BootstrapFewShotWithRandomSearch", "BootstrapFewShot", "LabeledFewShot", "COPRO",
              "SIMBA", "BootstrapRS", "InferRules", "Ensemble")


def _is_number(node) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex)) \
        and not isinstance(node.value, bool)


def _numbers_in_literal(node) -> int:
    if _is_number(node):
        return 1
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return sum(_numbers_in_literal(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return sum(_numbers_in_literal(e) for e in list(node.values) + [k for k in node.keys if k is not None])
    return 0


def _root_name(node) -> str | None:
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.value if not isinstance(node, ast.Call) else node.func
    return node.id if isinstance(node, ast.Name) else None


def _import_problems(tree) -> list[str]:
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                problems.append("relative import: a candidate imports only dspy, search.program_api and the "
                                "standard-library modules " + ", ".join(sorted(STDLIB)))
                continue
            base = node.module or ""
            if base == "search":
                mods = [f"search.{a.name}" for a in node.names]
            elif base == "dspy":
                mods = ["dspy"] + [f"dspy.{a.name}" for a in node.names if a.name in ("teleprompt", "predict",
                                                                                     "adapters", "signatures",
                                                                                     "primitives", "evaluate")]
                problems += [f"imports dspy.{a.name}: not for candidates" for a in node.names if a.name in DSPY_REFUSED]
                problems += [f"imports dspy.{a.name}: not among the parts of DSPy for candidates (DSPY_NAMES)"
                             for a in node.names if a.name not in DSPY_NAMES and a.name not in DSPY_REFUSED]
            else:
                mods = [base]
            if base == API_MODULE:
                problems += [f"imports {a.name} from search.program_api: not part of its interface (__all__)"
                             for a in node.names if a.name not in API_NAMES]
            for a in node.names:
                full = f"{base}.{a.name}"
                if full in STDLIB_SUBMODULES or full in DSPY_MODULES or full == API_MODULE:
                    continue
                if a.name in REACH or a.name in MODULE_NAMES:
                    problems.append(f"imports {a.name} from {base}: a module reached through another module")
        else:
            continue
        for m in mods:
            top = m.split(".")[0]
            ok = (m in STDLIB or m in STDLIB_SUBMODULES or m == API_MODULE
                  or (top == "dspy" and any(m == d or m.startswith(d + ".") for d in DSPY_MODULES)))
            if not ok:
                problems.append(f"imports {m}: a candidate imports only dspy, search.program_api and the "
                                "standard-library modules " + ", ".join(sorted(STDLIB)))
    return problems


def _module_aliases(tree) -> dict[str, list[str]]:
    """Names the file binds to modules: name -> dotted path."""
    aliases: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    aliases[a.asname] = a.name.split(".")
                else:
                    aliases[a.name.split(".")[0]] = [a.name.split(".")[0]]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            for a in node.names:
                full = f"{node.module}.{a.name}"
                if full in STDLIB_SUBMODULES or full in DSPY_MODULES or full == API_MODULE:
                    aliases[a.asname or a.name] = full.split(".")
    return aliases


def _chain(node) -> tuple[str | None, list[str]]:
    """``a.b.c`` -> ("a", ["b", "c"]), with None for a root that is not a plain name."""
    links = []
    while isinstance(node, ast.Attribute):
        links.append(node.attr)
        node = node.value
    return (node.id if isinstance(node, ast.Name) else None), links[::-1]


def _reach_problems(tree) -> list[str]:
    """Modules reached through other modules, names outside the interface, modules used as values."""
    problems = []
    aliases = _module_aliases(tree)
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.Name) and node.id in aliases and isinstance(node.ctx, ast.Load):
            parent = parents.get(node)
            if not (isinstance(parent, ast.Attribute) and parent.value is node):
                problems.append(f"line {line}: uses the module {node.id} as a value: a module is only named to reach "
                                "one of its parts")
        if not isinstance(node, ast.Attribute):
            continue
        parent = parents.get(node)
        if isinstance(parent, ast.Attribute) and parent.value is node:
            continue   # only the outermost attribute of a chain is checked
        root, links = _chain(node)
        if root not in aliases:
            continue
        path = aliases[root] + links
        if path[0] == "search":
            if path[:2] != ["search", "program_api"]:
                problems.append(f"line {line}: uses {'.'.join(path)}: a candidate is handed search.program_api only")
            elif len(path) > 2 and path[2] not in API_NAMES:
                problems.append(f"line {line}: uses api.{path[2]}: not part of the interface (search.program_api.__all__)")
            continue
        if path[0] == "dspy":
            if len(path) > 1 and path[1] not in DSPY_NAMES and path[1] not in DSPY_REFUSED:
                problems.append(f"line {line}: uses dspy.{path[1]}: not among the parts of DSPy for candidates "
                                "(DSPY_NAMES)")
        if path[0] == "concurrent" and len(path) > 1 and path[1] != "futures":
            problems.append(f"line {line}: uses {'.'.join(path[:2])}: not for candidates")
        for i in range(len(aliases[root]), len(path)):
            name, before = path[i], path[i - 1]
            if ".".join(path[:i + 1]) in STDLIB_SUBMODULES | DSPY_MODULES or name == before:
                continue
            if name in MODULE_NAMES:
                problems.append(f"line {line}: uses {'.'.join(path[:i + 1])}: a module reached through another module")
                break
    return problems


def check_source(source: str) -> list[str]:
    """Reasons to refuse a candidate file, empty if there are none."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error line {exc.lineno}: {exc.msg}"]
    problems = _import_problems(tree) + _reach_problems(tree)

    tags = declared(source)
    if not (isinstance(tags.get("idea"), str) and tags["idea"].strip() and "\n" not in tags["idea"].strip()):
        problems.append('no IDEA = "<one line>" at the top level of the file')
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    if "Program" not in classes:
        problems.append("no class Program(dspy.Module)")
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == "optimise":
            if len(n.args.args) != 1 or n.args.vararg or n.args.kwarg or n.args.kwonlyargs:
                problems.append("optimise must take exactly one argument, the program")

    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
            count = _numbers_in_literal(node)
            if count > MAX_NUMBERS:
                problems.append(f"line {line}: a literal holding {count} numbers (at most {MAX_NUMBERS}): a candidate "
                                "carries no table of values of its own")
        if isinstance(node, ast.Name):
            if node.id in FILE_NAMES:
                problems.append(f"line {line}: uses {node.id}: a candidate opens no file and runs no code of its own")
            elif node.id.startswith("__") and node.id not in ("__name__",):
                problems.append(f"line {line}: uses {node.id}: not for candidates")
            elif node.id in FITTING:
                problems.append(f"line {line}: uses {node.id}: a candidate fits no numbers of its own")
        if isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") and attr != "__init__":
                problems.append(f"line {line}: uses .{attr}: not for candidates")
            elif attr.startswith("_") and not attr.startswith("__") and _root_name(node.value) != "self":
                problems.append(f"line {line}: uses .{attr}: a private part of something it was handed")
            if attr in REACH:
                problems.append(f"line {line}: uses .{attr}: a candidate reaches no module, process, file or "
                                "environment through what it is handed")
            if FRAME_ATTR.match(attr):
                problems.append(f"line {line}: uses .{attr}: frames and code objects are not for candidates")
            if attr in FILE_METHODS:
                problems.append(f"line {line}: uses .{attr}: a candidate opens no file and reaches no data of its own")
            if attr in FITTING:
                problems.append(f"line {line}: uses .{attr}: a candidate fits no numbers of its own")
            if _root_name(node) == "dspy" and attr in DSPY_REFUSED and attr not in ANNOTATION_ONLY:
                problems.append(f"line {line}: uses dspy.{attr}: not for candidates (training, embeddings, code, "
                                "files or a model of its own)")
            elif attr in ("save", "load", "load_state", "from_path", "from_url", "from_file"):
                problems.append(f"line {line}: uses .{attr}: a candidate reads and writes no file; the harness saves "
                                "what is handed over")
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
            if name in ANNOTATION_ONLY and _root_name(func) == "dspy":
                problems.append(f"line {line}: makes a dspy.{name}: images come from the harness only")
            if name in NAME_ATTRS:
                arg = node.args[1] if len(node.args) > 1 else None
                if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str) and not arg.value.startswith("_")
                        and arg.value not in REACH and arg.value not in MODULE_NAMES):
                    problems.append(f"line {line}: {name} with a name that is not a plain public string")
            if name in NAME_GETTERS:
                ok = bool(node.args) and not node.keywords and all(
                    isinstance(x, ast.Constant) and isinstance(x.value, str)
                    and all(part and not part.startswith("_") and part not in REACH and part not in MODULE_NAMES
                            and part not in FILE_METHODS and part not in FITTING for part in x.value.split("."))
                    for x in node.args)
                if not ok:
                    problems.append(f"line {line}: {name} with a name that is not a plain public string")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.strip() in REACH_STRINGS:
                problems.append(f"line {line}: the string {node.value.strip()!r} names a module that is not for "
                                "candidates")
            if FORMAT_FIELD.search(node.value):
                problems.append(f"line {line}: a format field that reaches an attribute or an item: not for "
                                "candidates")
            if node.value.strip().lower() in SPLIT_WORDS:
                problems.append(f"line {line}: names the split {node.value.strip()!r}: a candidate sees the program "
                                "pool only")
    for m in SPLIT_PATTERN.finditer(source):
        line = source.count("\n", 0, m.start()) + 1
        problems.append(f"line {line}: names {m.group(0)!r}: a candidate names no validation or test split and no "
                        "data file")
    seen, out = set(), []
    for p in problems:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def declared(source: str) -> dict:
    """The IDEA of a file, whether it has an optimisation step and the DSPy optimisers it names, read without running
    it."""
    out: dict = {"idea": None, "has_optimise": False, "optimisers": []}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return out
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id == "IDEA":
            try:
                out["idea"] = ast.literal_eval(node.value)
            except ValueError:
                out["idea"] = None
        if isinstance(node, ast.FunctionDef) and node.name == "optimise":
            out["has_optimise"] = True
    names = {n.attr if isinstance(n, ast.Attribute) else n.id for n in ast.walk(tree)
             if isinstance(n, (ast.Attribute, ast.Name))}
    found = [o for o in OPTIMISERS if o in names]
    if "BootstrapFewShotWithRandomSearch" in found and "BootstrapFewShot" in found and \
            not re.search(r"\bBootstrapFewShot\s*\(", source):
        found.remove("BootstrapFewShot")
    out["optimisers"] = found
    return out
