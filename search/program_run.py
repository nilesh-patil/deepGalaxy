"""One candidate of the search over programs, run and scored (variant A of ``results/protocol_dspy_autoresearch.md``).

Candidate code runs here, so use a machine without credentials, like the GPU VM on which ``search/program_search.py``
starts it. The model is reached through a chat-completions endpoint on the same machine (``vlm/serve.py``), started
here with ``--serve`` or already up (``--api-base``). An optimisation step can call the proposer through
``search/proposer_gate.py``, scoring cannot.

1. the source check (``search/program_check.py``)
2. a trial on the first ``--trial-n`` program-pool galaxies, with a round trip of saving and loading
3. the optimisation step on the whole program pool, stopped after ``--optimise-seconds``. The last program it handed
   over (``api.handover``) is scored, or the program as written if there was none
4. scoring on the first ``--val-n`` galaxies of the validation pool. More than ``--score-seconds`` is a failure

Steps 2 to 4 have their own processes, so a limit can stop whatever the candidate does. The search loop starts them as
three runs and closes the candidate's proposer token before the scoring.

``--out`` gets ``record.json``, the predictions and what is needed to score the program again: ``program.json``
(DSPy's own state, example galaxies by program-pool id), ``candidate.py`` and ``stored_prompt.txt``.

    # one candidate on the machine with the GPU (starts the endpoint itself)
    python -m search.program_run --job qwen35-08b --candidate search/programs/given_stage_d.py --out runs/x --serve

    # the same against an endpoint that is already up
    python -m search.program_run --job qwen35-08b --candidate f.py --out runs/x --api-base http://127.0.0.1:8000/v1

    # a saved program on another split (a test split needs the winner_check.json of the winner)
    python -m search.program_run --job qwen35-08b --score-saved runs/qwen35-08b/program_search/winner --split test_subset \
        --winner-check results/jobs/qwen35-08b/program_search/winner_check.json --out runs/x --serve
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
LIMITS = dict(trial_seconds=240, trial_n=20, optimise_seconds=1200, score_seconds=1200, val_n=300)
THREADS = 16                 # requests in flight
POOL_REF = "program_pool:"   # how a saved example names its galaxy
SPLITS = {"val": "the validation pool", "val_second": "the second 300 (ids 301 to 600 of the validation pool)",
          "test_subset": "the test subset", "test": "the full test split"}
TEST_SPLITS = ("test_subset", "test")
SERVE_CMD = os.environ.get("PROGRAM_SERVE_CMD", "")   # default: the model's serve task
PHASES = ("trial", "optimise", "score", "record")
RECORD = dict(n=20000, seconds=300)   # variant B: galaxies to record requests for, and the time limit
RECORD_TWO_HOUR = dict(n=0, seconds=1800)   # for the 2-hour run (0: the whole training split)


def candidate_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def stored_prompt_file(job: str) -> Path:
    return REPO / "results" / "jobs" / job / "prompts" / "d.txt"


def model_of(job: str) -> str:
    return json.loads((REPO / "results" / "jobs" / job / "job.json").read_text())["model"]


class Data:
    def __init__(self, synthetic: dict | None = None):
        self.synthetic = None
        if synthetic is not None:
            from .program_synthetic import SyntheticData

            self.synthetic = SyntheticData(**synthetic)

    def split(self, name: str, n: int | None = None, seed: int | None = None):
        if self.synthetic is not None:
            if name == "val_second":
                return Subset(self.synthetic.split("val", 600), 300, 300 + (n or 300))
            return self.synthetic.split(name, n)
        from vlm.data import GalaxySplit

        if name == "val_second":   # ids 301 to 600 of vlm/splits/val_ids.txt
            return Subset(GalaxySplit("val", n=600), 300, 300 + min(n or 300, 300))
        return GalaxySplit(name, n=n, seed=seed) if seed is not None else GalaxySplit(name, n=n)

    def reads_summary(self, folder) -> dict:
        if self.synthetic is not None:
            return self.synthetic.reads_summary(folder)
        from vlm import data

        return data.reads_summary(folder)

    def fingerprints(self) -> dict:
        if self.synthetic is not None:
            return {"data": "synthetic"}
        from vlm import data

        return {"splits": data.splits_fingerprint(), "program_pool_sha256": data.program_pool_sha256()}


class Subset:
    """Positions ``start`` to ``stop`` of a split."""

    def __init__(self, split, start: int, stop: int):
        self._split, self._start = split, start
        self.name = getattr(split, "name", "subset")
        self.ids = list(split.ids[start:stop])
        self.targets, self.votes = split.targets[start:stop], split.votes[start:stop]

    def __len__(self) -> int:
        return len(self.ids)

    def image(self, i: int):
        return self._split.image(self._start + i)

    def image_bytes(self, i: int) -> bytes:
        return self._split.image_bytes(self._start + i)


def answer_text(fractions, votes) -> str:
    from vlm.data import QUESTION_SLICES, QUESTIONS

    lines = []
    for j, (q, sl) in enumerate(QUESTION_SLICES.items()):
        if votes[j] < 1 or not np.all(np.isfinite(fractions[sl])):
            continue
        pct = np.rint(np.clip(fractions[sl], 0.0, 1.0) * 100).astype(int)
        lines.append(f"{q}: " + " ".join(f"{a}={p}" for a, p in zip(QUESTIONS[q], pct)))
    return "\n".join(lines)


def target_fractions(fractions, votes) -> list:
    """The 30 fractions for a candidate's ``target_reply``, None where nobody was asked."""
    from vlm.data import QUESTION_SLICES

    out = [None] * len(fractions)
    for j, sl in enumerate(QUESTION_SLICES.values()):
        if votes[j] >= 1 and np.all(np.isfinite(fractions[sl])):
            out[sl] = [float(v) for v in fractions[sl]]
    return out


def pool_examples(data: Data, n: int | None):
    """The program pool as the candidate gets it, and ``{image url: galaxy id}`` for saving examples."""
    import dspy

    from vlm.data import QUESTIONS

    split = data.split("program_pool", n)
    out, by_url = [], {}
    for i, gid in enumerate(split.ids):
        image = dspy.Image(split.image_bytes(i))
        fr = [None if not np.isfinite(v) else float(v) for v in split.targets[i]]
        votes = {q: int(v) for q, v in zip(QUESTIONS, split.votes[i])}
        out.append(dspy.Example(image=image, galaxy_id=gid, fractions=fr, votes=votes,
                                answer=answer_text(split.targets[i], split.votes[i])).with_inputs("image"))
        by_url[image.url] = gid
    return out, by_url


# the endpoint
class EndpointEngine:
    """A DSPy engine that sends requests to the endpoint and logs them. Sampled requests without a seed get seed 0,
    replies have at most 512 new tokens."""

    def __init__(self, base: str, served_name: str, log_path: Path, phase: str, timeout: float = 900):
        self._base, self._name, self._log, self._phase = base.rstrip("/"), served_name, Path(log_path), phase
        self._timeout, self._lock, self._t0 = timeout, threading.Lock(), time.time()

    def _note(self, **row):
        row = {"phase": self._phase, "kind": "model", "t": round(time.time() - self._t0, 2), **row}
        with self._lock, open(self._log, "a") as fh:
            fh.write(json.dumps(row) + "\n")

    def body(self, request) -> dict:
        from dspy.lm15 import ImagePart, InvalidRequestError, TextPart

        def part(p):
            if isinstance(p, TextPart):
                return {"type": "text", "text": p.text}
            if isinstance(p, ImagePart):
                url = p.url if p.url and p.url.startswith("data:") else f"data:{p.media_type};base64,{p.data}"
                return {"type": "image_url", "image_url": {"url": url}}
            raise InvalidRequestError(f"the endpoint takes text and images only, not {type(p).__name__}")

        messages = []
        if request.system:
            system = request.system if isinstance(request.system, str) else \
                "\n".join(getattr(p, "text", "") for p in request.system)
            messages.append({"role": "system", "content": system})
        for m in request.messages:
            role = "system" if m.role == "developer" else m.role
            messages.append({"role": role, "content": [part(p) for p in m.parts]})
        c = request.config
        temperature = float(c.temperature or 0.0)
        seed = c.seed
        if temperature > 0 and seed is None:
            seed = 0
        max_tokens = min(int(c.max_tokens or 256), 512)
        body = {"model": self._name, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if temperature > 0:
            body["seed"] = int(seed)
            if c.top_p is not None:
                body["top_p"] = float(c.top_p)
        if c.logprobs is not None:
            body["logprobs"] = True
            body["top_logprobs"] = max(0, min(int(c.logprobs), 20))
        return body

    def complete(self, request):
        from dspy.lm15 import (InvalidRequestError, Message, Response, ServerError, TextPart, TokenLogprob,
                               TopLogprob, TransportError, Usage)

        body = self.body(request)
        messages = body["messages"]
        images = sum(1 for m in messages if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image_url")
        start = time.time()
        raw = json.dumps(body).encode()
        try:
            req = urllib.request.Request(self._base + "/chat/completions", data=raw,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                reply = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:500]
            self._note(seconds=round(time.time() - start, 2), images=images, status=exc.code)
            if exc.code < 500:
                raise InvalidRequestError(f"the endpoint refused the request: {detail}", status=exc.code)
            raise ServerError(f"the endpoint failed: {detail}", status=exc.code)
        except (urllib.error.URLError, OSError) as exc:
            self._note(seconds=round(time.time() - start, 2), images=images, status="no answer")
            raise TransportError(f"no answer from the endpoint: {exc}")
        choice = reply["choices"][0]
        text = choice["message"]["content"] or " "   # an empty reply counts as no value
        lps = None
        if (choice.get("logprobs") or {}).get("content") is not None:
            lps = tuple(TokenLogprob(token=e["token"], logprob=float(e["logprob"]),
                                     top=tuple(TopLogprob(token=t["token"], logprob=float(t["logprob"]))
                                               for t in e.get("top_logprobs") or ()))
                        for e in choice["logprobs"]["content"])
        self._note(seconds=round(time.time() - start, 2), images=images, status=200, max_tokens=body["max_tokens"],
                   seed=body.get("seed"), temperature=body["temperature"], logprobs=body.get("top_logprobs"))
        return Response(id=None, model=request.model, message=Message.assistant([TextPart(text)]), finish_reason="stop",
                        usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0), logprobs=lps)


class CountedEngine:
    """The proposer's engine, with its calls logged."""

    def __init__(self, inner, log_path: Path, phase: str):
        self._inner, self._log, self._phase, self._lock = inner, Path(log_path), phase, threading.Lock()

    def complete(self, request):
        start = time.time()
        try:
            return self._inner.complete(request)
        finally:
            with self._lock, open(self._log, "a") as fh:
                fh.write(json.dumps({"phase": self._phase, "kind": "proposer", "seconds": round(time.time() - start, 1)}) + "\n")


class RecordingEngine(EndpointEngine):
    """Stands in for the model while training requests are recorded (variant B). It answers with the candidate's
    ``target_reply(request_text, fractions)`` and keeps the pair, with images named as ``galaxy`` or
    ``program_pool:<id>``. If log-probabilities are asked for, the target's first word is the one alternative."""

    def __init__(self, served_name: str, target_fn, pool_urls: dict, log_path: Path, pairs_path: Path):
        super().__init__("http://record.invalid", served_name, log_path, "record")
        self._target, self._pool = target_fn, pool_urls
        self._pairs = open(pairs_path, "w")
        self.galaxy = None   # (galaxy id, image url, 30 fractions with None where nobody was asked)
        self.n_pairs = 0

    def close(self):
        self._pairs.close()

    def complete(self, request):
        from dspy.lm15 import InvalidRequestError, Message, Response, TextPart, TokenLogprob, TopLogprob, Usage

        gid, url, fractions = self.galaxy
        body = self.body(request)
        for m in body["messages"]:
            if not isinstance(m["content"], list):
                continue
            for part in m["content"]:
                if part["type"] == "image_url":
                    u = part["image_url"]["url"]
                    if u == url:
                        part["image_url"] = {"ref": "galaxy"}
                    elif u in self._pool:
                        part["image_url"] = {"ref": POOL_REF + self._pool[u]}
                    else:
                        raise InvalidRequestError("a request holds an image that is neither the galaxy nor a program-pool "
                                                  "example; only those can be shown to the model")
        last = body["messages"][-1]
        content = last["content"]
        text = content if isinstance(content, str) else "\n\n".join(p["text"] for p in content if p["type"] == "text")
        target = self._target(text, list(fractions))
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"target_reply must return non-empty text, got {type(target).__name__}")
        if self.n_pairs < 50 and self._target(text, list(fractions)) != target:
            raise ValueError("target_reply gave two different replies to the same request and fractions")
        self._pairs.write(json.dumps({"id": gid, "body": body, "target": target}) + "\n")
        self.n_pairs += 1
        lps = None
        if body.get("logprobs"):
            first = target.split()[0]
            lps = (TokenLogprob(token=first, logprob=0.0, top=(TopLogprob(token=first, logprob=0.0),)),)
        return Response(id=None, model=request.model, message=Message.assistant([TextPart(target)]), finish_reason="stop",
                        usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0), logprobs=lps)


def wait_for_endpoint(base: str, seconds: float) -> None:
    end = time.time() + seconds
    while True:
        try:
            urllib.request.urlopen(base.rstrip("/") + "/models", timeout=5).read()
            return
        except Exception:
            if time.time() > end:
                raise RuntimeError(f"no endpoint at {base}")
            time.sleep(2)


def start_endpoint(model: str, served: str, port: int, log: Path, max_batch: int) -> subprocess.Popen:
    from vlm.models import MODELS

    serve = SERVE_CMD or f"pixi run --frozen -e {MODELS[model].env} serve"
    cmd = serve.split() + ["--model", model, "--name", served, "--port", str(port), "--max-batch", str(max_batch)]
    return subprocess.Popen(cmd, cwd=REPO, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)


# saving and loading a program
def save_program(program, path: Path, pool_ids: dict) -> None:
    """DSPy's own state file, with example images as program-pool ids."""
    import dspy

    copy = program.deepcopy()
    for _, pred in copy.named_predictors():
        pred.lm = None
        demos = []
        for demo in pred.demos:
            changes = {}
            for k, v in (demo.items() if hasattr(demo, "items") else dict(demo).items()):
                if isinstance(v, dspy.Image):
                    gid = pool_ids.get(v.url)
                    if gid is None:
                        raise ValueError("an example of the program holds an image that is not a program-pool galaxy")
                    changes[k] = POOL_REF + gid
            if isinstance(demo, dspy.Example):
                demos.append(demo.copy(**changes))
            else:
                demos.append({**dict(demo), **changes})
        pred.demos = demos
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.json")
    copy.save(str(tmp))
    os.replace(tmp, path)


def pool_refs(path: Path) -> set[str]:
    """Program-pool ids in the examples of a saved program."""
    found = set()

    def walk(x):
        if isinstance(x, str) and x.startswith(POOL_REF):
            found.add(x[len(POOL_REF):])
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(json.loads(Path(path).read_text()))
    return found


def load_program(program, path: Path, images_by_id: dict) -> None:
    """Load a state of ``save_program`` into a fresh ``Program()``."""
    import dspy

    program.load(str(path))
    for _, pred in program.named_predictors():
        demos = []
        for demo in pred.demos:
            d = dict(demo.items()) if hasattr(demo, "items") else dict(demo)
            for k, v in list(d.items()):
                if isinstance(v, str) and v.startswith(POOL_REF):
                    gid = v[len(POOL_REF):]
                    if gid not in images_by_id:
                        raise ValueError(f"the saved program names galaxy {gid}, which is not in the program pool")
                    d[k] = images_by_id[gid]
            demos.append(dspy.Example(**d) if isinstance(demo, dspy.Example) else d)
        pred.demos = demos


def values_of(out) -> np.ndarray:
    """The output of ``Program.forward`` as 30 numbers, NaN for no value."""
    vals = out["fractions"] if hasattr(out, "keys") and "fractions" in out.keys() else out
    if not isinstance(vals, (list, tuple)):
        raise TypeError(f"Program.forward returned {type(out).__name__}; it returns api.result(values)")
    if len(vals) != 30:
        raise ValueError(f"Program.forward returned {len(vals)} values instead of 30")
    row = np.full(30, np.nan)
    for i, v in enumerate(vals):
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)):
            raise TypeError(f"value {i} is a {type(v).__name__}, not a number or None")
        row[i] = float(v) if np.isfinite(v) else np.nan
    return row


# the child processes
def _import_candidate(path: Path):
    spec = importlib.util.spec_from_file_location("candidate_program", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["candidate_program"] = module
    spec.loader.exec_module(module)
    return module


def _write(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def child(a) -> int:
    sys.dont_write_bytecode = True
    import dspy

    from vlm import data as vdata

    from . import program_api
    from .proposer_gate import GateEngine

    out, phase = Path(a.out), a.phase
    folder = out / phase
    folder.mkdir(parents=True, exist_ok=True)
    vdata.start_read_log(out / "ids_read")
    calls = out / "calls.jsonl"
    data = Data(json.loads(a.synthetic) if a.synthetic else None)
    try:
        dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=True)
        engine = EndpointEngine(a.api_base, a.served_name, calls, phase)
        lm = dspy.BaseLM(model=f"local/{a.served_name}", engine=engine, cache=True, num_retries=2, temperature=0.0,
                         max_tokens=256)
        dspy.configure(lm=lm)
        examples, pool_ids = pool_examples(data, a.trial_n if phase == "trial" else None)
        images_by_id = {ex.galaxy_id: ex.image for ex in examples}
        if a.state:   # a saved program may use examples beyond a short pool
            need = pool_refs(Path(a.state)) - set(images_by_id)
            if need:
                more, more_ids = pool_examples(data, None)
                images_by_id.update({ex.galaxy_id: ex.image for ex in more if ex.galaxy_id in need})
                pool_ids.update(more_ids)
        prompt = Path(a.prompt_file).read_text() if a.prompt_file else None
        start = {"t": None}
        handovers = {"n": 0}
        lock = threading.Lock()

        def handover(program):
            with lock:
                save_program(program, folder / "handover.json", pool_ids)
                handovers["n"] += 1
                with open(folder / "handovers.jsonl", "a") as fh:
                    fh.write(json.dumps({"n": handovers["n"], "seconds": round(time.time() - (start["t"] or time.time()), 2)}) + "\n")

        proposer = None
        gate, token = os.environ.get("PROPOSER_GATE"), os.environ.get("PROPOSER_GATE_TOKEN")
        if phase in ("trial", "optimise") and gate and token:
            def proposer():
                return dspy.BaseLM(model="gate/proposer", engine=CountedEngine(GateEngine(gate, token), calls, phase),
                                   cache=False, num_retries=1)
        limit = {"trial": a.trial_seconds, "optimise": a.optimise_seconds}.get(phase)
        program_api._install(program_api._Context(lm, examples, prompt, handover if phase != "score" else None,
                                                  None, proposer))
        module = _import_candidate(Path(a.candidate))
        optimise = harness_gepa(a) if a.gepa else None if a.no_optimise else getattr(module, "optimise", None)

        if phase == "record":   # variant B: requests and target replies of training galaxies
            target_fn = getattr(module, "target_reply", None)
            if target_fn is None:
                raise RuntimeError("the file has no target_reply(request_text, fractions)")
            record_engine = RecordingEngine(a.served_name, target_fn, pool_ids, calls, folder / "pairs.jsonl")
            rec_lm = dspy.BaseLM(model=f"record/{a.served_name}", engine=record_engine, cache=False, num_retries=0,
                                 temperature=0.0, max_tokens=256)
            dspy.configure(lm=rec_lm)
            program_api._install(program_api._Context(rec_lm, examples, prompt, None, None, None))
            program = module.Program()
            if a.state:
                load_program(program, Path(a.state), images_by_id)
            split = data.split("train", a.record_n or None, seed=0)   # 0: the whole training split
            t0 = time.time()
            n, stopped = 0, False
            for i in range(len(split)):
                if time.time() - t0 > a.record_seconds:
                    stopped = True
                    break
                image = dspy.Image(split.image_bytes(i))
                fr = target_fractions(split.targets[i], split.votes[i])
                record_engine.galaxy = (split.ids[i], image.url, fr)
                with dspy.context(lm=rec_lm):
                    values_of(program(image=image))
                n += 1
            record_engine.close()
            if not record_engine.n_pairs:
                raise RuntimeError("the program made no request while its training galaxies were recorded")
            _write(folder / "result.json", {"ok": True, "galaxies": n, "pairs": record_engine.n_pairs,
                                            "seconds": round(time.time() - t0, 1), "stopped_at_time": stopped})
            sys.stdout.flush()
            os._exit(0)

        if phase == "trial":
            start["t"] = time.time()
            program_api._ctx.deadline = start["t"] + limit
            failure = {}

            def run():
                try:
                    res = optimise(module.Program())
                    if res is not None:
                        handover(res)
                except BaseException:
                    failure["error"] = traceback.format_exc()

            stopped = False
            if optimise is not None:
                t = threading.Thread(target=run, daemon=True)
                t.start()
                t.join(timeout=limit)
                stopped = t.is_alive()
            if failure:
                raise RuntimeError("the optimisation step failed in the trial:\n" + failure["error"])
            program = module.Program()
            if (folder / "handover.json").exists():
                load_program(program, folder / "handover.json", images_by_id)
            elif a.state:   # variant B's given program, saved by variant A
                load_program(program, Path(a.state), images_by_id)
            save_program(program, folder / "program.json", pool_ids)   # tests saving and loading
            fresh = module.Program()
            load_program(fresh, folder / "program.json", images_by_id)
            program_api._ctx.deadline = None
            rows = _forward_all(fresh, [ex.image for ex in examples], lm)
            _write(folder / "result.json", {"ok": True, "n": len(rows), "seconds": round(time.time() - start["t"], 1),
                                            "optimise_stopped_at_limit": stopped, "handovers": handovers["n"],
                                            "unparsed": int(np.isnan(np.stack(rows)).sum())})
            sys.stdout.flush()
            os._exit(0)   # also ends an optimisation thread that is still running

        if phase == "optimise":
            program = module.Program()
            if a.gepa and a.state:   # variant B starts from the program as it was scored
                load_program(program, Path(a.state), images_by_id)
            start["t"] = time.time()
            program_api._ctx.deadline = start["t"] + limit
            _write(folder / "started.json", {"limit_seconds": limit})
            res = optimise(program)
            if res is not None:
                handover(res)
            _write(folder / "result.json", {"ok": True, "seconds": round(time.time() - start["t"], 1),
                                            "handovers": handovers["n"]})
            sys.stdout.flush()
            os._exit(0)   # also ends threads the step left behind

        # score
        program = module.Program()
        if a.state:
            load_program(program, Path(a.state), images_by_id)
        save_program(program, folder / "program.json", pool_ids)
        split = data.split(a.split, a.n)
        if a.ids:   # one part of a pass split over several VMs
            start, stop = (int(x) for x in a.ids.split(":"))
            split = Subset(data.split(a.split, stop), start, stop)
        images = [dspy.Image(split.image_bytes(i)) for i in range(len(split))]
        _write(folder / "started.json", {"limit_seconds": a.score_seconds, "n": len(images)})
        t0 = time.time()
        rows = _forward_all(program, images, lm)
        with open(folder / "predictions.jsonl", "w") as fh:
            for gid, row in zip(split.ids, rows):
                fh.write(json.dumps({"id": gid, "pred": [None if not np.isfinite(v) else round(float(v), 4) for v in row]}) + "\n")
        _write(folder / "result.json", {"ok": True, "n": len(rows), "seconds": round(time.time() - t0, 1)})
        sys.stdout.flush()
        os._exit(0)
    except BaseException:
        _write(folder / "error.json", {"error": traceback.format_exc()[-6000:]})
        sys.stdout.flush()
        os._exit(1)


def harness_gepa(a):
    """Variant B's prompt optimisation on the kept adapter: GEPA on the program's instructions with the settings of
    stage b and the proposer as reflection model."""
    import dspy
    from dspy.teleprompt.gepa.instruction_proposal import MultiModalInstructionProposer

    from . import program_api

    def optimise(program):
        pool = program_api.pool()
        train, val = pool[:a.gepa_train], pool[a.gepa_train:a.gepa_train + a.gepa_val]
        gepa = dspy.GEPA(metric=program_api.metric, max_metric_calls=a.gepa_calls,
                         reflection_lm=program_api.proposer_lm(), instruction_proposer=MultiModalInstructionProposer(),
                         reflection_minibatch_size=4, candidate_selection_strategy="pareto", use_merge=False,
                         num_threads=THREADS, track_stats=True, log_dir=str(Path(a.out) / "optimise" / "gepa"), seed=0)
        return gepa.compile(program, trainset=train, valset=val)

    return optimise


def _forward_all(program, images: list, lm) -> list[np.ndarray]:
    import dspy

    rows: list = [None] * len(images)

    def one(i):
        with dspy.context(lm=lm):
            rows[i] = values_of(program(image=images[i]))

    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(one, range(len(images))))
    return rows


# the parent
class Stopped(Exception):
    """A phase was stopped at its limit."""


def run_phase(a, phase: str, limit: float | None, extra: list[str], env: dict, wait_start: bool) -> dict:
    """Run one phase in a child process. With ``wait_start`` the limit counts from the child's ``started.json``."""
    folder = Path(a.out) / phase
    if folder.exists():
        shutil.rmtree(folder)
    cmd = [sys.executable, "-m", "search.program_run", "--child", phase, "--out", a.out, "--candidate",
           str(Path(a.out) / "candidate.py"), "--api-base", a.api_base, "--served-name", a.served_name,
           "--trial-n", str(a.trial_n), "--trial-seconds", str(a.trial_seconds),
           "--optimise-seconds", str(a.optimise_seconds), "--score-seconds", str(a.score_seconds)] + extra
    if a.synthetic:
        cmd += ["--synthetic", a.synthetic]
    if a.no_optimise:
        cmd += ["--no-optimise"]
    if a.gepa:
        cmd += ["--gepa", "--gepa-calls", str(a.gepa_calls), "--gepa-train", str(a.gepa_train), "--gepa-val", str(a.gepa_val)]
    if a.prompt_file:
        cmd += ["--prompt-file", a.prompt_file]
    log = open(Path(a.out) / f"log_{phase}.txt", "w")
    started = time.time()
    proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    clock_start, stopped = None, False
    setup_limit = 3600 if limit is not None else None   # for loading the pool and the candidate
    while proc.poll() is None:
        time.sleep(0.2)
        now = time.time()
        if wait_start and clock_start is None and (folder / "started.json").exists():
            clock_start = now
        if limit is not None:
            if wait_start:
                over = (clock_start is not None and now - clock_start > limit) or \
                       (clock_start is None and now - started > setup_limit)
            else:
                over = now - started > limit
            if over:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                stopped = True
                break
    log.close()
    res = {"seconds": round(time.time() - (clock_start or started), 1), "process_seconds": round(time.time() - started, 1),
           "stopped_at_limit": stopped, "exit": proc.returncode}
    if (folder / "result.json").exists():
        res.update(json.loads((folder / "result.json").read_text()))
    if (folder / "error.json").exists():
        res["error"] = json.loads((folder / "error.json").read_text())["error"]
    elif not stopped and not res.get("ok"):
        res["error"] = "the phase ended without a result:\n" + (Path(a.out) / f"log_{phase}.txt").read_text()[-3000:]
    return res


def count_calls(out: Path) -> dict:
    """Calls per phase and the seeds of sampled calls, from the call log."""
    counts = {p: {"model_calls": 0, "proposer_calls": 0, "sampled_calls": 0, "seeds": [], "refused": 0} for p in PHASES}
    path = out / "calls.jsonl"
    if not path.exists():
        return counts
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        c = counts.setdefault(row.get("phase", "?"), {"model_calls": 0, "proposer_calls": 0, "sampled_calls": 0,
                                                      "seeds": [], "refused": 0})
        if row.get("kind") == "proposer":
            c["proposer_calls"] += 1
            continue
        c["model_calls"] += 1
        if row.get("status") != 200:
            c["refused"] += 1
        if row.get("seed") is not None:
            c["sampled_calls"] += 1
            if row["seed"] not in c["seeds"]:
                c["seeds"].append(row["seed"])
    for c in counts.values():
        c["seeds"].sort()
    return counts


def child_env(a, with_proposer: bool) -> dict:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep))
    # candidates get the gate, never the command
    for k in ("PROPOSER_CMD", "PROPOSER_CMD_IMAGES", "PROPOSER_LOG", "PROPOSER_SCRATCH"):
        env.pop(k, None)
    if not with_proposer:   # scoring has only the model under test
        for k in ("PROPOSER_GATE", "PROPOSER_GATE_TOKEN"):
            env.pop(k, None)
    return env


def score_saved_check(a) -> None:
    """A test split needs a winner whose file passed its reading (``winner_check.json``)."""
    if a.split not in TEST_SPLITS:
        return
    if not a.winner_check or not Path(a.winner_check).is_file():
        raise SystemExit(f"refused: {SPLITS[a.split]} is scored only for a winner that passed its reading; "
                         "give --winner-check <path of winner_check.json>")
    check = json.loads(Path(a.winner_check).read_text())
    text = (Path(a.score_saved) / "candidate.py").read_text()
    if check.get("passed") is not True:
        raise SystemExit(f"refused: {a.winner_check} does not say the winner passed")
    if check.get("candidate") not in (None, candidate_hash(text)):
        raise SystemExit(f"refused: {a.winner_check} is the reading of candidate {check.get('candidate')}, "
                         f"not of {candidate_hash(text)}")


def record_base(a, text: str) -> dict:
    from .program_check import declared

    from vlm.score import scorer_fingerprint

    versions = {}
    for name in ("dspy", "gepa"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    prompt = Path(a.prompt_file).read_text() if a.prompt_file else None
    return {"job": a.job, "served_name": a.served_name, "candidate": candidate_hash(text), **declared(text),
            "stored_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16] if prompt is not None else None,
            "limits": {"trial_n": a.trial_n, "trial_seconds": a.trial_seconds, "optimise_seconds": a.optimise_seconds,
                       "score_seconds": a.score_seconds, "val_n": a.val_n},
            "versions": versions, "scorer": scorer_fingerprint(), "synthetic": bool(a.synthetic)}


def scored(a, data: Data, out: Path, split_name: str, n: int | None, ids: str | None = None) -> dict:
    from vlm.checks import constant_checks, read_predictions
    from vlm.score import score

    if ids:
        start, stop = (int(x) for x in ids.split(":"))
        whole = data.split(split_name, stop) if data.synthetic is not None else _labels_only(split_name, stop)
        split = Subset(whole, start, stop)
    else:
        split = data.split(split_name, n) if data.synthetic is not None or split_name == "val_second" else \
            _labels_only(split_name, n)
    pred = read_predictions(str(out / "score" / "predictions.jsonl"), split.ids)
    result = score(pred, split.targets, split.votes)
    checks = constant_checks(pred, split.targets, split.votes)
    return {"split": split_name, "n": len(split.ids), "result": result, "checks": checks,
            "unparsed": result["n_missing"], "constant_rmse": checks["rmse_constant"],
            "collapsed": abs(result["rmse"] - checks["rmse_constant"]) <= 0.002}


def scored_predictions(split_name: str, n: int, path: Path, synthetic: dict | None = None) -> dict:
    """Score a predictions file against the first ``n`` galaxies of a split. Returns the ids too, to check a file
    joined from parts."""
    from vlm.checks import constant_checks, read_predictions
    from vlm.score import score

    data = Data(synthetic)
    split = data.split(split_name, n) if synthetic is not None else _labels_only(split_name, n)
    pred = read_predictions(str(path), split.ids)
    result = score(pred, split.targets, split.votes)
    checks = constant_checks(pred, split.targets, split.votes)
    return {"ids": list(split.ids), "result": result, "checks": checks, "unparsed": result["n_missing"],
            "constant_rmse": checks["rmse_constant"],
            "collapsed": abs(result["rmse"] - checks["rmse_constant"]) <= 0.002}


def _labels_only(name: str, n: int | None):
    from vlm.data import GalaxySplit

    return GalaxySplit(name, n=n)


def run(a) -> dict:
    """Steps 1 to 4 for one candidate."""
    from .program_check import check_source

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    text = Path(a.candidate).read_text()
    if Path(a.candidate).resolve() != (out / "candidate.py").resolve():
        (out / "candidate.py").write_text(text)
    if a.prompt_file and Path(a.prompt_file).resolve() != (out / "stored_prompt.txt").resolve():
        shutil.copyfile(a.prompt_file, out / "stored_prompt.txt")
        a.prompt_file = str(out / "stored_prompt.txt")
    (out / "record.json").unlink(missing_ok=True)
    if not a.score_only:
        for old in ("calls.jsonl", "partial.json"):
            (out / old).unlink(missing_ok=True)
    rec = record_base(a, text)
    data = Data(json.loads(a.synthetic) if a.synthetic else None)
    rec.update(data.fingerprints())
    seconds = {}
    state = None
    if a.score_only:   # steps 1 to 3 ran before
        partial = json.loads((out / "partial.json").read_text())
        if partial["candidate"] != rec["candidate"]:
            raise SystemExit("refused: the folder holds the optimisation step of another file")
        rec.update(partial["rec"])
        seconds, state = partial["seconds"], partial["state"]

    phases = PHASES if a.record_only else tuple(ph for ph in PHASES if ph != "record")

    def finish(state: str, failure: str | None = None, error: str | None = None) -> dict:
        calls = count_calls(out)
        rec.update(state=state, failure=failure, error=(error or None) and error[-4000:], seconds=seconds,
                   model_calls={p: calls[p]["model_calls"] for p in phases},
                   proposer_calls={p: calls[p]["proposer_calls"] for p in phases},
                   sampled_calls={p: calls[p]["sampled_calls"] for p in phases},
                   sample_seeds={p: calls[p]["seeds"] for p in phases},
                   refused_calls={p: calls[p]["refused"] for p in phases},
                   ids_read=data.reads_summary(out / "ids_read"))
        _write(out / "record.json", rec)
        return rec

    if a.no_optimise:   # variant B's check has all rules of variant A in it
        from .text_check import check_text_source

        problems = check_text_source(text, proposal=False)
    else:
        problems = check_source(text)
    if problems:
        return finish("failed", "source check", "refused by the source check: " + "; ".join(problems))
    if a.record_only:   # variant B, needs no model
        extra = ["--record-n", str(a.record_n), "--record-seconds", str(a.record_seconds)] + \
                (["--state", a.state] if a.state else [])
        res = run_phase(a, "record", a.record_seconds + 1800, extra, child_env(a, False), wait_start=False)
        seconds["record"] = res["process_seconds"]
        rec["record"] = {k: res.get(k) for k in ("galaxies", "pairs", "seconds", "stopped_at_time")}
        rec["record"].update(limit_galaxies=a.record_n or "the whole training split", limit_seconds=a.record_seconds)
        if res.get("stopped_at_limit") or res.get("error"):
            return finish("failed", "trial", "recording the training requests failed: "
                          + (res.get("error") or "it did not end within its limit"))
        return finish("recorded")

    try:
        wait_for_endpoint(a.api_base, 60)
    except RuntimeError as exc:
        return finish("failed", "endpoint", str(exc))

    trial_extra = ["--state", a.state] if a.state else []
    if not a.no_trial and not a.score_only:
        res = run_phase(a, "trial", a.trial_seconds * 2 + 600, trial_extra, child_env(a, True), wait_start=False)
        seconds["trial"] = res["process_seconds"]
        rec["trial"] = {k: res.get(k) for k in ("n", "unparsed", "optimise_stopped_at_limit", "handovers", "seconds")}
        if res.get("stopped_at_limit"):
            return finish("failed", "trial", "the short trial did not end within its limit")
        if res.get("error"):
            return finish("failed", "trial", res["error"])
    if a.trial_only:
        return finish("trial passed")

    has_optimise = a.gepa or (rec.get("has_optimise") and not a.no_optimise)
    if not a.score_only:
        rec["optimise"] = {"ran": bool(has_optimise), "limit_seconds": a.optimise_seconds}
    if a.no_optimise and a.state and not a.gepa:
        state = a.state   # variant B's given program
    if a.score_only:
        pass
    elif has_optimise:
        res = run_phase(a, "optimise", a.optimise_seconds, ["--state", a.state] if a.gepa and a.state else [],
                        child_env(a, True), wait_start=True)
        seconds["optimise"] = res["seconds"]
        handed = out / "optimise" / "handover.json"
        log = out / "optimise" / "handovers.jsonl"
        rec["optimise"].update(seconds=res["seconds"], stopped_at_limit=res["stopped_at_limit"],
                               handovers=len(log.read_text().splitlines()) if log.exists() else 0)
        if res.get("error"):
            return finish("failed", "crashed in the optimisation step", res["error"])
        if handed.exists():
            state = str(handed)
            last = json.loads(log.read_text().splitlines()[-1]) if log.exists() else {}
            rec["optimise"]["program_scored"] = f"the last program handed over (after {last.get('seconds')} s)"
        else:
            rec["optimise"]["program_scored"] = "the program as written (nothing was handed over)"
    else:
        seconds["optimise"] = 0.0
        rec["optimise"]["program_scored"] = (
            "variant B: no optimisation step during the search; the program " + ("as saved" if state else "as written")
            if a.no_optimise else "the program as written (no optimisation step)")
    if a.optimise_only:
        _write(out / "partial.json", {"candidate": rec["candidate"], "seconds": seconds, "state": state,
                                      "rec": {k: rec[k] for k in ("trial", "optimise") if k in rec}})
        return finish("optimised")

    extra = ["--split", a.split or "val", "--n", str(a.val_n)] + (["--state", str(state)] if state else [])
    res = run_phase(a, "score", a.score_seconds, extra, child_env(a, False), wait_start=True)
    seconds["score"] = res["seconds"]
    if res["stopped_at_limit"]:
        return finish("failed", "too slow to score", f"scoring the {a.val_n} took longer than {a.score_seconds} s")
    if res.get("error"):
        return finish("failed", "crashed while scoring", res["error"])
    shutil.copyfile(out / "score" / "program.json", out / "program.json")
    val = scored(a, data, out, a.split or "val", a.val_n)
    shutil.copyfile(out / "score" / "predictions.jsonl", out / "val_predictions.jsonl")
    rec.update(val=val["result"], val_checks=val["checks"], val_unparsed=val["unparsed"],
               val_constant_rmse=val["constant_rmse"], val_collapsed=val["collapsed"])
    return finish("done")


def score_saved(a) -> dict:
    score_saved_check(a)
    saved = Path(a.score_saved)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    text = (saved / "candidate.py").read_text()
    shutil.copyfile(saved / "candidate.py", out / "candidate.py")
    if (saved / "stored_prompt.txt").exists():
        shutil.copyfile(saved / "stored_prompt.txt", out / "stored_prompt.txt")
        a.prompt_file = str(out / "stored_prompt.txt")
    shutil.copyfile(saved / "program.json", out / "saved_program.json")
    (out / "calls.jsonl").unlink(missing_ok=True)
    rec = record_base(a, text)
    data = Data(json.loads(a.synthetic) if a.synthetic else None)
    rec.update(data.fingerprints(), mode="score a saved program", split=a.split, saved_from=str(saved))
    wait_for_endpoint(a.api_base, 60)
    n = a.n   # None: the whole split
    extra = ["--split", a.split, "--state", str(out / "saved_program.json")] + (["--n", str(n)] if n else []) \
        + (["--ids", a.ids] if a.ids else [])
    limit = a.score_seconds if a.split_limit else None
    res = run_phase(a, "score", limit, extra, child_env(a, False), wait_start=True)
    counts = count_calls(out)
    rec.update(seconds={"score": res["seconds"]}, model_calls={"score": counts["score"]["model_calls"]},
               sample_seeds={"score": counts["score"]["seeds"]})
    if res["stopped_at_limit"] or res.get("error"):
        rec.update(state="failed", error=res.get("error") or "stopped at the limit")
    else:
        result = scored(a, data, out, a.split, n, a.ids)
        shutil.copyfile(out / "score" / "predictions.jsonl", out / "predictions.jsonl")
        rec.update(state="done", result=result["result"], checks=result["checks"], unparsed=result["unparsed"],
                   constant_rmse=result["constant_rmse"], collapsed=result["collapsed"])
    if a.ids:
        rec["ids_range"] = [int(x) for x in a.ids.split(":")]
    rec["ids_read"] = data.reads_summary(out / "ids_read")
    _write(out / "record.json", rec)
    return rec


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--job", help="model job of results/jobs/ (its model, its stored prompt prompts/d.txt)")
    ap.add_argument("--candidate", help="the candidate file")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--api-base", help="an endpoint that is up already, e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("--served-name", help="the endpoint's model name (default <model>@base)")
    ap.add_argument("--serve", action="store_true", help="start the endpoint for the job's model on this machine")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-batch", type=int, default=None)
    ap.add_argument("--prompt-file", help="the stored prompt handed to candidates (default results/jobs/<job>/prompts/d.txt)")
    ap.add_argument("--trial-n", type=int, default=LIMITS["trial_n"])
    ap.add_argument("--trial-seconds", type=float, default=LIMITS["trial_seconds"])
    ap.add_argument("--optimise-seconds", type=float, default=LIMITS["optimise_seconds"])
    ap.add_argument("--score-seconds", type=float, default=LIMITS["score_seconds"])
    ap.add_argument("--val-n", type=int, default=LIMITS["val_n"])
    ap.add_argument("--no-trial", action="store_true", help="skip the trial (it was run just before, e.g. by the search)")
    ap.add_argument("--trial-only", action="store_true", help="steps 1-2 only")
    ap.add_argument("--optimise-only", action="store_true", help="steps 1 and 3 only (with --no-trial): the search's run")
    ap.add_argument("--score-only", action="store_true", help="step 4 only, after --optimise-only into the same --out")
    ap.add_argument("--score-saved", help="folder of a saved program (candidate.py, program.json, stored_prompt.txt)")
    ap.add_argument("--split", choices=sorted(SPLITS), help="with --score-saved: the split to score")
    ap.add_argument("--n", type=int, help="with --score-saved and --split val: the first n ids")
    ap.add_argument("--ids", help="with --score-saved: START:STOP, only positions START to STOP of the split (one part "
                                  "of a pass cut into id ranges, each scored on its own VM; joined afterwards)")
    ap.add_argument("--winner-check", help="with --score-saved on a test split: winner_check.json of the winner")
    ap.add_argument("--split-limit", action="store_true", help="with --score-saved: apply --score-seconds")
    ap.add_argument("--no-optimise", action="store_true",
                    help="variant B: the file's optimisation step is never run; with --state the program as saved")
    ap.add_argument("--gepa", action="store_true",
                    help="variant B: the optimisation step is the harness's GEPA (not the file's); with --optimise-only")
    ap.add_argument("--gepa-calls", type=int, default=600)
    ap.add_argument("--gepa-train", type=int, default=100)
    ap.add_argument("--gepa-val", type=int, default=100)
    ap.add_argument("--record-only", action="store_true",
                    help="variant B: record the program's requests for training galaxies with their target replies")
    ap.add_argument("--record-n", type=int, default=RECORD["n"])
    ap.add_argument("--record-seconds", type=float, default=RECORD["seconds"])
    ap.add_argument("--synthetic", help=argparse.SUPPRESS)   # sizes for SyntheticData as JSON
    ap.add_argument("--child", choices=PHASES, help=argparse.SUPPRESS)
    ap.add_argument("--state", help="a saved program (program.json) the candidate's Program is loaded from")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    # children start in the repository folder
    for name in ("out", "candidate", "prompt_file", "score_saved", "winner_check", "state"):
        if getattr(a, name, None):
            setattr(a, name, str(Path(getattr(a, name)).resolve()))
    if a.child:
        a.phase = a.child
        sys.exit(child(a))
    if a.score_saved and not a.split:
        raise SystemExit("--score-saved needs --split")
    if a.score_saved:
        score_saved_check(a)
    model = None
    if not a.synthetic:
        if not a.job:
            raise SystemExit("--job is needed")
        model = model_of(a.job)
        if a.prompt_file is None and not a.score_saved and stored_prompt_file(a.job).exists():
            a.prompt_file = str(stored_prompt_file(a.job))
    a.served_name = a.served_name or (f"{model}@base" if model else "synthetic@base")
    server = None
    if a.serve:
        from vlm.models import MODELS

        a.api_base = f"http://127.0.0.1:{a.port}/v1"
        Path(a.out).mkdir(parents=True, exist_ok=True)
        max_batch = a.max_batch or (8 if MODELS[model].params_b >= 3 else 16)
        t0 = time.time()
        server = start_endpoint(model, a.served_name, a.port, Path(a.out) / "log_serve.txt", max_batch)
        wait_for_endpoint(a.api_base, 1800)
        load_seconds = round(time.time() - t0, 1)
    elif not a.api_base:
        raise SystemExit("give --api-base or --serve")
    try:
        rec = score_saved(a) if a.score_saved else run(a)
        if server is not None:
            rec["endpoint_load_seconds"] = load_seconds
            _write(Path(a.out) / "record.json", rec)
    finally:
        if server is not None:
            os.killpg(server.pid, signal.SIGTERM)
    print(json.dumps({k: rec.get(k) for k in ("state", "failure", "candidate", "seconds")} |
                     {"val_rmse": (rec.get("val") or rec.get("result") or {}).get("rmse")}))


if __name__ == "__main__":
    main()
