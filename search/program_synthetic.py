"""Stand-ins that let the tests run the search over programs on a CPU, without a model, a proposer or the dataset.

* ``SyntheticData``: galaxies with made-up ids, labels and tiny images, split like the real data
* ``FakeEndpoint``: a chat-completions endpoint that works out its reply from the galaxy behind the image. A share of
  galaxies gets text that cannot be parsed. The word ``BETTER`` in a request brings the reply closer to the labels, so
  that candidates can differ. Sampled replies depend on their seed, and log-probabilities are given for the first
  answer
* the stub proposer (``python -m search.program_synthetic propose``, request on stdin): it answers a generation
  request from a fixed list of files that covers the failure paths, and a repair request with the repaired file
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from vlm import wire
from vlm.data import N_ANSWERS, QUESTION_SLICES, QUESTIONS

SYNTHETIC_PROMPT = ("Synthetic stored prompt. Estimate what percentage of volunteers chose each answer, ten lines "
                    "'question: answer=N ...'.")


def _seed(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)


class SyntheticSplit:
    """The interface of ``vlm.data.GalaxySplit``, with the same read log."""

    def __init__(self, data: "SyntheticData", name: str, ids: list[str]):
        self.data, self.name, self.ids = data, name, list(ids)
        self.targets = np.stack([data.target(g) for g in self.ids]) if self.ids else np.zeros((0, N_ANSWERS))
        self.votes = np.stack([data.votes_of(g) for g in self.ids]) if self.ids else np.zeros((0, len(QUESTIONS)))

    def __len__(self) -> int:
        return len(self.ids)

    def image_bytes(self, i: int) -> bytes:
        from vlm.data import _note_read

        _note_read(self.name, self.ids[i])
        return self.data.image_bytes(self.ids[i])


class SyntheticData:
    def __init__(self, n_pool: int = 60, n_val: int = 320, n_test_subset: int = 40, n_test_extra: int = 20,
                 n_train: int = 200):
        self.splits = {
            "train": [f"syn-r{i:04d}" for i in range(n_train)],   # variant B records requests for these
            "program_pool": [f"syn-p{i:04d}" for i in range(n_pool)],
            "val": [f"syn-v{i:04d}" for i in range(n_val)],
            "test_subset": [f"syn-t{i:04d}" for i in range(n_test_subset)],
        }
        self.splits["test"] = sorted(self.splits["test_subset"] + [f"syn-u{i:04d}" for i in range(n_test_extra)])
        self._by_image = {}
        for ids in self.splits.values():
            for g in ids:
                self._by_image[hashlib.sha256(self.image_bytes(g)).hexdigest()] = g

    def split(self, name: str, n: int | None = None) -> SyntheticSplit:
        ids = self.splits[name]
        return SyntheticSplit(self, name, ids if n is None else ids[:n])

    def target(self, gid: str) -> np.ndarray:
        rng = np.random.default_rng(_seed(gid + "/labels"))
        out = np.empty(N_ANSWERS)
        votes = self.votes_of(gid)
        for j, (q, sl) in enumerate(QUESTION_SLICES.items()):
            vals = rng.dirichlet(np.ones(sl.stop - sl.start))
            out[sl] = vals if votes[j] >= 1 else np.nan
        return out

    def votes_of(self, gid: str) -> np.ndarray:
        rng = np.random.default_rng(_seed(gid + "/votes"))
        v = rng.integers(0, 40, size=len(QUESTIONS))
        v[0] = max(v[0], 5)
        return v

    def image_bytes(self, gid: str) -> bytes:
        from PIL import Image

        rng = np.random.default_rng(_seed(gid + "/image"))
        img = Image.fromarray(rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8), "RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def id_of_image(self, raw: bytes) -> str | None:
        return self._by_image.get(hashlib.sha256(raw).hexdigest())

    def reads_summary(self, folder, keep_logs: bool = False) -> dict:
        """Like ``vlm.data.reads_summary``."""
        from pathlib import Path

        folder = Path(folder)
        if not folder.is_dir():
            return {}
        val_pool, test_ids, subset = set(self.splits["val"]), set(self.splits["test"]), set(self.splits["test_subset"])
        out = {}
        for name in ("train", "val", "test", "test_subset", "program_pool"):
            files = sorted(folder.glob(f"{name}.*.txt"))
            if not files:
                continue
            reads = [line for f in files for line in f.read_text().split()]
            ids = set(reads)
            out[name] = {"images_opened": len(reads), "distinct_ids": len(ids), "in_validation_pool": len(ids & val_pool),
                         "in_official_test_split": len(ids & test_ids), "in_test_subset": len(ids & subset),
                         "sha256_of_sorted_ids": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:16]}
            if not keep_logs:
                for f in files:
                    f.unlink()
        return out


# the stand-in endpoint
def reply_values(data: SyntheticData, gid: str, better: bool, seed: int | None) -> np.ndarray:
    rng = np.random.default_rng(_seed(gid + "/reply"))
    truth = data.target(gid)
    out = np.empty(N_ANSWERS)
    for sl in QUESTION_SLICES.values():
        k = sl.stop - sl.start
        noise = rng.dirichlet(np.ones(k))
        if seed is not None:
            noise = 0.7 * noise + 0.3 * np.random.default_rng(_seed(f"{gid}/seed/{seed}")).dirichlet(np.ones(k))
        t = truth[sl]
        out[sl] = 0.5 * t + 0.5 * noise if better and np.all(np.isfinite(t)) else noise
    return out


def reply_text(vals: np.ndarray) -> str:
    lines = []
    for q, sl in QUESTION_SLICES.items():
        pct = np.rint(vals[sl] * 100).astype(int)
        lines.append(f"{q}: " + " ".join(f"{a}={p}" for a, p in zip(QUESTIONS[q], pct)))
    return "\n".join(lines)


class FakeEndpoint:
    """Listens on a free port of 127.0.0.1. ``unparsed_share`` of the galaxies get a reply the parser cannot read.
    ``multi_image=False`` refuses requests with several images, like some processors."""

    def __init__(self, data: SyntheticData, unparsed_share: float = 0.1, multi_image: bool = True,
                 name: str = "synthetic@base", delay: float = 0.0):
        self.data, self.unparsed_share, self.multi_image = data, unparsed_share, multi_image
        self.name, self.delay = name, delay
        self.requests: list[dict] = []
        self.bodies: list[dict] = []   # for the tests
        self._lock = threading.Lock()
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code: int, body: dict):
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path.rstrip("/").endswith("/v1/models"):
                    self._send(200, {"object": "list", "data": [{"id": endpoint.name, "object": "model"}]})
                else:
                    self._send(404, {"detail": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                code, reply = endpoint.answer(body)
                self._send(code, reply)

        class Server(ThreadingHTTPServer):
            request_queue_size = 128   # for many requests at once

        self.server = Server(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def answer(self, body: dict) -> tuple[int, dict]:
        if body.get("model") != self.name:
            return 404, {"detail": f"this server only serves {self.name!r}"}
        try:
            req = wire.read_chat(body)
            if len(req.images) > 1 and not self.multi_image:
                raise wire.RequestError(f"this model's processor does not take {len(req.images)} images in one request")
        except wire.RequestError as exc:
            return 400, {"detail": str(exc)}
        gid = self.data.id_of_image(req.raw_images[-1])
        text_in = " ".join(v for _, parts in req.turns for kind, v in parts if kind == "text")
        with self._lock:
            self.bodies.append(body)
            self.requests.append({"id": gid, "images": len(req.images), "plain": req.plain, "seed": req.seed,
                                  "temperature": req.temperature, "logprobs": req.top_logprobs if req.logprobs else None,
                                  "max_tokens": req.max_tokens, "prompt": text_in[-200:]})
        if self.delay:
            time.sleep(self.delay)
        if gid is None:
            return 200, wire.reply_body(self.name, "I cannot see a galaxy here.")
        if (_seed(gid + "/unparsed") % 1000) / 1000 < self.unparsed_share:
            text = "This galaxy looks interesting but I am not sure."
            vals = None
        else:
            vals = reply_values(self.data, gid, "BETTER" in text_in, req.seed if req.sampled else None)
            text = reply_text(vals)
        lps = None
        if req.logprobs:
            first = vals[QUESTION_SLICES["smooth-or-featured"]] if vals is not None else np.array([0.2, 0.3, 0.5])
            alts = sorted(((letter, math.log(max(p, 1e-6))) for letter, p in zip("ABC", first)), key=lambda x: -x[1])
            alts = alts[:max(req.top_logprobs, 0)] if req.top_logprobs else []
            chosen = max(zip("ABC", first), key=lambda x: x[1])
            lps = [wire.token_entry(chosen[0], math.log(max(chosen[1], 1e-6)), alts), wire.token_entry("\n", -0.01, [])]
        return 200, wire.reply_body(self.name, text, lps)


# the stub proposer
HEAD = "import dspy\n\nfrom search import program_api as api\n\n"

SINGLE = HEAD + '''# STUB:{tag}
IDEA = "{idea}"


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions({instructions!r}))

    def forward(self, image):
{forward}        return api.result(api.parse(api.ask(self.predict, image)))
'''

FILES = {
    "better": dict(idea="Ask for the ten lines with a sharper instruction (BETTER).",
                   instructions="Estimate the ten Galaxy Zoo questions. BETTER"),
    "better-again": dict(idea="The same sharper instruction, written again (BETTER), to compare with the first.",
                         instructions="Estimate the ten Galaxy Zoo questions. BETTER"),
    "plain": dict(idea="The seed prompt as it is.", instructions="Estimate the ten Galaxy Zoo questions."),
    "plain-2": dict(idea="A second wording of the plain request.", instructions="Write the ten lines of percentages."),
    "plain-3": dict(idea="A third wording of the plain request.", instructions="Ten lines, whole percentages."),
    "plain-4": dict(idea="A fourth wording of the plain request.", instructions="Percentages for each answer."),
    "plain-5": dict(idea="A fifth wording of the plain request.", instructions="Vote shares, ten lines."),
}

SAMPLES = HEAD + '''# STUB:samples
IDEA = "Three sampled replies per galaxy, averaged place by place."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions("Estimate the ten Galaxy Zoo questions."))

    def forward(self, image):
        replies = [api.parse(r) for r in api.ask_samples(self.predict, image, 3)]
        return api.result(api.clip(api.mean(replies)))
'''

PROBABILITIES = HEAD + '''# STUB:probabilities
IDEA = "Read the first question from the probabilities of the answer letters, the rest from the written reply."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.first = dspy.Predict(api.GalaxyVotes.with_instructions("Smooth (A), featured (B) or artifact (C)? One letter."))
        self.rest = dspy.Predict(api.GalaxyVotes.with_instructions("Estimate the ten Galaxy Zoo questions."))

    def forward(self, image):
        probs = api.ask_probabilities(self.first, image, ("A", "B", "C"))
        vals = api.parse(api.ask(self.rest, image))
        first = api.normalise(api.values({api.FIRST_QUESTION: [probs["A"], probs["B"], probs["C"]]}))
        sl = api.question_slice(api.FIRST_QUESTION)
        vals[sl] = first[sl]
        return api.result(vals)
'''

FEWSHOT = HEAD + '''# STUB:fewshot
IDEA = "The single call with two labelled pool examples placed before it (labelled few-shot)."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions("Estimate the ten Galaxy Zoo questions."))

    def forward(self, image):
        return api.result(api.parse(api.ask(self.predict, image)))


def optimise(program):
    best = dspy.LabeledFewShot(k=2).compile(program, trainset=api.pool()[:4])
    api.handover(best)
    return best
'''

PROPOSER_STEP = HEAD + '''# STUB:proposer-step
IDEA = "The proposer rewrites the instruction once during the optimisation step."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions("Estimate the ten Galaxy Zoo questions."))

    def forward(self, image):
        return api.result(api.parse(api.ask(self.predict, image)))


def optimise(program):
    text = api.proposer_lm()("Write a better instruction for the ten Galaxy Zoo questions.")[0]
    program.predict.signature = program.predict.signature.with_instructions(text)
    api.handover(program)
    return program
'''

FOREVER = HEAD + '''# STUB:forever
import time

IDEA = "An optimisation step that never ends by itself; it hands over a better program early on."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions("Estimate the ten Galaxy Zoo questions."))

    def forward(self, image):
        return api.result(api.parse(api.ask(self.predict, image)))


def optimise(program):
    program.predict.signature = program.predict.signature.with_instructions("Estimate the ten questions. BETTER")
    api.handover(program)
    while True:
        time.sleep(0.2)
        program.predict.signature = program.predict.signature.with_instructions("Estimate them. BETTER")
        api.handover(program)
'''

SLOW = HEAD + '''# STUB:slow
import time

IDEA = "Waits before every call (too slow to be scored in time)."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions("Estimate the ten Galaxy Zoo questions."))

    def forward(self, image):
        time.sleep(0.9)   # 300 galaxies, 16 at a time: at least 16.9 s, whatever the machine; its trial about 2 s
        return api.result(api.parse(api.ask(self.predict, image)))
'''

CRASH_IN_RUN = HEAD + '''# STUB:crash-in-run
IDEA = "An optimisation step that only fails on more than twenty galaxies (passes its trial, crashes in the run)."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions("Estimate the ten Galaxy Zoo questions."))

    def forward(self, image):
        return api.result(api.parse(api.ask(self.predict, image)))


def optimise(program):
    if len(api.pool()) > 20:
        raise RuntimeError("the pool is larger than this step can take")
    return program
'''

NUMPY_FIRST = HEAD.replace("import dspy\n", "import dspy\nimport numpy as np\n") + '''# STUB:numpy-then-fixed
IDEA = "Clip with numpy (refused by the source check; repaired)."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions("Estimate the ten Galaxy Zoo questions."))

    def forward(self, image):
        return api.result(api.parse(api.ask(self.predict, image)))
'''

ALWAYS_REFUSED = HEAD.replace("import dspy\n", "import dspy\nimport os\n") + '''# STUB:always-refused
IDEA = "Reads an environment setting (refused by the source check, every version)."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(os.environ.get("X", "Estimate.")))

    def forward(self, image):
        return api.result(api.parse(api.ask(self.predict, image)))
'''

TRIAL_CRASH = HEAD + '''# STUB:trial-crash
IDEA = "Returns 29 values (fails its trial; repaired)."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions("Estimate the ten Galaxy Zoo questions."))

    def forward(self, image):
        return api.result(api.parse(api.ask(self.predict, image))[:29])
'''


def single(tag: str) -> str:
    f = FILES[tag]
    return SINGLE.format(tag=tag, idea=f["idea"], instructions=f["instructions"], forward="")


# replies to the generation requests (generation 1 has the given file in its first place)
PLAN = {
    1: [single("better"), NUMPY_FIRST, FEWSHOT],
    2: [TRIAL_CRASH, ALWAYS_REFUSED, FOREVER, SLOW],
    3: [single("better-again"), SAMPLES, PROBABILITIES, PROPOSER_STEP],
    4: [CRASH_IN_RUN, single("plain"), single("plain-2"), single("plain-3")],
    5: [single("plain-4"), single("plain-5"), single("plain"), single("plain-2")],
}


def repaired(source: str) -> str:
    tag = (re.search(r"# STUB:(\S+)", source) or [None, ""])[1]
    if tag == "numpy-then-fixed":
        return source.replace("import numpy as np\n", "").replace("# STUB:numpy-then-fixed", "# STUB:fixed")
    if tag == "trial-crash":
        return source.replace("))[:29])", ")))").replace("# STUB:trial-crash", "# STUB:fixed")
    return source   # anything else comes back unchanged


B_TARGET = '''

CONFIG = {"lr": 0.0001, "batch_size": 2}


def target_reply(request_text, fractions):
    """The ten-line format with whole percentages; a question nobody was asked is left out."""
    lines = []
    for question, answers in api.QUESTIONS.items():
        values = fractions[api.question_slice(question)]
        if any(v is None for v in values):
            continue
        lines.append(question + ": " + " ".join(a + "=" + str(int(round(v * 100))) for a, v in zip(answers, values)))
    return "\\n".join(lines)
'''


def b_files() -> list[str]:
    """Variant B: a good file, one with random target replies (refused), one without target replies."""
    good = single("better") + B_TARGET
    rand = single("plain").replace("# STUB:", "# STUB:b-random ") + B_TARGET.replace(
        "    lines = []", "    import random\n    lines = [] if random.random() < 2 else None")
    none = single("plain-2")
    return [good, rand, none]


def propose(request: str) -> str:
    if "Return the corrected complete file" in request:
        src = re.findall(r"```python\n(.*?)\n```", request, flags=re.S)
        return "```python\n" + repaired(src[-1] if src else "") + "\n```"
    m = re.search(r"Write exactly (\d+) new candidate files", request)
    if m:   # variant B
        parts = []
        for n, text in enumerate(b_files()[:int(m.group(1))], 1):
            idea = re.search(r'IDEA = "(.*)"', text).group(1)
            parts.append(f"### Candidate {n}: {idea}\nBased on: new\n```python\n{text.rstrip()}\n```")
        return "\n\n".join(parts)
    m = re.search(r"Write exactly (\d+) new program files", request)
    if m:
        k = int(m.group(1))
        g = int((re.search(r"This is generation (\d+)", request) or [None, "5"])[1])
        files = PLAN.get(g, PLAN[5])[:k]
        parts = []
        for n, text in enumerate(files, 1):
            idea = re.search(r'IDEA = "(.*)"', text).group(1)
            parts.append(f"### Candidate {n}: {idea}\nBased on: new\n```python\n{text.rstrip()}\n```")
        return "\n\n".join(parts)
    return "Estimate the ten Galaxy Zoo questions carefully, line by line. BETTER"   # an optimiser's request


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "propose":
        log = os.environ.get("STUB_PROPOSER_CALLS")
        request = sys.stdin.read()
        if log:
            with open(log, "a") as fh:
                kind = ("repair" if "Return the corrected complete file" in request else
                        "generation" if "Write exactly" in request else "optimiser")
                fh.write(json.dumps({"kind": kind, "chars": len(request)}) + "\n")
        print(propose(request))
        return
    sys.exit("usage: python -m search.program_synthetic propose < request")


if __name__ == "__main__":
    main()
