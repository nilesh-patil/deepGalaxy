"""The interface that a candidate of the program search gets (search/program_api.py), against the synthetic endpoint.

Needs DSPy, skipped without it.
"""

import io
import json
import math
from pathlib import Path

import numpy as np
import pytest

dspy = pytest.importorskip("dspy")

from search import program_api as api  # noqa: E402
from search import program_run  # noqa: E402
from search.program_check import check_source  # noqa: E402
from search.program_synthetic import FakeEndpoint, SyntheticData  # noqa: E402
from vlm import wire  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
PROMPT = "THE STORED PROMPT of this model."


@pytest.fixture(scope="module")
def data():
    return SyntheticData(n_pool=12, n_val=30, n_test_subset=8, n_test_extra=4)


@pytest.fixture
def harness(data, tmp_path):
    """The interface as program_run sets it up in its child processes."""
    ep = FakeEndpoint(data, unparsed_share=0.0)
    engine = program_run.EndpointEngine(ep.url, ep.name, tmp_path / "calls.jsonl", "trial")
    lm = dspy.BaseLM(model=f"local/{ep.name}", engine=engine, cache=False, num_retries=0, temperature=0.0, max_tokens=256)
    examples, pool_ids = program_run.pool_examples(program_run.Data(dict(n_pool=12, n_val=30, n_test_subset=8,
                                                                         n_test_extra=4)), None)
    handed = []
    api._install(api._Context(lm, examples, PROMPT, handover=lambda p: handed.append(p), deadline=None, proposer=None))
    with dspy.context(lm=lm):
        yield dict(ep=ep, lm=lm, examples=examples, pool_ids=pool_ids, handed=handed, calls=tmp_path / "calls.jsonl")
    api._install(None)
    ep.close()


def load(name: str):
    return program_run._import_candidate(REPO / "search" / "programs" / name)


def val_image(data, i=0):
    return dspy.Image(data.split("val").image_bytes(i))


def test_the_given_candidate_sends_the_single_request_of_the_earlier_stage(data, harness):
    from PIL import Image

    from search import prompt_gepa

    ep = harness["ep"]
    raw = data.split("val").image_bytes(3)
    given = load("given_stage_d.py").Program()
    ours = given(image=dspy.Image(raw))
    ours_body = ep.bodies[-1]
    # the DSPy prompt stage: its own program and client on the same endpoint
    earlier_lm = dspy.LM(f"openai/{ep.name}", model_type="chat", api_base=ep.url, api_key="local", temperature=0.0,
                         max_tokens=256, cache=False)
    with dspy.context(lm=earlier_lm):
        theirs = prompt_gepa.GalaxyProgram(PROMPT)(image=dspy.Image(Image.open(io.BytesIO(raw)).convert("RGB")))
    theirs_body = ep.bodies[-1]
    a, b = wire.read_chat(ours_body), wire.read_chat(theirs_body)
    assert a.plain and b.plain and a.prompt == b.prompt == PROMPT
    assert [(r, [k for k, _ in p]) for r, p in a.turns] == [(r, [k for k, _ in p]) for r, p in b.turns] == [("user", ["image", "text"])]
    assert np.array_equal(np.asarray(a.images[0]), np.asarray(b.images[0]))
    assert (a.max_tokens, a.temperature, a.seed, a.logprobs) == (b.max_tokens, b.temperature, b.seed, b.logprobs) == (256, 0.0, None, False)
    assert list(ours["fractions"]) == api.parse(theirs.answer)


def test_no_value_is_never_filled(data, tmp_path):
    ep = FakeEndpoint(data, unparsed_share=1.0)   # no reply can be read
    try:
        engine = program_run.EndpointEngine(ep.url, ep.name, tmp_path / "c.jsonl", "score")
        lm = dspy.BaseLM(model=f"local/{ep.name}", engine=engine, cache=False, num_retries=0, temperature=0.0, max_tokens=256)
        api._install(api._Context(lm, [], PROMPT))
        with dspy.context(lm=lm):
            for name in ("given_stage_d.py", "tree_fewshot.py"):
                out = load(name).Program()(image=val_image(data))
                assert list(out["fractions"]) == [None] * 30, name
                assert np.isnan(program_run.values_of(out)).all()
    finally:
        api._install(None)
        ep.close()
    assert api.parse("not the format") == [None] * 30
    assert api.parse_question("nothing here", "bar") == [None, None]
    vals = [None, 0.5, 2.0] + [None] * 27
    assert api.clip(vals)[:3] == [None, 0.5, 1.0]
    assert api.normalise(vals)[:3] == [None, 0.5, 2.0]          # a question with a missing value stays as it is
    assert api.mean([vals, [None] * 30])[:3] == [None, 0.5, 2.0]
    assert api.values({"bar": [None, 0.3]})[api.question_slice("bar")] == [None, 0.3]
    assert list(api.result([float("nan")] * 30)["fractions"]) == [None] * 30
    with pytest.raises(ValueError):
        api.result([0.5] * 29)
    with pytest.raises(TypeError):
        api.result(["0.5"] + [None] * 29)


def _reachable_strings(root, depth=4):
    """Strings reachable from ``root`` through public attributes and items."""
    seen, out, todo = set(), set(), [(root, 0)]
    while todo:
        obj, d = todo.pop()
        if id(obj) in seen or d > depth:
            continue
        seen.add(id(obj))
        if isinstance(obj, str):
            out.add(obj)
            continue
        if isinstance(obj, (int, float, bool, bytes, type(None))):
            continue
        if isinstance(obj, dict):
            todo += [(k, d + 1) for k in obj] + [(v, d + 1) for v in obj.values()]
            continue
        if isinstance(obj, (list, tuple, set, frozenset)):
            todo += [(v, d + 1) for v in obj]
            continue
        if type(obj).__module__ in ("builtins",) or callable(obj) and not hasattr(obj, "__dict__"):
            continue
        for name in dir(obj):
            if name.startswith("_"):
                continue
            try:
                todo.append((getattr(obj, name), d + 1))
            except Exception:
                pass
    return out


def test_nothing_handed_leads_to_a_validation_or_test_id(data, harness):
    held_out = set(data.splits["val"]) | set(data.splits["test"]) | set(data.splits["test_subset"])
    handed = [api.pool(), api.lm(), api.stored_prompt(), api.QUESTIONS, api.FOLLOW_UP, api.ANSWERS]
    found = set()
    for obj in handed:
        found |= _reachable_strings(obj)
    assert not (found & held_out)
    assert {ex.galaxy_id for ex in api.pool()} == set(data.splits["program_pool"])
    # the source check closes the ways around the public names
    for line in ("x = api._ctx", "x = api.pool.__globals__", "x = getattr(api, '_need')", "x = api.lm()._engine",
                 "import vlm.data", "from search import program_run", "x = vars(api)", "x = api.lm().__dict__"):
        source = (REPO / "search" / "programs" / "given_stage_d.py").read_text() + f"\n\ndef optimise(program):\n    {line}\n"
        assert check_source(source), line


def test_a_program_with_examples_saves_by_id_and_loads_back(data, harness, tmp_path):
    module = load("tree_fewshot.py")
    program = module.Program()
    pool = api.pool()
    program.ask["bar"].demos = [pool[0], pool[1]]
    program.ask["smooth-or-featured"].demos = [dspy.Example(image=pool[2].image, answer="smooth-or-featured: x")]
    program.ask["bar"].signature = program.ask["bar"].signature.with_instructions("NEW INSTRUCTIONS")
    path = tmp_path / "program.json"
    program_run.save_program(program, path, harness["pool_ids"])
    text = path.read_text()
    assert "base64" not in text and "program_pool:syn-p0000" in text and "NEW INSTRUCTIONS" in text
    assert program_run.pool_refs(path) == {"syn-p0000", "syn-p0001", "syn-p0002"}
    fresh = module.Program()
    program_run.load_program(fresh, path, {ex.galaxy_id: ex.image for ex in harness["examples"]})
    assert fresh.ask["bar"].signature.instructions == "NEW INSTRUCTIONS"
    assert [d["image"].url for d in fresh.ask["bar"].demos] == [pool[0].image.url, pool[1].image.url]
    assert fresh.ask["smooth-or-featured"].demos[0]["answer"] == "smooth-or-featured: x"
    img = val_image(data)
    assert list(fresh(image=img)["fractions"]) == list(program(image=img)["fractions"])
    # only pool galaxies can be saved as examples
    program.ask["bar"].demos = [dspy.Example(image=img, answer="x")]
    with pytest.raises(ValueError, match="not a program-pool galaxy"):
        program_run.save_program(program, tmp_path / "other.json", harness["pool_ids"])


def test_endpoint_options_through_the_interface(data, harness):
    ep = harness["ep"]
    predict = dspy.Predict(api.GalaxyVotes.with_instructions("One letter."))
    img = val_image(data, 5)
    probs = api.ask_probabilities(predict, img, ("A", "B", "C"))
    assert set(probs) == {"A", "B", "C"} and all(p is not None and 0 <= p <= 1 for p in probs.values())
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-3)   # the stand-in puts all its mass on the three
    assert ep.requests[-1]["logprobs"] == api.MAX_TOP_LOGPROBS and ep.requests[-1]["max_tokens"] == 8

    replies = api.ask_samples(predict, img, 3)
    assert len(replies) == 3 and len(set(replies)) > 1
    assert sorted(r["seed"] for r in ep.requests[-3:]) == [0, 1, 2]
    assert replies == api.ask_samples(predict, img, 3)            # same seeds, same replies
    calls = [json.loads(line) for line in harness["calls"].read_text().splitlines()]
    assert [c["seed"] for c in calls if c.get("seed") is not None] == [0, 1, 2, 0, 1, 2]   # logged by the harness

    with dspy.context(adapter=api.ImageAdapter()):               # a sampled call without a seed gets seed 0
        predict(image=img, config={"temperature": 0.9})
        assert ep.requests[-1]["seed"] == 0
        predict(image=img, config={"max_tokens": 5000})           # capped at 512
        assert ep.requests[-1]["max_tokens"] == 512

    predict.demos = [api.pool()[0], api.pool()[1]]                # two examples and the question make three images
    api.ask(predict, img)
    assert ep.requests[-1]["images"] == 3 and not ep.requests[-1]["plain"]


def test_a_model_that_takes_one_image_refuses_examples_cleanly(data, tmp_path):
    ep = FakeEndpoint(data, unparsed_share=0.0, multi_image=False)
    try:
        engine = program_run.EndpointEngine(ep.url, ep.name, tmp_path / "c.jsonl", "trial")
        lm = dspy.BaseLM(model=f"local/{ep.name}", engine=engine, cache=False, num_retries=0, temperature=0.0, max_tokens=256)
        examples, _ = program_run.pool_examples(program_run.Data(dict(n_pool=12, n_val=30, n_test_subset=8, n_test_extra=4)), 4)
        api._install(api._Context(lm, examples, PROMPT))
        predict = dspy.Predict(api.GalaxyVotes.with_instructions("x"))
        predict.demos = [examples[0]]
        with dspy.context(lm=lm), pytest.raises(Exception, match="does not take 2 images"):
            api.ask(predict, val_image(data))
    finally:
        api._install(None)
        ep.close()


def test_the_metric_is_the_frozen_scorer_on_one_galaxy(data, harness):
    from vlm.score import score

    ex = api.pool()[3]
    vals = [0.5] * 30
    vals[4] = None
    got = api.metric(ex, api.result(vals))
    target = np.array([[np.nan if v is None else v for v in ex.fractions]])
    votes = np.array([[ex.votes[q] for q in api.QUESTIONS]])
    frozen = score(np.array([[np.nan if v is None else v for v in vals]]), target, votes)["rmse"]
    assert float(got) == pytest.approx(1 - frozen) and math.isfinite(float(got))
    assert "Worst questions" in got.feedback and "could not be read" in got.feedback
