"""How the local endpoint reads a request and forms a reply (vlm/wire.py)."""

import base64
import io

import pytest
from PIL import Image

from vlm import wire


def data_url(colour=(10, 20, 30)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), colour).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def plain_body(**extra) -> dict:
    return {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": data_url()}}, {"type": "text", "text": "the prompt"}]}], **extra}


def test_the_request_of_the_earlier_stages_is_read_as_before():
    req = wire.read_chat(plain_body(max_tokens=256, temperature=0.0))
    assert req.plain and req.prompt == "the prompt" and len(req.images) == 1
    assert req.max_tokens == 256 and req.temperature == 0.0 and not req.sampled and not req.logprobs
    assert wire.read_chat(plain_body()).max_tokens == wire.DEFAULT_NEW_TOKENS


def test_at_most_512_new_tokens():
    assert wire.read_chat(plain_body(max_tokens=4000)).max_tokens == 512
    assert wire.read_chat(plain_body(max_completion_tokens=600)).max_tokens == 512


def test_a_sampled_request_needs_a_seed():
    with pytest.raises(wire.RequestError, match="seed"):
        wire.read_chat(plain_body(temperature=0.7))
    req = wire.read_chat(plain_body(temperature=0.7, seed=3))
    assert req.sampled and req.seed == 3


def test_one_reply_per_request():
    with pytest.raises(wire.RequestError, match="n must be 1"):
        wire.read_chat(plain_body(n=3))


def test_log_probabilities():
    req = wire.read_chat(plain_body(logprobs=True, top_logprobs=5))
    assert req.logprobs and req.top_logprobs == 5
    with pytest.raises(wire.RequestError):
        wire.read_chat(plain_body(logprobs=True, top_logprobs=21))
    with pytest.raises(wire.RequestError):
        wire.read_chat(plain_body(top_logprobs=3))


def test_a_conversation_with_several_images():
    body = {"model": "m", "messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url((1, 2, 3))}},
                                     {"type": "text", "text": "q"}]},
        {"role": "assistant", "content": "an example answer"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url((4, 5, 6))}},
                                     {"type": "text", "text": "q"}]}]}
    req = wire.read_chat(body)
    assert not req.plain and len(req.images) == 2 and [r for r, _ in req.turns] == ["user", "assistant", "user"]
    assert len(req.raw_images) == 2


def test_refused_requests():
    with pytest.raises(wire.RequestError, match="one image is required"):
        wire.read_chat({"model": "m", "messages": [{"role": "user", "content": "text only"}]})
    with pytest.raises(wire.RequestError, match="data URL"):
        wire.read_chat({"model": "m", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "http://example.org/a.png"}}]}]})
    body = plain_body()
    body["messages"].append({"role": "assistant", "content": "x"})
    body["messages"].insert(0, {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url()}}]})
    with pytest.raises(wire.RequestError, match="last turn"):
        wire.read_chat(body)


def test_reply_body():
    plain = wire.reply_body("m", "text")
    assert plain["choices"][0]["message"]["content"] == "text" and "logprobs" not in plain["choices"][0]
    entry = wire.token_entry("A", -0.1, [("A", -0.1), ("B", -2.0)])
    with_lp = wire.reply_body("m", "A", [entry])
    assert with_lp["choices"][0]["logprobs"]["content"][0]["top_logprobs"][1] == {"token": "B", "logprob": -2.0,
                                                                                    "bytes": [66]}
