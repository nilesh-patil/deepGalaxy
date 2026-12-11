"""The endpoint's options (vlm/serve.py) with a stubbed model and processor. Needs PyTorch. The web framework is
stubbed where it is not installed, and no request goes over a socket.
"""

import base64
import io
import json
import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

VOCAB = ["<pad>", "A", "B", "C"]


def _web_stubs() -> dict:
    """Stand-ins for fastapi and uvicorn if they are not installed."""
    out = {}
    try:
        import fastapi  # noqa: F401
    except ImportError:
        fastapi = types.ModuleType("fastapi")

        class HTTPException(Exception):
            def __init__(self, status_code, detail=None):
                super().__init__(detail)
                self.status_code, self.detail = status_code, detail

        class FastAPI:
            def __init__(self):
                self.routes = []

            def _add(self, path):
                def deco(fn):
                    self.routes.append(SimpleNamespace(path=path, endpoint=fn))
                    return fn
                return deco

            get = post = _add

        fastapi.HTTPException, fastapi.FastAPI = HTTPException, FastAPI
        out["fastapi"] = fastapi
    try:
        import uvicorn  # noqa: F401
    except ImportError:
        uvicorn = types.ModuleType("uvicorn")
        uvicorn.run = lambda *a, **k: None
        out["uvicorn"] = uvicorn
    return out


@pytest.fixture(scope="module")
def serve():
    stubs = _web_stubs()
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        sys.modules.pop("vlm.serve", None)
        from vlm import serve as module
        yield module
    finally:
        sys.modules.pop("vlm.serve", None)
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class Enc(dict):
    def to(self, device):
        return self


class Tok:
    pad_token_id = 0
    eos_token_id = 0
    padding_side = "right"
    pad_token = "<pad>"
    eos_token = "<pad>"

    def decode(self, ids):
        return "".join(VOCAB[int(i)] for i in ids)

    def batch_decode(self, seqs, skip_special_tokens=True):
        return ["".join(VOCAB[int(i)] for i in s if int(i) != 0) for s in seqs]


class Proc:
    chat_template = ""

    def __init__(self, max_images=4):
        self.tokenizer, self.max_images, self.calls = Tok(), max_images, []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        return json.dumps(messages)

    def __call__(self, images=None, text=None, padding=True, return_tensors="pt", **kw):
        per = len(images[0]) if isinstance(images[0], list) else 1
        if per > self.max_images:
            raise ValueError(f"expected at most {self.max_images} image(s)")
        self.calls.append({"images": images, "text": text})
        return Enc(input_ids=torch.ones(len(text), 3, dtype=torch.long),
                   attention_mask=torch.ones(len(text), 3, dtype=torch.long))


class Model:
    device = "cpu"

    def __init__(self):
        self.calls = []

    def generate(self, input_ids=None, attention_mask=None, max_new_tokens=8, do_sample=False, pad_token_id=0,
                 return_dict_in_generate=False, output_logits=False, temperature=None, top_p=None):
        self.calls.append(dict(do_sample=do_sample, temperature=temperature, dict=return_dict_in_generate,
                               logits=output_logits, max_new_tokens=max_new_tokens))
        b = input_ids.shape[0]
        new = torch.randint(1, 4, (b, 2)) if do_sample else torch.tensor([[1, 2]] * b)
        seq = torch.cat([input_ids, new], dim=1)
        if not return_dict_in_generate:
            return seq
        step = torch.log(torch.tensor([0.05, 0.6, 0.3, 0.05])).repeat(b, 1)
        return SimpleNamespace(sequences=seq, logits=(step, step) if output_logits else None)


def image(colour=(1, 2, 3)):
    return Image.new("RGB", (4, 4), colour)


def url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def batcher(serve, max_images=4):
    return serve.Batcher(Model(), Proc(max_images), None, {}, max_batch=8, wait_ms=5)


def plain(serve, **opts):
    return serve.wire.ChatRequest(turns=[("user", [("image", image()), ("text", "the prompt")])], **opts)


def test_the_earlier_request_takes_the_earlier_path(serve):
    b = batcher(serve)
    out = b.generate_requests([plain(serve), plain(serve)])
    assert [o["text"] for o in out] == ["AB", "AB"] and all(o["logprobs"] is None for o in out)
    assert b.model.calls == [dict(do_sample=False, temperature=None, dict=False, logits=False, max_new_tokens=256)]
    assert b.processor.calls[0]["images"] == [[image()], [image()]]


def test_log_probabilities_of_the_reply(serve):
    b = batcher(serve)
    out = b.generate_requests([plain(serve, logprobs=True, top_logprobs=2)])[0]
    first = out["logprobs"][0]
    assert first["token"] == "A" and first["logprob"] == pytest.approx(torch.log(torch.tensor(0.6)).item(), abs=1e-5)
    assert [t["token"] for t in first["top_logprobs"]] == ["A", "B"]
    assert b.model.calls[0]["logits"] is True and b.model.calls[0]["do_sample"] is False


def test_a_seeded_sample_is_the_same_for_the_same_seed(serve):
    b = batcher(serve)
    one = [b.generate_requests([plain(serve, temperature=0.8, seed=s)])[0]["text"] for s in (1, 2, 3, 1, 2, 3)]
    assert one[:3] == one[3:]
    assert all(c["do_sample"] and c["temperature"] == 0.8 for c in b.model.calls)


def test_a_conversation_with_several_images(serve):
    b = batcher(serve)
    turns = [("user", [("image", image((1, 1, 1))), ("text", "q")]), ("assistant", [("text", "AB")]),
             ("user", [("image", image((2, 2, 2))), ("text", "q")])]
    out = b.generate_requests([serve.wire.ChatRequest(turns=turns)])
    assert out[0]["text"] == "AB"
    call = b.processor.calls[0]
    assert call["images"] == [[image((1, 1, 1)), image((2, 2, 2))]]
    rendered = json.loads(call["text"][0])
    assert [m["role"] for m in rendered] == ["user", "assistant", "user"]
    assert rendered[0]["content"] == [{"type": "image"}, {"type": "text", "text": "q"}]


def test_a_processor_that_takes_one_image_refuses_cleanly(serve):
    b = batcher(serve, max_images=1)
    turns = [("user", [("image", image()), ("text", "q")]), ("assistant", [("text", "AB")]),
             ("user", [("image", image()), ("text", "q")])]
    with pytest.raises(serve.wire.RequestError, match="does not take 2 images"):
        b.generate_requests([serve.wire.ChatRequest(turns=turns)])


def test_the_route_answers_and_refuses_with_400(serve):
    b = batcher(serve, max_images=1)
    b.start()
    app = serve.build_app("m", b)
    chat = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/v1/chat/completions")
    body = {"model": "m", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url(image())}},
                                                                   {"type": "text", "text": "p"}]}]}
    assert chat(body)["choices"][0]["message"]["content"] == "AB"
    lp = chat(dict(body, logprobs=True, top_logprobs=1))
    assert lp["choices"][0]["logprobs"]["content"][0]["token"] == "A"
    HTTPException = sys.modules["vlm.serve"].HTTPException
    for bad in (dict(body, temperature=0.5), dict(body, n=2)):
        with pytest.raises(HTTPException) as err:
            chat(bad)
        assert err.value.status_code == 400
    two = {"model": "m", "messages": body["messages"] + [{"role": "assistant", "content": "AB"}] + body["messages"]}
    with pytest.raises(HTTPException) as err:
        chat(two)
    assert err.value.status_code == 400 and "does not take 2 images" in str(err.value.detail)
    assert serve.read_request(body)[1] == "p"   # for plain requests
