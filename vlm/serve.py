"""A chat-completions endpoint (``/v1/chat/completions``) in front of one model, base or fine-tuned.

    python -m vlm.serve --model qwen3.5-0.8b --name qwen3.5-0.8b@base --port 8000
    python -m vlm.serve --model qwen3.5-0.8b --adapter runs/x/adapter --config runs/x/config.yaml \
        --name qwen3.5-0.8b@<adapter-hash>

The prompt searches use it so that they share image processing and generation with training and scoring. Requests with
the same prompt are batched and decoded greedily. ``logprobs`` returns token log-probabilities. ``temperature`` > 0
needs a ``seed``, and such a request runs alone so that it can be repeated. Several images per conversation work if
the model's processor takes them, otherwise the answer is status 400. A reply has at most 512 new tokens.

``--name`` must be unique per set of weights, because clients cache replies by model name.
"""

from __future__ import annotations

import argparse
import gc
import queue
import threading
import time
from concurrent.futures import Future

import torch
import uvicorn
from fastapi import FastAPI, HTTPException

from . import models, wire
from .config import load_config
from .models import encode, strip_reply


def render_conversation(processor, turns) -> str:
    """The conversation in the model's chat format, one placeholder per image. Reasoning mode is off where it can be."""
    messages = []
    for role, parts in turns:
        content = [{"type": "image"} if kind == "image" else {"type": "text", "text": v} for kind, v in parts]
        messages.append({"role": role, "content": content})
    extra = {}
    if "enable_thinking" in (getattr(processor, "chat_template", None) or ""):
        extra["enable_thinking"] = False
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **extra)


def encode_conversations(processor, convs: list, *, image_size=None, processor_kwargs=None):
    """Tokenise conversations with equal numbers of images. ``wire.RequestError`` if the processor takes fewer."""
    texts = [render_conversation(processor, turns) for turns in convs]
    images = [[models.resize(v, image_size) for _, parts in turns for kind, v in parts if kind == "image"]
              for turns in convs]
    processor.tokenizer.padding_side = "left"
    try:
        return processor(images=images, text=texts, padding=True, return_tensors="pt", **(processor_kwargs or {}))
    except Exception as exc:
        raise wire.RequestError(f"this model's processor does not take {len(images[0])} images in one request: "
                                f"{type(exc).__name__}: {str(exc)[:300]}") from exc


class Item:
    """A request in the queue. Requests with equal ``key`` can share a batch."""

    def __init__(self, req: "wire.ChatRequest"):
        self.req, self.fut = req, Future()
        r = req
        if r.sampled:   # generated alone, since the seed decides the reply
            self.key = ("sampled", id(self))
        elif r.plain:
            self.key = ("plain", r.prompt, r.logprobs, r.top_logprobs)
        else:
            self.key = ("conversation", repr([(role, [v if k == "text" else "<image>" for k, v in parts])
                                              for role, parts in r.turns]), r.logprobs, r.top_logprobs)


class Batcher(threading.Thread):
    def __init__(self, model, processor, image_size, processor_kwargs, max_batch: int, wait_ms: int):
        super().__init__(daemon=True)
        self.model, self.processor = model, processor
        self.image_size, self.processor_kwargs = image_size, processor_kwargs
        self.max_batch, self.wait = max_batch, wait_ms / 1000
        self.q: queue.Queue = queue.Queue()

    def submit(self, image, prompt: str, max_tokens: int) -> Future:
        """A plain greedy request. The future gives the reply text."""
        req = wire.ChatRequest(turns=[("user", [("image", image), ("text", prompt)])],
                               max_tokens=min(max_tokens, wire.MAX_NEW_TOKENS))
        text: Future = Future()
        item = self.submit_request(req)
        item.add_done_callback(lambda f: text.set_exception(f.exception()) if f.exception() else text.set_result(f.result()["text"]))
        return text

    def submit_request(self, req: "wire.ChatRequest") -> Future:
        """Any request. The future gives ``{"text": ..., "logprobs": [...] or None}``."""
        item = Item(req)
        self.q.put(item)
        return item.fut

    def run(self):
        held = None
        while True:
            first = held or self.q.get()
            held = None
            batch = [first]
            deadline = time.time() + self.wait
            while len(batch) < self.max_batch:
                try:
                    item = self.q.get(timeout=max(0.0, deadline - time.time()))
                except queue.Empty:
                    break
                if item.key != first.key:  # goes into the next batch
                    held = item
                    break
                batch.append(item)
            self.answer(batch)

    def answer(self, batch):
        try:
            texts = self.generate_requests([b.req for b in batch])
        except Exception as exc:
            if not ("out of memory" in str(exc).lower() and len(batch) > 1):
                for b in batch:
                    b.fut.set_exception(exc)
                return
            texts = None
        if texts is None:  # out of memory: answer in halves, outside the handler so that the failed batch is freed
            gc.collect()
            torch.cuda.empty_cache()
            self.max_batch = max(1, len(batch) // 2)
            self.answer(batch[: len(batch) // 2])
            self.answer(batch[len(batch) // 2:])
            return
        for b, text in zip(batch, texts):
            b.fut.set_result(text)

    @torch.inference_mode()
    def generate(self, images, prompt: str, max_tokens: int) -> list[str]:
        tok = self.processor.tokenizer
        enc = encode(self.processor, images, prompt, image_size=self.image_size,
                     processor_kwargs=self.processor_kwargs, padding_side="left").to(self.model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        return [strip_reply(t) for t in tok.batch_decode(gen, skip_special_tokens=True)]

    @torch.inference_mode()
    def generate_requests(self, reqs: list) -> list[dict]:
        """Answer requests that share a key."""
        first = reqs[0]
        max_tokens = max(r.max_tokens for r in reqs)
        if first.plain and not first.sampled and not first.logprobs:
            return [{"text": t, "logprobs": None} for t in self.generate([r.images[0] for r in reqs], first.prompt, max_tokens)]
        tok = self.processor.tokenizer
        if first.plain:
            enc = encode(self.processor, [r.images[0] for r in reqs], first.prompt, image_size=self.image_size,
                         processor_kwargs=self.processor_kwargs, padding_side="left")
        else:
            enc = encode_conversations(self.processor, [r.turns for r in reqs], image_size=self.image_size,
                                       processor_kwargs=self.processor_kwargs)
        enc = enc.to(self.model.device)
        kw = dict(max_new_tokens=max_tokens, pad_token_id=tok.pad_token_id, return_dict_in_generate=True,
                  output_logits=first.logprobs)
        if first.sampled:
            kw.update(do_sample=True, temperature=first.temperature)
            if first.top_p is not None:
                kw["top_p"] = first.top_p
            torch.manual_seed(first.seed)
            torch.cuda.manual_seed_all(first.seed)
        else:
            kw["do_sample"] = False
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.generate(**enc, **kw)
        gen = out.sequences[:, enc["input_ids"].shape[1]:]
        texts = [strip_reply(t) for t in tok.batch_decode(gen, skip_special_tokens=True)]
        results = []
        for b, text in enumerate(texts):
            lps = None
            if first.logprobs:
                lps = []
                ends = {tok.eos_token_id, tok.pad_token_id} - {None}
                for t in range(gen.shape[1]):
                    token_id = int(gen[b, t])
                    if token_id in ends:
                        break
                    logp = torch.log_softmax(out.logits[t][b].float(), dim=-1)
                    top = []
                    if first.top_logprobs:
                        vals, idx = torch.topk(logp, first.top_logprobs)
                        top = [(tok.decode([int(i)]), float(v)) for v, i in zip(vals, idx)]
                    lps.append(wire.token_entry(tok.decode([token_id]), float(logp[token_id]), top))
            results.append({"text": text, "logprobs": lps})
        return results


def read_request(body: dict):
    """(image, prompt text) of a request with one image."""
    try:
        req = wire.read_chat(body)
    except wire.RequestError as exc:
        raise HTTPException(400, str(exc))
    if not req.plain:
        raise HTTPException(400, "one image is required")
    return req.images[0], req.prompt


def build_app(name: str, batcher: Batcher) -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    def list_models():
        return {"object": "list", "data": [{"id": name, "object": "model"}]}

    @app.post("/v1/chat/completions")
    def chat(body: dict):
        if body.get("model") != name:
            raise HTTPException(404, f"this server only serves {name!r}")
        try:
            req = wire.read_chat(body)
            out = batcher.submit_request(req).result()
        except wire.RequestError as exc:
            raise HTTPException(400, str(exc))
        return wire.reply_body(name, out["text"], out["logprobs"] if req.logprobs else None)

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True, help="unique served model name")
    ap.add_argument("--adapter", help="LoRA adapter folder")
    ap.add_argument("--config", help="training config of the adapter (image settings are taken from it)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--wait-ms", type=int, default=60)
    a = ap.parse_args()

    model, processor = models.load(models.MODELS[a.model])
    image_size, processor_kwargs = None, {}
    if a.config:
        cfg = load_config(a.config)
        image_size, processor_kwargs = cfg["image_size"], cfg["processor_kwargs"]
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    if getattr(model, "check_cached_decoding", False):   # model code from the hub: cached decoding must equal uncached
        from .data import GalaxySplit
        from .prompts import SEED_PROMPT

        first = GalaxySplit("val", 2)
        # allow near-ties, because of mixed precision and a prompt the adapter was not trained on
        models.check_cached_decoding(model, processor, [first.image(0), first.image(1)], SEED_PROMPT,
                                     image_size=image_size, processor_kwargs=processor_kwargs, near_tie=0.1)
    batcher = Batcher(model, processor, image_size, processor_kwargs, a.max_batch, a.wait_ms)
    batcher.start()
    uvicorn.run(build_app(a.name, batcher), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
