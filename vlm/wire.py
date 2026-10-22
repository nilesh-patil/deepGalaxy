"""Request and reply format of the local chat-completions endpoint (``vlm/serve.py``).

A module of its own so that the stand-in endpoint of the synthetic runs (``search/program_synthetic.py``) reads
requests the same way, and so that it can be tested without PyTorch.

``read_chat`` turns a request body into a ``ChatRequest``. A turn is a role and a list of ``("image", PIL image)`` and
``("text", str)`` parts, and at least one image is required. ``max_tokens`` defaults to 256 and is capped at
``MAX_NEW_TOKENS``. Without a temperature the reply is greedy, and a sampled one needs a ``seed``. ``n`` other than 1
is refused.

A request with one image and no assistant turn is ``plain``: its texts are joined into one prompt after the image.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field

MAX_NEW_TOKENS = 512
DEFAULT_NEW_TOKENS = 256
MAX_TOP_LOGPROBS = 20


class RequestError(ValueError):
    """A refused request, answered with status 400."""


@dataclass
class ChatRequest:
    turns: list[tuple[str, list[tuple[str, object]]]]
    max_tokens: int = DEFAULT_NEW_TOKENS
    temperature: float = 0.0
    seed: int | None = None
    top_p: float | None = None
    logprobs: bool = False
    top_logprobs: int = 0
    raw_images: list[bytes] = field(default_factory=list)

    @property
    def images(self) -> list:
        return [v for _, parts in self.turns for kind, v in parts if kind == "image"]

    @property
    def plain(self) -> bool:
        """One image and no assistant turn."""
        return len(self.images) == 1 and all(role != "assistant" for role, _ in self.turns)

    @property
    def prompt(self) -> str:
        """The texts of a plain request as one prompt."""
        return "\n\n".join(v for _, parts in self.turns for kind, v in parts if kind == "text" and v)

    @property
    def sampled(self) -> bool:
        return self.temperature > 0


def _image(url: str):
    from PIL import Image

    if not url.startswith("data:"):
        raise RequestError("send the image as a data URL")
    raw = base64.b64decode(url.split(",", 1)[1])
    return raw, Image.open(io.BytesIO(raw)).convert("RGB")


def read_chat(body: dict) -> ChatRequest:
    """Read a chat-completions request body. Images come as data URLs."""
    turns, raws = [], []
    for msg in body.get("messages", []):
        role = msg.get("role", "user")
        if role not in ("system", "user", "assistant"):
            raise RequestError(f"messages of role {role!r} are not served")
        content = msg.get("content")
        parts: list[tuple[str, object]] = []
        if isinstance(content, str):
            parts.append(("text", content))
        else:
            for part in content or []:
                if part.get("type") == "text":
                    parts.append(("text", part["text"]))
                elif part.get("type") == "image_url":
                    raw, img = _image(part["image_url"]["url"])
                    if role != "user":
                        raise RequestError("images are taken in user turns only")
                    parts.append(("image", img))
                    raws.append(raw)
        turns.append((role, parts))
    req = ChatRequest(turns=turns, raw_images=raws)
    if not req.images:
        raise RequestError("one image is required")
    if not req.plain and turns and turns[-1][0] != "user":
        raise RequestError("the last turn must be the user's")

    n = body.get("n")
    if n not in (None, 1):
        raise RequestError("n must be 1: one request, one reply (send one request per sampled reply)")
    req.max_tokens = min(int(body.get("max_tokens") or body.get("max_completion_tokens") or DEFAULT_NEW_TOKENS),
                         MAX_NEW_TOKENS)
    if req.max_tokens < 1:
        raise RequestError("max_tokens must be at least 1")
    req.temperature = float(body.get("temperature") or 0.0)
    if req.temperature < 0:
        raise RequestError("temperature must not be negative")
    if body.get("top_p") is not None:
        req.top_p = float(body["top_p"])
    if body.get("seed") is not None:
        req.seed = int(body["seed"])
    if req.sampled and req.seed is None:
        raise RequestError("a sampled request (temperature > 0) needs a seed")
    req.logprobs = bool(body.get("logprobs"))
    top = body.get("top_logprobs")
    if top is not None:
        if not req.logprobs:
            raise RequestError("top_logprobs needs logprobs")
        req.top_logprobs = int(top)
        if not 0 <= req.top_logprobs <= MAX_TOP_LOGPROBS:
            raise RequestError(f"top_logprobs must be between 0 and {MAX_TOP_LOGPROBS}")
    return req


def token_entry(token: str, logprob: float, top: list[tuple[str, float]]) -> dict:
    return {"token": token, "logprob": float(logprob), "bytes": list(token.encode("utf-8")),
            "top_logprobs": [{"token": t, "logprob": float(lp), "bytes": list(t.encode("utf-8"))} for t, lp in top]}


def reply_body(name: str, text: str, logprobs: list[dict] | None = None, finish_reason: str = "stop") -> dict:
    choice = {"index": 0, "finish_reason": finish_reason, "message": {"role": "assistant", "content": text}}
    if logprobs is not None:
        choice["logprobs"] = {"content": logprobs}
    return {"id": "chatcmpl-local", "object": "chat.completion", "created": 0, "model": name, "choices": [choice],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
