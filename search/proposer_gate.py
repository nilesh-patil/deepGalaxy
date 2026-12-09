"""The way from a candidate's optimisation step, which runs on a VM, to the proposer.

The VMs hold no credentials and no proposer command. ``api.proposer_lm()`` there calls this HTTP service of the search
loop (``search/program_search.py``) on the driver. It listens on 127.0.0.1 and is reached through a reverse ssh tunnel
(``cloud/reverse_tunnel.sh``) while the candidate's trial or optimisation step runs.

A request holds chat turns of text and images as bytes, the answer is the proposer's reply text. The gate saves the
images in its own folder and names the files in the prompt, so the VM can send no path, URL or command. The caps below
limit the size and number of requests.

Each candidate has a random token that the loop closes when the optimisation step has ended. Calls and refusals go to
``calls.jsonl`` in the candidate's folder, with the seconds spent waiting for a proposer slot, which count towards the
time limit of the step. The VM gets status 503 if the proposer is at its usage limit and 502 for its other failures.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROUTE = "/v1/propose"
MAX_CALLS = 300                 # per candidate, trials included
MAX_TEXT_CHARS = 200_000        # characters per request
MAX_IMAGES = 8                  # per request
MAX_IMAGE_BYTES = 2_000_000     # per image
MAX_BODY_BYTES = 24_000_000     # per request as sent
CALL_TIMEOUT = 900              # seconds for one answer, without the wait for a slot
CLIENT_TIMEOUT = 3600           # seconds the VM side waits, the candidate's own clock stops it sooner
ROLES = ("system", "user", "assistant")
MEDIA = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
IMAGE_NOTE = ("\n\nNote: images are given as files. Open every [image file: ...] path above and look at it "
              "before answering.")


class Refused(Exception):
    def __init__(self, status: int, reason: str):
        super().__init__(reason)
        self.status, self.reason = status, reason


class _Token:
    def __init__(self, folder: Path, label: str):
        self.folder, self.label = Path(folder), label
        self.open, self.calls, self.refused, self.t0 = True, 0, 0, time.time()
        self.lock = threading.Lock()


class Gate:
    def __init__(self, scratch: Path, propose=None, port: int = 0, log_dir: Path | None = None):
        if propose is None:
            from .reflect import run_proposer

            def propose(prompt, info=None):
                return run_proposer(prompt, timeout=CALL_TIMEOUT, retries=1, info=info)
        self.scratch, self._propose = Path(scratch), propose
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(log_dir) if log_dir else self.scratch   # for refusals without a candidate
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._tokens: dict[str, _Token] = {}
        self._lock = threading.Lock()
        gate = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status: int, body: dict):
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _refuse(self):
                gate._note_refusal(None, f"{self.command} {self.path[:80]}")
                self._send(404, {"error": "refused: the gate takes POST " + ROUTE + " only"})

            do_GET = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = _refuse

            def do_POST(self):
                if self.path != ROUTE:
                    return self._refuse()
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    if length <= 0 or length > MAX_BODY_BYTES:
                        raise Refused(413, f"a request is at most {MAX_BODY_BYTES} bytes")
                    status, body = 200, {"reply": gate.call(self.rfile.read(length))}
                except Refused as exc:
                    status, body = exc.status, {"error": "refused: " + exc.reason}
                except Exception as exc:   # from the proposer
                    limited = type(exc).__name__ == "ProposerUsageLimit"
                    status = 503 if limited else 502
                    body = {"error": ("the proposer is at its usage limit: " if limited else "the proposer failed: ")
                            + str(exc)[-300:]}
                self._send(status, body)

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 64

        self.server = Server(("127.0.0.1", port), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    # tokens
    def open(self, folder: Path, label: str = "") -> str:
        """A new token for one candidate, whose calls go to ``folder/calls.jsonl``."""
        token = secrets.token_urlsafe(24)
        Path(folder).mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._tokens[token] = _Token(folder, label)
        self._write(self._tokens[token], {"event": "open", "label": label})
        return token

    def close(self, token: str | None) -> None:
        t = self._tokens.get(token or "")
        if t is not None and t.open:
            t.open = False
            self._write(t, {"event": "close", "calls": t.calls, "refused": t.refused})

    def stats(self, token: str | None) -> dict:
        t = self._tokens.get(token or "")
        return {"calls": t.calls, "refused": t.refused, "open": t.open} if t else {"calls": 0, "refused": 0, "open": False}

    def shutdown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    # one call
    def _write(self, t: _Token, row: dict) -> None:
        row = {"t": round(time.time() - t.t0, 2), **row}
        with t.lock, open(t.folder / "calls.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")

    def _note_refusal(self, t: _Token | None, reason: str) -> None:
        if t is not None:
            with t.lock:
                t.refused += 1
            self._write(t, {"event": "refused", "reason": reason})
        else:
            with self._lock, open(self.log_dir / "refused.jsonl", "a") as fh:
                fh.write(json.dumps({"reason": reason}) + "\n")

    def call(self, raw: bytes) -> str:
        """Send one request (JSON bytes) to the proposer and return its reply."""
        try:
            req = json.loads(raw)
        except ValueError:
            self._note_refusal(None, "not JSON")
            raise Refused(400, "the request is not JSON")
        if not isinstance(req, dict) or set(req) != {"token", "messages"}:
            self._note_refusal(None, "unexpected fields")
            raise Refused(400, "a request holds exactly a token and messages")
        t = self._tokens.get(req["token"]) if isinstance(req["token"], str) else None
        if t is None:
            self._note_refusal(None, "unknown token")
            raise Refused(403, "unknown token")
        if not t.open:
            self._note_refusal(t, "closed token")
            raise Refused(403, "this token is closed (its optimisation step has ended)")
        try:
            prompt, images = self._prompt(req["messages"], t)
        except Refused as exc:
            self._note_refusal(t, exc.reason)
            raise
        with t.lock:
            if t.calls >= MAX_CALLS:
                over = True
            else:
                over, t.calls = False, t.calls + 1
                n = t.calls
        if over:
            self._note_refusal(t, "call cap")
            raise Refused(429, f"at most {MAX_CALLS} proposer calls per candidate")
        start, info = time.time(), {}
        try:
            reply = self._propose(prompt, info)
        except Exception as exc:
            self._write(t, {"event": "call", "n": n, "seconds": round(time.time() - start, 1), "images": images,
                            **info, "usage_limit": type(exc).__name__ == "ProposerUsageLimit",
                            "prompt": prompt, "error": str(exc)[-500:]})
            raise
        self._write(t, {"event": "call", "n": n, "seconds": round(time.time() - start, 1), "images": images, **info,
                        "usage_limit": False, "prompt_chars": len(prompt), "reply_chars": len(reply),
                        "prompt": prompt, "reply": reply})
        return reply

    def _prompt(self, messages, t: _Token) -> tuple[str, int]:
        """The prompt for the proposer, formatted like ``search.reflect.CommandEngine``, and the number of images."""
        if not isinstance(messages, list) or not messages:
            raise Refused(400, "messages must be a non-empty list")
        blocks, chars, images = [], 0, 0
        for m in messages:
            if not isinstance(m, dict) or set(m) != {"role", "parts"} or m["role"] not in ROLES \
                    or not isinstance(m["parts"], list):
                raise Refused(400, "each message is {role: system|user|assistant, parts: [...]}")
            bits = []
            for p in m["parts"]:
                if not isinstance(p, dict):
                    raise Refused(400, "each part is an object")
                if set(p) == {"type", "text"} and p["type"] == "text" and isinstance(p["text"], str):
                    text = p["text"]
                    if "[image" in text.lower():
                        raise Refused(400, "text may not hold image references; send images as bytes")
                    chars += len(text)
                    bits.append(text)
                elif set(p) == {"type", "media_type", "data"} and p["type"] == "image" and p["media_type"] in MEDIA \
                        and isinstance(p["data"], str):
                    images += 1
                    if images > MAX_IMAGES:
                        raise Refused(413, f"at most {MAX_IMAGES} images per request")
                    try:
                        data = base64.b64decode(p["data"], validate=True)
                    except (binascii.Error, ValueError):
                        raise Refused(400, "image data is not base64")
                    if not data or len(data) > MAX_IMAGE_BYTES:
                        raise Refused(413, f"an image is at most {MAX_IMAGE_BYTES} bytes")
                    bits.append(f"[image file: {self._save(data, p['media_type'])}]")
                else:
                    raise Refused(400, "a part is {type: text, text} or {type: image, media_type, data}")
            blocks.append(f"<{m['role']}>\n" + "\n".join(bits) + f"\n</{m['role']}>")
        if chars > MAX_TEXT_CHARS:
            raise Refused(413, f"a request holds at most {MAX_TEXT_CHARS} characters of text")
        return "\n\n".join(blocks) + (IMAGE_NOTE if images else ""), images

    def _save(self, data: bytes, media_type: str) -> str:
        path = self.scratch / (hashlib.sha256(data).hexdigest()[:20] + MEDIA[media_type])
        if not path.exists():
            path.write_bytes(data)
        return str(path.resolve())


# the client, on the VM
def dspy_image_marks(text: str) -> str:
    """DSPy's GEPA proposer marks images as ``[IMAGE-<n> - see visual content]``, but the gate refuses ``[image`` in
    text. The marks get round brackets."""
    return re.sub(r"\[(IMAGE-\d+[^\]\n]*)\]", r"(\1)", text)


class GateEngine:
    """The client on the VM: a DSPy engine that sends requests to the gate with the candidate's token."""

    def __init__(self, url: str, token: str, timeout: float = CLIENT_TIMEOUT):
        self._url, self._token, self._timeout = url.rstrip("/") + ROUTE, token, timeout

    def complete(self, request):
        from dspy.lm15 import (ImagePart, InvalidRequestError, Message, Response, ServerError, TextPart, TransportError,
                               Usage)

        messages = []
        if request.system:
            system = request.system if isinstance(request.system, str) else \
                "\n".join(getattr(p, "text", "") for p in request.system)
            messages.append({"role": "system", "parts": [{"type": "text", "text": dspy_image_marks(system)}]})
        for m in request.messages:
            parts = []
            for p in m.parts:
                if isinstance(p, TextPart):
                    parts.append({"type": "text", "text": dspy_image_marks(p.text)})
                elif isinstance(p, ImagePart):
                    if p.url and p.url.startswith("data:"):
                        head, b64 = p.url.split(",", 1)
                        parts.append({"type": "image", "media_type": head[5:].split(";")[0], "data": b64})
                    elif p.data:
                        parts.append({"type": "image", "media_type": p.media_type or "image/png", "data": p.data})
                    else:
                        raise InvalidRequestError("the proposer takes images as bytes only (no paths, no URLs)")
                else:
                    raise InvalidRequestError(f"the proposer takes text and images only, not {type(p).__name__}")
            role = m.role if m.role in ROLES else "system"
            messages.append({"role": role, "parts": parts})
        body = json.dumps({"token": self._token, "messages": messages}).encode()
        req = urllib.request.Request(self._url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                reply = json.loads(resp.read())["reply"]
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:500]
            if exc.code < 500:
                raise InvalidRequestError(f"the proposer gate refused the request: {detail}", status=exc.code)
            raise ServerError(f"the proposer failed: {detail}", status=exc.code)
        except (urllib.error.URLError, OSError) as exc:
            raise TransportError(f"no answer from the proposer gate: {exc}")
        return Response(id=None, model=request.model, message=Message.assistant([TextPart(reply)]),
                        finish_reason="stop", usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))
