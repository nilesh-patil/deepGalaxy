"""The proposer (reflection model) as an external command, for ``gepa.optimize_anything`` and ``dspy.GEPA``.

``PROPOSER_CMD`` is a shell command that reads a prompt on stdin and writes its reply to stdout. Images are written to
``PROPOSER_SCRATCH`` and referenced by path. Prompts with images go to ``PROPOSER_CMD_IMAGES`` if set, so that
``PROPOSER_CMD`` needs no tools. ``PROPOSER_SETTING`` and ``PROPOSER_SETTING_IMAGES`` say in words what each may do.

At most ``PROPOSER_MAX_PARALLEL`` calls (default 10) run at once on the machine, because each is a process of a few
hundred MB. The slots are lock files under ``PROPOSER_SCRATCH``, shared by all searches that use the same folder. The
wait counts towards the 20 minutes of a candidate's optimisation step.
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

_LOCK = threading.Lock()


def _scratch() -> Path:
    d = Path(os.environ.get("PROPOSER_SCRATCH") or Path(tempfile.gettempdir()) / "proposer_images")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _log(entry: dict) -> None:
    path = os.environ.get("PROPOSER_LOG")
    if path:
        with _LOCK, open(path, "a") as fh:
            fh.write(json.dumps(entry) + "\n")


LEGACY_SETTING = "with file-read tool"   # assumed for generations without a recorded setting
GIVEN = "given, not proposed"


def _has_images(prompt: str) -> bool:
    return "[image file: " in prompt


def proposer_setting(images: bool = False) -> str:
    """What the proposer command may do, as stated in the environment."""
    if images and os.environ.get("PROPOSER_CMD_IMAGES"):
        return os.environ.get("PROPOSER_SETTING_IMAGES", "not stated")
    return os.environ.get("PROPOSER_SETTING", "not stated")


def generation_setting(gen_dir: Path, adopted: bool) -> str:
    """The setting a generation was proposed under, kept in its folder since a restarted loop may have another one."""
    path = Path(gen_dir) / "proposer_setting.txt"
    if adopted:
        return path.read_text().strip() if path.exists() else LEGACY_SETTING
    path.write_text(proposer_setting())
    return proposer_setting()


DEFAULT_MAX_PARALLEL = 10
# output of a proposer that has hit a usage limit
USAGE_LIMIT = re.compile(r"usage limit|rate.?limit|limit reached|limit will reset|resets? at|too many requests|"
                         r"\b429\b|quota|out of (credits|extra usage)|overloaded", re.I)


class ProposerUsageLimit(RuntimeError):
    """The last attempt failed on a usage limit."""


def max_parallel() -> int:
    try:
        return max(1, int(os.environ.get("PROPOSER_MAX_PARALLEL", DEFAULT_MAX_PARALLEL)))
    except ValueError:
        return DEFAULT_MAX_PARALLEL


@contextmanager
def proposer_slot():
    """Hold one of the ``PROPOSER_MAX_PARALLEL`` slots. Yields (slot, seconds waited)."""
    folder = Path(os.environ["PROPOSER_SLOTS"]) if os.environ.get("PROPOSER_SLOTS") else _scratch() / "slots"
    folder.mkdir(parents=True, exist_ok=True)   # PROPOSER_SLOTS overrides the folder
    start, n = time.time(), max_parallel()
    while True:
        for i in range(n):
            fh = open(folder / f"slot_{i}.lock", "a")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.close()
                continue
            try:
                yield i, round(time.time() - start, 2)
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()
            return
        time.sleep(0.25)


def run_proposer(prompt: str, timeout: float = 600, retries: int = 5, info: dict | None = None) -> str:
    """The proposer's reply to one prompt. ``info`` receives the seconds waited, attempts and usage-limit failures."""
    cmd = (os.environ.get("PROPOSER_CMD_IMAGES") if _has_images(prompt) else None) or os.environ.get("PROPOSER_CMD")
    if not cmd:
        raise RuntimeError("PROPOSER_CMD is not set")
    info = {} if info is None else info
    info.update(slot_wait_seconds=0.0, attempts=0, usage_limit_attempts=0)
    last, limited = "", False
    for attempt in range(retries + 1):
        with proposer_slot() as (slot, waited):
            start = time.time()
            try:
                proc = subprocess.run(cmd, shell=True, input=prompt, capture_output=True, text=True,
                                      timeout=timeout, cwd=str(_scratch()))
                code, reply, err = proc.returncode, proc.stdout.strip(), proc.stderr.strip()
            except subprocess.TimeoutExpired:
                code, reply, err = -1, "", "timed out"
        failed = not (code == 0 and reply)
        limited = failed and bool(USAGE_LIMIT.search(err[-2000:] + "\n" + reply[-2000:]))
        info["slot_wait_seconds"] = round(info["slot_wait_seconds"] + waited, 2)
        info["attempts"] += 1
        info["usage_limit_attempts"] += int(limited)
        _log({"attempt": attempt, "seconds": round(time.time() - start, 1), "exit": code,
              "slot": slot, "slot_wait_seconds": waited, "usage_limit": limited,
              "setting": proposer_setting(_has_images(prompt)),
              "prompt_chars": len(prompt), "reply_chars": len(reply), "prompt": prompt, "reply": reply,
              **({"error": err[-500:]} if failed else {})})
        if not failed:
            return reply
        last = f"exit {code}: {err[-500:]}"
        if attempt < retries:
            time.sleep(min(300, 20 * 2 ** attempt))
    if limited:
        raise ProposerUsageLimit(f"the proposer refused for its usage limit ({last})")
    raise RuntimeError(f"proposer command failed ({last})")


def _save_image(data: bytes, media_type: str = "image/png") -> str:
    ext = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}.get(media_type, ".png")
    path = _scratch() / (hashlib.sha256(data).hexdigest()[:20] + ext)
    if not path.exists():
        path.write_bytes(data)
    return str(path)


def _image_ref(*, data: str | None = None, url: str | None = None, path=None, media_type: str = "image/png") -> str:
    if path:
        return f"[image file: {path}]"
    if url and url.startswith("data:"):
        head, b64 = url.split(",", 1)
        return f"[image file: {_save_image(base64.b64decode(b64), head[5:].split(';')[0])}]"
    if data:
        return f"[image file: {_save_image(base64.b64decode(data), media_type)}]"
    return f"[image: {url}]"


_IMAGE_NOTE = ("\n\nNote: images are given as files. Open every [image file: ...] path above and look at it "
               "before answering.")


def _flatten_chat(messages: list[dict]) -> str:
    """Chat messages with text and image_url parts as one prompt string."""
    blocks, has_image = [], False
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            text = content
        else:
            bits = []
            for part in content or []:
                if part.get("type") == "text":
                    bits.append(part.get("text", ""))
                elif part.get("type") == "image_url":
                    has_image = True
                    bits.append(_image_ref(url=(part.get("image_url") or {}).get("url")))
            text = "\n".join(bits)
        role = msg.get("role", "user")
        blocks.append(text if role == "user" and len(messages) == 1 else f"<{role}>\n{text}\n</{role}>")
    return "\n\n".join(blocks) + (_IMAGE_NOTE if has_image else "")


def reflection_callable():
    """``(prompt: str | list[dict]) -> str`` for ``gepa.optimize_anything``."""

    def call(prompt) -> str:
        return run_proposer(prompt if isinstance(prompt, str) else _flatten_chat(prompt))

    return call


class CommandEngine:
    def complete(self, request):
        from dspy.lm15 import ImagePart, Message, Response, TextPart, Usage

        blocks, has_image = [], False
        system = request.system
        if system:
            if not isinstance(system, str):
                system = "\n".join(getattr(p, "text", "") for p in system)
            blocks.append(f"<system>\n{system}\n</system>")
        for msg in request.messages:
            bits = []
            for part in msg.parts:
                if isinstance(part, TextPart):
                    bits.append(part.text)
                elif isinstance(part, ImagePart):
                    has_image = True
                    bits.append(_image_ref(data=part.data, url=part.url, path=part.path, media_type=part.media_type))
            blocks.append(f"<{msg.role}>\n" + "\n".join(bits) + f"\n</{msg.role}>")
        prompt = "\n\n".join(blocks) + (_IMAGE_NOTE if has_image else "")
        reply = run_proposer(prompt)
        return Response(id=None, model=request.model, message=Message.assistant([TextPart(reply)]),
                        finish_reason="stop", usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))


def reflection_lm():
    """Uncached, so that every call is a new proposal."""
    import dspy

    name = os.environ.get("PROPOSER_NAME", "proposer")
    return dspy.BaseLM(model=f"command/{name}", engine=CommandEngine(), cache=False, num_retries=1)
