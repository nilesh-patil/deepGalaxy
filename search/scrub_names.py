"""Remove private names from texts before they are stored or sent: home folder, user name, VM names, cloud project and
zone. No heavy imports, so that the test environment can load it."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

_PROJECT: list[str] = []


def project_id() -> str:
    """The cloud project of this machine, looked up once so that it can be removed from texts."""
    if not _PROJECT:
        try:
            out = subprocess.run(["gcloud", "config", "get-value", "project"], capture_output=True, text=True, timeout=60)
            _PROJECT.append(out.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            _PROJECT.append("")
    return _PROJECT[0]


def names_out(text: str) -> str:
    text = text.replace(str(Path.home()), "~")
    text = re.sub(r"/home/[^/\s\"'\\]+", "~", text)
    text = text.replace(Path.home().name, "user")
    text = re.sub(r"galaxy-cs-trial-[a-z0-9]+\*\s*VM", "trial VM", text)
    text = re.sub(r"galaxy-cs-trial-[a-z0-9]+(?:-w(\d+))?(?![-\w])", lambda m: f"trial VM {m.group(1) or 1}", text)
    text = re.sub(r"--(?:project|zone)(?:=|\s+)\S+", "", text)
    pid = project_id()
    return text.replace(pid, "<project>") if pid else text


def for_proposer(text: str) -> str:
    """The same for error text sent to the proposer, an outside service. Every VM name becomes ``the VM``."""
    text = text.replace(str(Path.home()), "~")
    text = re.sub(r"/home/[^/\s\"'\\]+", "~", text)
    text = re.sub(r"\bgalaxy-[a-z0-9.]+(?:-[a-z0-9.]+)*", "the VM", text)
    if Path.home().name:
        text = text.replace(Path.home().name, "user")
    text = re.sub(r"--project(?:=|\s+)\S+", "", text)
    pid = project_id()
    return text.replace(pid, "<project>") if pid else text
