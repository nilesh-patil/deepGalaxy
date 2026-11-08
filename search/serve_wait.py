"""Start a model server on a VM in the background and wait for it. A server that exits while loading, one that stays
silent too long and a VM that is gone all raise ConnectionError."""
from __future__ import annotations

import time

SERVE_DEADLINE_SECONDS = 1800   # covers loading the model
SERVE_SSH_FAILURES = 12         # failed ssh calls in a row after which the VM counts as gone


def serve_launch(command: str, log_rel: str, pid_rel: str) -> str:
    """Shell line that starts ``command`` from ``~/galaxy`` in the background, with its output in ``log_rel`` and its
    process id in ``pid_rel``."""
    return (f"cd ~/galaxy && mkdir -p $(dirname {log_rel}) && rm -f {pid_rel} && (setsid nohup {command}"
            f" > {log_rel} 2>&1 < /dev/null & echo $! > {pid_rel}); sleep 1")


def server_state_command(port: int, pid_rel: str | None) -> str:
    """Shell line that prints UP (the endpoint answers), EXITED (the server process is gone) or WAIT."""
    gone = (f"elif [ -s {pid_rel} ] && ! kill -0 $(cat {pid_rel}) 2>/dev/null; then echo EXITED; "
            if pid_rel else "")
    return (f"cd ~/galaxy; code=$(curl -s -o /dev/null -w '%{{http_code}}' http://127.0.0.1:{port}/v1/models); "
            f"if [ \"$code\" = 200 ]; then echo UP; {gone}else echo WAIT; fi")


def wait_for_server(vm, port: int, log_rel: str, pid_rel: str | None, deadline: float = SERVE_DEADLINE_SECONDS,
                    poll: float = 5.0, clock=time.monotonic, sleep=time.sleep) -> float:
    """Seconds until the server on ``port`` answers. Raises ConnectionError with the end of its log if the process has
    exited, ``deadline`` seconds have passed, or the VM could not be reached ``SERVE_SSH_FAILURES`` times in a row."""
    t0, misses = clock(), 0
    while True:
        try:
            out = vm.ssh(server_state_command(port, pid_rel), timeout=120).stdout.decode(errors="replace")
        except ConnectionError:
            out = ""
        if "UP" in out.split():
            return round(clock() - t0, 1)
        if "EXITED" in out.split():
            why = "the model server exited before it answered"
            break
        misses = 0 if "WAIT" in out.split() else misses + 1
        if misses >= SERVE_SSH_FAILURES:
            why = f"galaxy-{vm.name} not reached {misses} times in a row"
            break
        if clock() - t0 > deadline:
            why = f"no answer within {deadline:.0f} s"
            break
        sleep(poll)
    try:
        tail = vm.ssh(f"tail -n 20 ~/galaxy/{log_rel}", timeout=120).stdout.decode(errors="replace")
    except ConnectionError:
        tail = ""
    raise ConnectionError(f"no endpoint on port {port} of galaxy-{vm.name}: {why}:\n{tail}")


class BrokenModelCache(RuntimeError):
    """A zero-byte file in a VM's download cache of the model."""


def empty_cache_files_command(repo: str) -> str:
    """Shell line that prints ``EMPTY <path>`` for every zero-byte file in the VM's Hugging Face cache of the model,
    then ``CHECKED``. A cache that does not exist yet lists nothing, the model is downloaded at its first load."""
    d = "models--" + repo.replace("/", "--")
    return (f'c="${{HF_HUB_CACHE:-${{HF_HOME:-$HOME/.cache/huggingface}}/hub}}/{d}/snapshots"; '
            f'if [ -d "$c" ]; then find -L "$c" -type f -size 0 | sed "s#^$c/#EMPTY #"; fi; echo CHECKED')


def check_model_cache(vm, repo: str) -> None:
    """Raise if a file in the model's download cache is empty. This happens on a clone whose snapshot was taken while
    the file was being written."""
    out = vm.ssh(empty_cache_files_command(repo), timeout=300).stdout.decode(errors="replace")
    if "CHECKED" not in out.split():
        raise ConnectionError(f"galaxy-{vm.name}: its download cache of {repo} could not be checked")
    empty = [ln[len("EMPTY "):] for ln in out.splitlines() if ln.startswith("EMPTY ")]
    if empty:
        raise BrokenModelCache(f"galaxy-{vm.name}: zero-byte file(s) in its download cache of {repo}: "
                               f"{', '.join(empty[:10])}; the model server is not started")
