"""Serialized requests through the dedicated, already authenticated Doornode pane."""
import base64
import fcntl
import hashlib
import json
from pathlib import Path
import re
import secrets
import subprocess
import time
import zlib

TMUX = ["tmux", "-L", "so101-snellius"]
SESSION = "snellius"
SOURCE = Path(__file__).with_name("remote.py")
PROMPT = re.compile(r"(?:^|\n)[\w.-]+@int\d+(?:\.snellius\.surf\.nl)? [^\n]*\n❯\s*\Z")


def tmux(*args):
    proc = subprocess.run([*TMUX, *args], text=True, capture_output=True, timeout=8)
    if proc.returncode:
        raise RuntimeError(f"Check the dedicated {SESSION} session: {proc.stderr.strip()}")
    return proc.stdout


def capture(pane):
    return tmux("capture-pane", "-pJ", "-t", pane, "-S", "-800")


def find_pane():
    lines = tmux("list-panes", "-s", "-t", "=" + SESSION, "-F",
                 "#{pane_id} #{pane_current_command} #{pane_dead} #{pane_in_mode}").splitlines()
    if len(lines) != 1 or lines[0].split()[1:] != ["ssh", "0", "0"]:
        raise RuntimeError("Need one live SSH pane, outside copy mode")
    return lines[0].split()[0]


def wait(pane, pattern, seconds):
    deadline = time.monotonic() + seconds
    while True:
        match = pattern.search(capture(pane))
        if match:
            return match
        if time.monotonic() >= deadline:
            raise TimeoutError("Snellius response timed out. Inspect the pane and reconcile before retrying.")
        time.sleep(0.2)


def send(pane, line):
    if "\n" in line or len(line) > 3500:
        raise ValueError("Request too long for the gateway. Shorten the overrides.")
    wait(pane, PROMPT, 3)
    tmux("send-keys", "-t", pane, "-l", line)
    tmux("send-keys", "-t", pane, "Enter")


def decode(payload, checksum):
    data = base64.b64decode(payload, validate=True)
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError("Corrupt terminal frame")
    result = json.loads(zlib.decompress(data))
    if "error" in result:
        raise RuntimeError(result["error"])
    return result["value"]


class Gateway:
    def __init__(self, state):
        self.state = state

    def request(self, op, **fields):
        self.state.mkdir(parents=True, exist_ok=True)
        with (self.state / "pane.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            pane = find_pane()
            key = secrets.token_hex(12)
            blob = subprocess.check_output(["git", "hash-object", str(SOURCE)], text=True).strip()
            prefix = 'cd "$HOME/so-101-rl"'
            if op == "connect":
                prefix += ' && GIT_TERMINAL_PROMPT=0 git fetch --quiet --no-tags origin master'
                op = "ping"
            encoded = base64.b64encode(json.dumps(dict(op=op, **fields)).encode()).decode()
            # Run only the matching Git object, even if a different branch is checked out.
            send(pane, f'({prefix} && git cat-file -e {blob} && git cat-file blob {blob} | '
                       f'python3 -I - {key} {encoded}) || echo FAILED-"{key}"')
            pattern = re.compile(rf"SO101-{key}:([A-Za-z0-9+/=]+):([0-9a-f]{{64}}):END|FAILED-{key}")
            match = wait(pane, pattern, 110 if op in ("submit", "ping") else 55)
            if match[1] is None:
                raise RuntimeError("Check the pane and run python -m snellius connect for the published helper")
            return decode(match[1], match[2])
