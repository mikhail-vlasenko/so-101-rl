"""Type one ordinary command and read its terminal output through Doornode."""
import fcntl
import re
import subprocess
import time

TMUX = ["tmux", "-L", "so101-snellius"]
SESSION = "snellius"
PROMPT = re.compile(r"^[\w.-]+@int\d+(?:\.snellius\.surf\.nl)? [^\n]*\n❯\s*\Z", re.M)


def tmux(*args, stdin=None):
    proc = subprocess.run([*TMUX, *args], input=stdin, text=True, capture_output=True, timeout=8)
    if proc.returncode:
        raise RuntimeError(f"Check the dedicated {SESSION} session: {proc.stderr.strip()}")
    return proc.stdout


def capture(pane):
    return tmux("capture-pane", "-pJ", "-t", pane, "-S", "-800").rstrip()


def find_pane():
    lines = tmux("list-panes", "-s", "-t", "=" + SESSION, "-F",
                 "#{pane_id} #{pane_current_command} #{pane_dead} #{pane_in_mode}").splitlines()
    if len(lines) != 1 or lines[0].split()[1:] != ["ssh", "0", "0"]:
        raise RuntimeError("Need one live SSH pane, outside copy mode")
    return lines[0].split()[0]


def execute(pane, line, timeout=110):
    if not line.strip() or not line.isprintable() or len(line.encode()) > 1024:
        raise ValueError("Use one short printable command. Put scripts in Git.")
    before = capture(pane)
    prompt = PROMPT.search(before)
    if not prompt:
        raise RuntimeError("Expected an idle Snellius prompt. Inspect the pane.")
    # Paste literally, including shell quoting and tmux command separators.
    tmux("load-buffer", "-b", "snellius-command", "-", stdin=line)
    tmux("paste-buffer", "-dp", "-b", "snellius-command", "-t", pane)
    # send-keys can inherit the attached viewer's read-only flag on tmux 3.8.
    # Paste Return separately, outside bracketed paste, so the shell submits it.
    tmux("load-buffer", "-b", "snellius-enter", "-", stdin="\r")
    tmux("paste-buffer", "-d", "-b", "snellius-enter", "-t", pane)
    deadline = time.monotonic() + timeout
    echo = re.compile(re.escape(prompt[0]) + " *" + re.escape(line.rstrip()) + r" *\n")
    while time.monotonic() < deadline:
        after = capture(pane)
        end = PROMPT.search(after)
        if end and after != before:
            # Only accept a transcript starting at the prompt we actually used.
            for match in reversed(list(echo.finditer(after, 0, end.start()))):
                if before[:prompt.start()].endswith(after[:match.start()]):
                    return after[match.end():end.start()].rstrip("\n")
            raise RuntimeError("Cannot identify command in scrollback. Inspect the pane before continuing.")
        time.sleep(0.1)
    raise TimeoutError("No new prompt. Inspect the pane. The command may still be running.")


def shell(state, line):
    state.mkdir(parents=True, exist_ok=True)
    with (state / "pane.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return execute(find_pane(), line)
