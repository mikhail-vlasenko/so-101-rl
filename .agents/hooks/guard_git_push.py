#!/usr/bin/env python3
"""PreToolUse hook keeping `git push` standalone and prefix-matchable.

Antigravity's `command(git push)` allow rule only matches when every command in
a call is allowed and no shell expansions or redirections disable prefix
matching. When an agent chains `git push` into a compound command (e.g.
`git add && git commit && git push`) or uses `$(...)` / `$VAR` / redirects, it
misses the static rule and stalls on an interactive permission prompt.

This hook denies non-standalone or non-prefix-matchable `git push` calls before
the permission prompt fires, returning an actionable reason so the model splits
out a plain `git push` command immediately.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from pathlib import Path

_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_WRAPPER_BINARIES = frozenset({"env", "command", "time", "nice", "nohup"})
_GIT_FLAGS_WITH_ARG = frozenset(
    {
        "-C",
        "-c",
        "--git-dir",
        "--work-tree",
        "--namespace",
        "--super-prefix",
        "--config-env",
    }
)
_VAR_EXPANSION_RE = re.compile(r"\$(?:[A-Za-z_][A-Za-z0-9_]*|[0-9?*@#!\-$]|\{)")
_BRACE_EXPANSION_RE = re.compile(r"\{[^{}\s]*(?:,|\.\.)[^{}\s]*\}")


def _read_heredoc_delimiter(command: str, start: int) -> tuple[str | None, int]:
    """Read a heredoc delimiter token starting after `<<` or `<<-`."""
    i = start
    n = len(command)
    while i < n and command[i] in (" ", "\t"):
        i += 1
    delim: list[str] = []
    in_single = False
    in_double = False
    while i < n:
        ch = command[i]
        if in_single:
            if ch == "'":
                in_single = False
            else:
                delim.append(ch)
            i += 1
            continue
        if in_double:
            if ch == "\\" and i + 1 < n:
                delim.append(command[i + 1])
                i += 2
                continue
            if ch == '"':
                in_double = False
            else:
                delim.append(ch)
            i += 1
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            delim.append(command[i + 1])
            i += 2
            continue
        if ch.isspace() or ch in (";", "|", "&", "(", ")", "<", ">"):
            break
        delim.append(ch)
        i += 1
    return ("".join(delim) if delim else None), i


def _split_top_level_segments(command: str) -> list[str]:
    """Split a shell command at top-level control operators.

    Respects single quotes, double quotes, backslash escapes, heredoc bodies,
    and `$(...)` or backtick substitutions so operators or text inside quoted
    strings, heredocs, or substitutions do not split segments.
    """
    segments: list[str] = []
    buf: list[str] = []
    pending_heredocs: list[tuple[str, bool]] = []
    in_single = False
    in_double = False
    in_backtick = False
    cmd_subst_depth = 0
    i = 0
    n = len(command)

    def flush() -> None:
        seg = "".join(buf).strip()
        if seg:
            segments.append(seg)
        buf.clear()

    def consume_heredocs(pos: int) -> int:
        while pending_heredocs and pos < n:
            delim, strip_tabs = pending_heredocs.pop(0)
            while pos < n:
                line_end = command.find("\n", pos)
                if line_end == -1:
                    line = command[pos:]
                    pos = n
                else:
                    line = command[pos:line_end]
                    pos = line_end + 1
                candidate = line.lstrip("\t") if strip_tabs else line
                if candidate == delim:
                    break
        return pos

    while i < n:
        ch = command[i]

        if in_single:
            buf.append(ch)
            if ch == "'":
                in_single = False
            i += 1
            continue

        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(command[i + 1])
            i += 2
            continue

        if in_double:
            if ch == "$" and i + 1 < n and command[i + 1] == "(":
                cmd_subst_depth += 1
                buf.append("$(")
                i += 2
                continue
            if ch == ")" and cmd_subst_depth > 0:
                cmd_subst_depth -= 1
                buf.append(ch)
                i += 1
                continue
            buf.append(ch)
            if ch == '"' and cmd_subst_depth == 0:
                in_double = False
            i += 1
            continue

        if in_backtick:
            buf.append(ch)
            if ch == "`":
                in_backtick = False
            i += 1
            continue

        if ch == "'":
            in_single = True
            buf.append(ch)
            i += 1
            continue

        if ch == '"':
            in_double = True
            buf.append(ch)
            i += 1
            continue

        if ch == "`":
            in_backtick = True
            buf.append(ch)
            i += 1
            continue

        if ch == "$" and i + 1 < n and command[i + 1] == "(":
            cmd_subst_depth += 1
            buf.append("$(")
            i += 2
            continue

        if cmd_subst_depth > 0:
            if ch == "(":
                cmd_subst_depth += 1
            elif ch == ")":
                cmd_subst_depth -= 1
            buf.append(ch)
            i += 1
            continue

        # Top-level unquoted shell comment: ignore to end of line.
        if ch == "#" and (not buf or buf[-1].isspace()):
            while i < n and command[i] != "\n":
                i += 1
            continue

        # Track heredoc delimiters (`<<EOF` / `<<-EOF`, not `<<<` here-strings).
        if command[i : i + 2] == "<<" and command[i : i + 3] != "<<<":
            strip_tabs = command[i : i + 3] == "<<-"
            op_len = 3 if strip_tabs else 2
            delim, next_i = _read_heredoc_delimiter(command, i + op_len)
            buf.append(command[i:next_i])
            if delim is not None:
                pending_heredocs.append((delim, strip_tabs))
            i = next_i
            continue

        two = command[i : i + 2]
        # Keep redirections like `2>&1`, `&>`, `>&`, `<&` inside the segment.
        if two in (">&", "<&", "&>"):
            buf.append(two)
            i += 2
            continue

        if two in ("&&", "||"):
            flush()
            i += 2
            continue

        if ch == "\n":
            flush()
            i += 1
            if pending_heredocs:
                i = consume_heredocs(i)
            continue

        if ch in (";", "|", "&", "(", ")"):
            flush()
            i += 1
            continue

        buf.append(ch)
        i += 1

    flush()
    return segments


def _has_prefix_breaking_syntax(segment: str) -> bool:
    """Return True if a segment has shell expansions or redirects that break prefix matching."""
    in_single = False
    in_double = False
    unquoted_buf: list[str] = []
    expandable_buf: list[str] = []
    i = 0
    n = len(segment)

    while i < n:
        ch = segment[i]

        if in_single:
            if ch == "'":
                in_single = False
            i += 1
            continue

        if ch == "\\" and i + 1 < n:
            i += 2
            continue

        if in_double:
            if ch == '"':
                in_double = False
            else:
                expandable_buf.append(ch)
            i += 1
            continue

        if ch == "'":
            in_single = True
            i += 1
            continue

        if ch == '"':
            in_double = True
            i += 1
            continue

        if ch in (">", "<", "`"):
            return True

        unquoted_buf.append(ch)
        expandable_buf.append(ch)
        i += 1

    expandable = "".join(expandable_buf)
    if "$(" in expandable or "`" in expandable or _VAR_EXPANSION_RE.search(expandable):
        return True

    unquoted = "".join(unquoted_buf)
    if _BRACE_EXPANSION_RE.search(unquoted):
        return True

    return False


def _tokenize(segment: str) -> list[str]:
    """Tokenize a single shell command segment."""
    try:
        return shlex.split(segment, posix=True)
    except ValueError:
        return segment.split()


def _parse_git_push(tokens: list[str]) -> tuple[bool, bool, str | None]:
    """Inspect command tokens for a `git push` invocation.

    Returns:
        (is_git_push, has_leading_prefix_or_flags, git_c_dir)
        where `has_leading_prefix_or_flags` is True when tokens do not begin
        directly with `git push`, and `git_c_dir` is the `-C` path when the
        only pre-subcommand flag is a single `-C <dir>`.
    """
    idx = 0
    n = len(tokens)
    has_leading = False

    while idx < n:
        tok = tokens[idx]
        if _ENV_ASSIGN_RE.match(tok):
            has_leading = True
            idx += 1
            continue
        base = os.path.basename(tok)
        if base in _WRAPPER_BINARIES:
            has_leading = True
            idx += 1
            while idx < n and tokens[idx].startswith("-"):
                idx += 1
            continue
        if base == "timeout":
            has_leading = True
            idx += 1
            while idx < n and tokens[idx].startswith("-"):
                idx += 1
            if idx < n:
                idx += 1  # duration argument
            continue
        break

    if idx >= n or os.path.basename(tokens[idx]) != "git":
        return False, False, None

    if tokens[idx] != "git":
        has_leading = True
    idx += 1

    git_flags: list[tuple[str, str | None]] = []
    while idx < n and tokens[idx].startswith("-"):
        flag = tokens[idx]
        if flag == "--":
            idx += 1
            break
        if flag in _GIT_FLAGS_WITH_ARG and idx + 1 < n:
            git_flags.append((flag, tokens[idx + 1]))
            idx += 2
            continue
        git_flags.append((flag, None))
        idx += 1

    if idx >= n or tokens[idx] != "push":
        return False, False, None

    only_single_c = (
        not has_leading
        and len(git_flags) == 1
        and git_flags[0][0] == "-C"
        and git_flags[0][1] is not None
    )
    git_c_dir = git_flags[0][1] if only_single_c else None
    return True, has_leading or bool(git_flags), git_c_dir


def _is_cd_to_other_dir(tokens: list[str], cwd: str | None) -> bool:
    """Return True if tokens are `cd <dir>` targeting a directory other than `cwd`."""
    if len(tokens) < 2 or tokens[0] != "cd":
        return False
    args = [t for t in tokens[1:] if t not in ("--", "-L", "-P")]
    if len(args) != 1:
        return False
    return _is_other_dir(args[0], cwd)


def _is_other_dir(target: str, cwd: str | None) -> bool:
    """Return True if `target` resolves to a different directory than `cwd`."""
    if target == ".":
        return False
    if not cwd:
        return True
    base = Path(cwd).resolve()
    resolved = (base / Path(target).expanduser()).resolve()
    return resolved != base


def evaluate_command(command: str, cwd: str | None = None) -> dict[str, str]:
    """Return a PreToolUse decision dict for a `run_command` invocation."""
    segments = _split_top_level_segments(command)
    if not segments:
        return {"decision": "allow"}

    parsed = [(seg, _tokenize(seg)) for seg in segments]
    push_entries = [
        (i, seg, _parse_git_push(toks))
        for i, (seg, toks) in enumerate(parsed)
    ]
    push_indices = [i for i, _, (is_push, _, _) in push_entries if is_push]
    if not push_indices:
        return {"decision": "allow"}

    if len(segments) > 1:
        # Allow `cd <other-dir> && git push ...` (e.g. a separate worktree) to
        # fall through so worktree pushes are not deadlocked.
        if (
            len(segments) == 2
            and push_indices == [1]
            and _is_cd_to_other_dir(parsed[0][1], cwd)
        ):
            _, seg, (_, has_prefix, _) = push_entries[1]
            if not has_prefix and not _has_prefix_breaking_syntax(seg):
                return {"decision": "allow"}

        return {
            "decision": "deny",
            "reason": (
                "Run `git push` as its own standalone command (do not chain it "
                "with other commands) so the project's `command(git push)` "
                "allow rule matches without prompting."
            ),
        }

    _, seg, (_, has_prefix, git_c_dir) = push_entries[0]
    if has_prefix:
        if git_c_dir is not None and _is_other_dir(git_c_dir, cwd):
            if not _has_prefix_breaking_syntax(seg):
                return {"decision": "allow"}
        return {
            "decision": "deny",
            "reason": (
                "Start the command directly with `git push` (no leading "
                "wrappers, environment assignments, or git flags before "
                "`push`) so the project's `command(git push)` allow rule "
                "matches without prompting."
            ),
        }

    if _has_prefix_breaking_syntax(seg):
        return {
            "decision": "deny",
            "reason": (
                "Run `git push` with literal arguments and no shell expansions "
                "(`$VAR`, `$(...)`, backticks, `{a,b}`) or redirections so the "
                "project's `command(git push)` allow rule matches without "
                "prompting."
            ),
        }

    return {"decision": "allow"}


def main() -> None:
    payload = json.load(sys.stdin)
    tool_call = payload["toolCall"]
    if tool_call["name"] != "run_command":
        print(json.dumps({"decision": "allow"}))
        return

    command = tool_call["args"]["CommandLine"]
    cwd = payload.get("cwd")
    result = evaluate_command(command, cwd=cwd)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
