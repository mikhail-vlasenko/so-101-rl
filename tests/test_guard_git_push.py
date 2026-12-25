"""Tests for `.agents/hooks/guard_git_push.py` and `.agents/hooks.json`."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENTS_DIR = REPO_ROOT / ".agents"
HOOKS_JSON = AGENTS_DIR / "hooks.json"
HOOK_SCRIPT = AGENTS_DIR / "hooks" / "guard_git_push.py"


def _load_hook_module():
    spec = importlib.util.spec_from_file_location("guard_git_push", HOOK_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = _load_hook_module()


def test_hooks_json_config_valid_and_runnable() -> None:
    config = json.loads(HOOKS_JSON.read_text(encoding="utf-8"))
    hook_entry = config["standalone-git-push"]["PreToolUse"][0]
    assert hook_entry["matcher"] == "run_command"
    handler = hook_entry["hooks"][0]
    assert handler["type"] == "command"

    # Run the exact configured command with cwd=.agents/ just like Antigravity.
    payload = {
        "toolCall": {
            "id": "toolu_test",
            "name": "run_command",
            "args": {"CommandLine": "git commit -m 'msg' && git push origin master"},
        },
        "cwd": str(REPO_ROOT),
    }
    proc = subprocess.run(
        handler["command"],
        shell=True,
        cwd=AGENTS_DIR,
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["decision"] == "deny"
    assert "standalone" in out["reason"].lower()


@pytest.mark.parametrize(
    "command",
    [
        "git push",
        "git push origin master",
        "git push -u origin codex/feature-branch",
        "git push --tags",
        "git push origin 'refs/heads/master'",
        "git status && git diff",
        "git commit -m 'allow git push in hooks'",
        "grep 'git push' .agents/hooks.json",
        "git commit -m \"$(cat <<'EOF'\nfeat: guard git push\nEOF\n)\"",
        "cat <<'EOF' > notes.md\ngit push\nEOF",
    ],
)
def test_allows_standalone_push_and_non_push_commands(command: str) -> None:
    result = guard.evaluate_command(command, cwd=str(REPO_ROOT))
    assert result == {"decision": "allow"}


@pytest.mark.parametrize(
    "command",
    [
        "git add -A && git commit -m 'update' && git push",
        "git commit -m 'update' && git push origin master",
        "git push && python -m snellius status",
        "git status; git push origin master",
        "git push origin master\ngit status",
        "git push origin master | tee push.log",
        f"cd {REPO_ROOT} && git push origin master",
        "cd . && git push",
        "git commit -m \"$(cat <<'EOF'\nmsg\nEOF\n)\" && git push",
    ],
)
def test_denies_chained_git_push(command: str) -> None:
    result = guard.evaluate_command(command, cwd=str(REPO_ROOT))
    assert result["decision"] == "deny"
    assert "reason" in result


@pytest.mark.parametrize(
    "command",
    [
        "git -C . push origin master",
        f"git -C {REPO_ROOT} push origin master",
        "git -c credential.helper=store push origin master",
        "GIT_TRACE=1 git push origin master",
        "env git push origin master",
        "timeout 30 git push origin master",
    ],
)
def test_denies_non_prefix_git_push(command: str) -> None:
    result = guard.evaluate_command(command, cwd=str(REPO_ROOT))
    assert result["decision"] == "deny"
    assert "reason" in result


@pytest.mark.parametrize(
    "command",
    [
        "git push origin $(git branch --show-current)",
        "git push origin `git branch --show-current`",
        "git push origin $BRANCH",
        'git push origin "${BRANCH}"',
        "git push origin master > /tmp/push.log",
        "git push origin master 2>&1",
        "git push origin {main,dev}",
    ],
)
def test_denies_prefix_breaking_syntax_in_git_push(command: str) -> None:
    result = guard.evaluate_command(command, cwd=str(REPO_ROOT))
    assert result["decision"] == "deny"
    assert "reason" in result


@pytest.mark.parametrize(
    "command",
    [
        "cd .worktrees/lift-audit && git push -u origin codex/lift-audit",
        "git -C .worktrees/lift-audit push -u origin codex/lift-audit",
    ],
)
def test_does_not_deadlock_separate_worktree_push(command: str) -> None:
    result = guard.evaluate_command(command, cwd=str(REPO_ROOT))
    assert result == {"decision": "allow"}


def test_non_run_command_tool_is_allowed_via_cli() -> None:
    payload = {
        "toolCall": {
            "id": "toolu_other",
            "name": "read_file",
            "args": {"Path": "/tmp/file"},
        }
    }
    proc = subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(proc.stdout) == {"decision": "allow"}
