"""Tests for colab.submit revision and remote checks."""

from pathlib import Path
import os
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from colab.submit import (
    allocate_session,
    extract_run_archive,
    local_wandb_api_key,
    parse_args,
    public_https_url,
    resolve_published_revision,
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()


class TestColabSubmit(unittest.TestCase):
    def test_public_https_url_normalizes_ssh_and_https(self) -> None:
        self.assertEqual(
            public_https_url("git@github.com:mikhail-vlasenko/so-101-rl.git"),
            "https://github.com/mikhail-vlasenko/so-101-rl.git",
        )
        self.assertEqual(
            public_https_url("ssh://git@github.com/mikhail-vlasenko/so-101-rl"),
            "https://github.com/mikhail-vlasenko/so-101-rl.git",
        )
        self.assertEqual(
            public_https_url("https://github.com/mikhail-vlasenko/so-101-rl"),
            "https://github.com/mikhail-vlasenko/so-101-rl.git",
        )
        with self.assertRaises(ValueError):
            public_https_url("/local/path/repo.git")

    def test_parse_args_forwards_hydra_overrides(self) -> None:
        args, train_args = parse_args(
            ["--gpu", "A100", "--keep", "--", "recipe=sort", "lift.updates=2"]
        )
        self.assertEqual(args.gpu, "A100")
        self.assertTrue(args.keep)
        self.assertEqual(args.exec_timeout, 0.0)
        self.assertEqual(train_args, ["recipe=sort", "lift.updates=2"])

    def test_resolve_published_revision_enforces_pushed_and_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bare = root / "origin.git"
            work = root / "work"
            bare.mkdir()
            work.mkdir()
            _git(bare, "init", "--bare")
            _git(work, "init", "-b", "main")
            _git(work, "config", "user.email", "test@example.com")
            _git(work, "config", "user.name", "Test")
            _git(work, "remote", "add", "origin", str(bare))

            (work / "file.txt").write_text("v1\n", encoding="utf-8")
            _git(work, "add", "file.txt")
            _git(work, "commit", "-m", "initial")
            _git(work, "push", "-u", "origin", "main")
            pushed_sha = _git(work, "rev-parse", "HEAD")

            # Point origin URL at a GitHub SSH remote for HTTPS normalization check.
            _git(work, "remote", "set-url", "origin", "git@github.com:owner/repo.git")

            repo_url, sha = resolve_published_revision(work, "HEAD")
            self.assertEqual(repo_url, "https://github.com/owner/repo.git")
            self.assertEqual(sha, pushed_sha)

            # Dirty tracked file must fail for HEAD.
            (work / "file.txt").write_text("v2-dirty\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "uncommitted changes"):
                resolve_published_revision(work, "HEAD")

            # Committed but unpushed commit must fail.
            _git(work, "add", "file.txt")
            _git(work, "commit", "-m", "unpushed")
            with self.assertRaisesRegex(RuntimeError, "not present on any origin"):
                resolve_published_revision(work, "HEAD")

            # Explicit --revision for an already-pushed commit still works.
            repo_url, sha = resolve_published_revision(work, pushed_sha)
            self.assertEqual(sha, pushed_sha)

    def test_local_wandb_api_key_reads_env_and_netrc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with patch.dict(os.environ, {"WANDB_API_KEY": "env-secret", "WANDB_MODE": "online"}, clear=False):
                self.assertEqual(local_wandb_api_key(), "env-secret")
            with patch.dict(os.environ, {"WANDB_API_KEY": "env-secret", "WANDB_MODE": "disabled"}, clear=False):
                self.assertIsNone(local_wandb_api_key())
            netrc_file = home / ".netrc"
            for host in ("api.wandb.ai", "api.forge.coreweave.com"):
                netrc_file.write_text(f"machine {host}\n  login user\n  password {host}-secret\n", encoding="utf-8")
                os.chmod(netrc_file, 0o600)
                with (
                    patch.dict(os.environ, {"WANDB_API_KEY": "", "WANDB_MODE": "online"}, clear=False),
                    patch("colab.submit.Path.home", return_value=home),
                ):
                    self.assertEqual(local_wandb_api_key(), f"{host}-secret")

    def test_extract_run_archive_skips_wandb_absolute_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "run_output.tar.gz"
            src = root / "run1"
            (src / "wandb" / "run-1" / "logs").mkdir(parents=True)
            (src / "train.jsonl").write_text('{"iteration": 1}\n', encoding="utf-8")
            (src / "wandb" / "run-1" / "logs" / "debug.log").symlink_to("/content/abs.log")
            with tarfile.open(archive, "w:gz") as tf:
                tf.add(src, arcname="run1")
            dest = root / "out"
            dest.mkdir()
            extract_run_archive(archive, dest)
            self.assertTrue((dest / "run1" / "train.jsonl").is_file())
            self.assertFalse((dest / "run1" / "wandb").exists())

    def test_allocate_session_retries_only_capacity_errors(self) -> None:
        responses = [
            subprocess.CompletedProcess(["colab"], 1, stdout="[colab] Backend returned HTTP 503 while allocating L4\n"),
            subprocess.CompletedProcess(["colab"], 1, stdout="[colab] Allocation refused (precondition failed).\n"),
            subprocess.CompletedProcess(["colab"], 0, stdout="[colab] Session READY.\n"),
        ]
        clock = iter([0.0, 10.0, 30.0])
        with (
            patch("colab.submit.subprocess.run", side_effect=responses) as mock_run,
            patch("colab.submit.time.sleep") as mock_sleep,
            patch("colab.submit.time.monotonic", side_effect=clock),
        ):
            allocate_session("s1", "L4", retry_wait=15.0, alloc_timeout=100.0)
            self.assertEqual(mock_run.call_count, 3)
            self.assertEqual(mock_sleep.call_count, 2)

        # Stops once the wall-clock allocation budget expires.
        expired = iter([0.0, 3001.0])
        with (
            patch("colab.submit.subprocess.run", return_value=responses[0]) as mock_run,
            patch("colab.submit.time.sleep") as mock_sleep,
            patch("colab.submit.time.monotonic", side_effect=expired),
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                allocate_session("s1", "L4", retry_wait=60.0, alloc_timeout=3000.0)
            self.assertEqual(mock_run.call_count, 1)
            self.assertEqual(mock_sleep.call_count, 0)

        non_retryable = subprocess.CompletedProcess(["colab"], 1, stdout="[colab] Auth failed\n")
        with (
            patch("colab.submit.subprocess.run", return_value=non_retryable) as mock_run,
            patch("colab.submit.time.sleep") as mock_sleep,
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                allocate_session("s1", "L4", retry_wait=15.0, alloc_timeout=3000.0)
            self.assertEqual(mock_run.call_count, 1)
            self.assertEqual(mock_sleep.call_count, 0)


if __name__ == "__main__":
    unittest.main()
