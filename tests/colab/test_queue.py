"""Tests for colab.queue local FIFO worker and idle auto-stop guarantees."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from colab.queue import clear_pending, enqueue_job, parse_args, queue_root, run_worker


class TestColabQueue(unittest.TestCase):
    def test_parse_args_add_and_run(self) -> None:
        args, train_args = parse_args(
            ["add", "--gpu", "L4", "--run-name", "exp1", "--", "recipe=staged_drive", "lift.seed=7"]
        )
        self.assertEqual(args.command, "add")
        self.assertEqual(args.run_name, "exp1")
        self.assertEqual(train_args, ["recipe=staged_drive", "lift.seed=7"])

        run_args, extra = parse_args(["run", "--gpu", "A100", "--idle-minutes", "0"])
        self.assertEqual(run_args.command, "run")
        self.assertEqual(run_args.gpu, "A100")
        self.assertEqual(run_args.idle_minutes, 0.0)
        self.assertEqual(extra, [])

    def test_worker_runs_multiple_jobs_on_one_vm_and_continues_after_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_pub = ("https://github.com/owner/repo.git", "a" * 40)
            with patch("colab.queue.resolve_published_revision", return_value=fake_pub):
                enqueue_job(root, gpu="L4", revision="HEAD", run_name="job-ok-1", train_args=["a=1"])
                enqueue_job(root, gpu="L4", revision="HEAD", run_name="job-fail", train_args=["b=2"])
                enqueue_job(root, gpu="L4", revision="HEAD", run_name="job-ok-2", train_args=["c=3"])
                enqueue_job(root, gpu="A100", revision="HEAD", run_name="job-other-gpu", train_args=["d=4"])
                with self.assertRaises(FileExistsError):
                    enqueue_job(root, gpu="L4", revision="HEAD", run_name="job-ok-1", train_args=["x=1"])

            executed: list[str] = []

            def fake_run_on_session(session, **kwargs):
                executed.append(kwargs["run_name"])
                if kwargs["run_name"] == "job-fail":
                    raise subprocess.CalledProcessError(1, ["colab", "exec"])
                return root / "outputs" / "policies" / kwargs["run_name"]

            with (
                patch("colab.queue.allocate_session") as mock_alloc,
                patch("colab.queue.run_on_session", side_effect=fake_run_on_session),
                patch("colab.queue.subprocess.run") as mock_stop,
                patch("colab.queue.run_checked") as mock_usage,
            ):
                counts = run_worker(root, gpu="L4", idle_minutes=0.0)

            self.assertEqual(counts, {"done": 2, "failed": 1})
            self.assertEqual(executed, ["job-ok-1", "job-fail", "job-ok-2"])
            mock_alloc.assert_called_once()
            mock_stop.assert_called_once_with(["colab", "stop", "-s", "so101-l4-queue"], check=False)
            mock_usage.assert_called_once_with(["colab", "usage"])

            qroot = queue_root(root)
            self.assertEqual(len(list((qroot / "done").glob("*.json"))), 2)
            self.assertEqual(len(list((qroot / "failed").glob("*.json"))), 1)
            # Untouched A100 job stays pending.
            pending = list((qroot / "pending").glob("*.json"))
            self.assertEqual(len(pending), 1)
            self.assertEqual(json.loads(pending[0].read_text())["run_name"], "job-other-gpu")
            self.assertEqual(clear_pending(root), 1)

    def test_idle_window_picks_up_late_job_then_stops_after_wall_clock_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_pub = ("https://github.com/owner/repo.git", "b" * 40)
            with patch("colab.queue.resolve_published_revision", return_value=fake_pub):
                enqueue_job(root, gpu="L4", revision="HEAD", run_name="first", train_args=["a=1"])

            executed: list[str] = []
            now = [1000.0]

            def fake_time() -> float:
                return now[0]

            def fake_sleep(seconds: float) -> None:
                now[0] += seconds
                # Enqueue a second job during the first idle poll; later jump past deadline (simulating sleep).
                if len(executed) == 1:
                    with patch("colab.queue.resolve_published_revision", return_value=fake_pub):
                        enqueue_job(root, gpu="L4", revision="HEAD", run_name="arrived-warm", train_args=["b=2"])
                else:
                    now[0] += 600.0

            def fake_run(session, **kwargs):
                executed.append(kwargs["run_name"])
                return root / "outputs" / "policies" / kwargs["run_name"]

            with (
                patch("colab.queue.allocate_session") as mock_alloc,
                patch("colab.queue.run_on_session", side_effect=fake_run),
                patch("colab.queue.time.time", side_effect=fake_time),
                patch("colab.queue.time.sleep", side_effect=fake_sleep),
                patch("colab.queue.subprocess.run") as mock_stop,
                patch("colab.queue.run_checked"),
            ):
                counts = run_worker(root, gpu="L4", idle_minutes=5.0, poll_seconds=5.0)

            self.assertEqual(counts, {"done": 2, "failed": 0})
            self.assertEqual(executed, ["first", "arrived-warm"])
            mock_alloc.assert_called_once()
            mock_stop.assert_called_once_with(["colab", "stop", "-s", "so101-l4-queue"], check=False)

    def test_interrupt_still_stops_vm_and_failed_alloc_requeues_job(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_pub = ("https://github.com/owner/repo.git", "c" * 40)
            with patch("colab.queue.resolve_published_revision", return_value=fake_pub):
                enqueue_job(root, gpu="L4", revision="HEAD", run_name="j1", train_args=[])

            # Allocation failure puts job back into pending/ and never calls colab stop.
            with (
                patch("colab.queue.allocate_session", side_effect=RuntimeError("503")),
                patch("colab.queue.subprocess.run") as mock_stop,
            ):
                with self.assertRaises(RuntimeError):
                    run_worker(root, gpu="L4", idle_minutes=5.0)
            mock_stop.assert_not_called()
            self.assertEqual(len(list((queue_root(root) / "pending").glob("*.json"))), 1)

            # KeyboardInterrupt mid-run must still stop the allocated VM.
            with (
                patch("colab.queue.allocate_session"),
                patch("colab.queue.run_on_session", side_effect=KeyboardInterrupt()),
                patch("colab.queue.subprocess.run") as mock_stop,
                patch("colab.queue.run_checked"),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    run_worker(root, gpu="L4", idle_minutes=5.0)
            mock_stop.assert_called_once_with(["colab", "stop", "-s", "so101-l4-queue"], check=False)


if __name__ == "__main__":
    unittest.main()
