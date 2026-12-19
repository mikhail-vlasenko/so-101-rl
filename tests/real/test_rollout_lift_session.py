"""Warm lift-session lifecycle contracts without camera or arm hardware."""

from argparse import Namespace
import termios
from types import SimpleNamespace

import pytest

from real.rollout.rollout_lift import (
    EpisodeResult,
    LiftRolloutSession,
    read_prompt_command,
)
from real.tracking.sam_seg import SAMPromptNoMatchError


class FakeLoop:
    def __init__(self, execute=False):
        self.boots = 0
        self.ends = 0
        self.rests = []
        self.execute = execute

    def boot(self):
        self.boots += 1

    def end_episode(self, rest, should_stop):
        self.ends += 1
        if rest is not None and not should_stop():
            self.rests.append(rest)

    def set_execute(self, execute):
        self.execute = execute


def test_terminal_prompt_reads_without_enter_and_restores_mode(monkeypatch):
    class FakeStdin:
        @staticmethod
        def isatty():
            return True

        @staticmethod
        def fileno():
            return 7

        @staticmethod
        def read(size):
            assert size == 1
            return "e"

    restored = []
    monkeypatch.setattr("real.rollout.rollout_lift.sys.stdin", FakeStdin())
    monkeypatch.setattr(
        "real.rollout.rollout_lift.termios.tcgetattr", lambda fd: ["saved"])
    monkeypatch.setattr(
        "real.rollout.rollout_lift.tty.setcbreak", lambda fd: None)
    monkeypatch.setattr(
        "real.rollout.rollout_lift.termios.tcsetattr",
        lambda fd, when, attrs: restored.append((fd, when, attrs)),
    )

    assert read_prompt_command("command > ") == "e"
    assert restored == [(7, termios.TCSADRAIN, ["saved"])]

    restored.clear()
    monkeypatch.setattr(
        FakeStdin,
        "read",
        staticmethod(lambda size: (_ for _ in ()).throw(KeyboardInterrupt)),
    )
    with pytest.raises(KeyboardInterrupt):
        read_prompt_command("command > ")
    assert restored == [(7, termios.TCSADRAIN, ["saved"])]


def test_interrupted_episode_skips_parking():
    session = LiftRolloutSession.__new__(LiftRolloutSession)
    session.args = Namespace(interactive=True, max_steps=10)
    session.config = SimpleNamespace(rest=object())
    session.loop = FakeLoop(execute=True)
    session._reset_episode_scene = lambda: None

    result = session._run_episode({"flag": True})

    assert result.interrupted
    assert result.rows == []
    assert session.loop.boots == 1
    assert session.loop.ends == 1
    assert session.loop.rests == []


def test_completed_episode_requests_folded_rest():
    session = LiftRolloutSession.__new__(LiftRolloutSession)
    session.args = Namespace(interactive=False, max_steps=0)
    session.loop = FakeLoop(execute=True)
    session.config = SimpleNamespace(rest=object())
    session._reset_episode_scene = lambda: None

    result = session._run_episode({"flag": False})

    assert not result.interrupted
    assert session.loop.boots == 1
    assert session.loop.ends == 1
    assert len(session.loop.rests) == 1
    assert session.loop.rests[0] is session.config.rest


def test_execute_mode_toggles_at_interactive_prompt(monkeypatch):
    session = LiftRolloutSession.__new__(LiftRolloutSession)
    session.loop = FakeLoop(execute=False)
    commands = iter(("e", ""))
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    monkeypatch.setattr(
        "real.rollout.rollout_lift.signal.signal",
        lambda signal_number, handler: None)

    assert session._prompt_for_episode(0)
    assert session.loop.execute


def test_ctrl_c_exits_interactive_prompt(monkeypatch):
    session = LiftRolloutSession.__new__(LiftRolloutSession)
    session.loop = FakeLoop(execute=False)
    monkeypatch.setattr(
        "builtins.input", lambda prompt: (_ for _ in ()).throw(KeyboardInterrupt))
    monkeypatch.setattr(
        "real.rollout.rollout_lift.signal.signal",
        lambda signal_number, handler: None)

    assert not session._prompt_for_episode(0)


def test_rest_command_parks_from_execute_prompt(monkeypatch):
    session = LiftRolloutSession.__new__(LiftRolloutSession)
    session.loop = FakeLoop(execute=True)
    session.config = SimpleNamespace(rest=object())
    commands = iter(("r", KeyboardInterrupt))

    def prompt(_message):
        command = next(commands)
        if command is KeyboardInterrupt:
            raise KeyboardInterrupt
        return command

    monkeypatch.setattr("builtins.input", prompt)
    monkeypatch.setattr(
        "real.rollout.rollout_lift.install_sigint_flag",
        lambda: {"flag": False})
    monkeypatch.setattr(
        "real.rollout.rollout_lift.signal.signal",
        lambda signal_number, handler: None)

    assert not session._prompt_for_episode(0)
    assert session.loop.boots == 1
    assert session.loop.ends == 1
    assert len(session.loop.rests) == 1


def test_rest_command_does_not_move_from_dry_run_prompt(monkeypatch):
    session = LiftRolloutSession.__new__(LiftRolloutSession)
    session.loop = FakeLoop(execute=False)
    commands = iter(("r", KeyboardInterrupt))

    def prompt(_message):
        command = next(commands)
        if command is KeyboardInterrupt:
            raise KeyboardInterrupt
        return command

    monkeypatch.setattr("builtins.input", prompt)
    monkeypatch.setattr(
        "real.rollout.rollout_lift.signal.signal",
        lambda signal_number, handler: None)

    assert not session._prompt_for_episode(0)
    assert session.loop.boots == 0
    assert session.loop.ends == 0
    assert session.loop.rests == []


def test_missing_object_can_retry_without_restarting_source():
    class FakeObjectSource:
        def __init__(self):
            self.starts = 0

        def start(self):
            self.starts += 1
            if self.starts == 1:
                raise SAMPromptNoMatchError("SAM3 found no sponge")

    session = LiftRolloutSession.__new__(LiftRolloutSession)
    session.args = Namespace(interactive=True)
    session.camera_object = FakeObjectSource()
    prompts = []
    session._prompt_for_object_retry = lambda error: prompts.append(str(error)) or True

    assert session._start_object_source()
    assert session.camera_object.starts == 2
    assert prompts == ["SAM3 found no sponge"]


def test_interrupted_episode_returns_to_prompt(monkeypatch):
    session = LiftRolloutSession.__new__(LiftRolloutSession)
    session.args = Namespace(interactive=True)
    prompts = iter((True, True, False))
    results = iter((
        EpisodeResult([], interrupted=True, viewer_closed=False),
        EpisodeResult([], interrupted=False, viewer_closed=False),
    ))
    prepared = []
    paused = []
    saved = []
    session._prompt_for_episode = lambda episode: next(prompts)
    session._prepare_camera_episode = lambda: prepared.append(True)
    session._pause_camera_pipeline = lambda: paused.append(True)
    session._run_episode = lambda stopped: next(results)
    session._save_episode = lambda rows, episode: saved.append(episode)
    monkeypatch.setattr(
        "real.rollout.rollout_lift.install_sigint_flag",
        lambda: {"flag": False})
    monkeypatch.setattr(
        "real.rollout.rollout_lift.signal.signal",
        lambda signal_number, handler: None)

    session.run()

    assert len(prepared) == 2
    assert len(paused) == 2
    assert saved == [0, 1]


def test_ctrl_c_during_camera_preparation_stops_session_cleanly(monkeypatch):
    session = LiftRolloutSession.__new__(LiftRolloutSession)
    session.args = Namespace(interactive=True)
    session._prompt_for_episode = lambda episode: True
    session._prepare_camera_episode = lambda: (_ for _ in ()).throw(
        KeyboardInterrupt)
    paused = []
    session._pause_camera_pipeline = lambda: paused.append(True)
    session._run_episode = lambda stopped: pytest.fail("episode must not start")

    session.run()

    assert paused == [True]


def test_camera_pipeline_resumes_for_validation_and_pauses_at_prompt():
    calls = []

    class Markers:
        def resume(self):
            calls.append("markers resume")

        def warmup(self):
            calls.append("markers warmup")
            return 0.0

        def pause(self):
            calls.append("markers pause")

    class Object:
        def resume(self):
            calls.append("object resume")

        def prepare_episode(self):
            calls.append("object prepare")

        def pause(self):
            calls.append("object pause")

    session = LiftRolloutSession.__new__(LiftRolloutSession)
    session.camera_markers = Markers()
    session.camera_object = Object()

    session._prepare_camera_episode()
    session._pause_camera_pipeline()

    assert calls == [
        "markers resume",
        "object resume",
        "markers warmup",
        "object prepare",
        "object pause",
        "markers pause",
    ]
