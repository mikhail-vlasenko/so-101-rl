"""Runner lifecycle tests against tests/dummy_panel_script.py — no hardware.

The dummy claims Resource.SERIAL in its spec so exclusivity can be exercised
without a real bus; resource accounting never touches devices.
"""

import asyncio
import time
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from panel import registry
from panel.app import create_app
from panel.registry import ArgSpec, Resource, ScriptSpec, validate_registry
from panel.runner import ResourceBusyError, Runner

DUMMY_SPEC = ScriptSpec(
    id="dummy", title="Dummy", page="sim",
    module="tests.panel.dummy_panel_script",
    description="test stand-in",
    args=(ArgSpec("--stubborn", "flag", "Ignore SIGINT"),),
    resources=(Resource.SERIAL,),
    supports_stream=True,
)


def wait_for(predicate, timeout=10.0, what="condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.fixture
def runner(tmp_path):
    r = Runner(log_dir=tmp_path / "panel_logs", stream_ports=range(28801, 28803),
               stop_grace_s=1.0)
    yield r
    r.shutdown()
    for run in r.runs():
        wait_for(lambda: not run.running, what=f"{run.run_id} to die")


def test_dummy_spec_is_valid():
    validate_registry((DUMMY_SPEC,))


def test_sigint_path_clean_exit(runner):
    run = runner.start(DUMMY_SPEC, {}, stream=False)
    wait_for(lambda: run.total_lines >= 3, what="output lines")
    lines, _ = run.lines_since(0)
    assert lines[0].startswith("$ ")          # command echo
    assert "READY" in lines

    runner.stop(run.run_id)
    wait_for(lambda: not run.running, what="clean exit")
    assert run.returncode == 0
    lines, _ = run.lines_since(0)
    assert "CLEAN EXIT" in lines
    assert run.log_path.read_text().count("CLEAN EXIT") == 1


def test_sigkill_after_grace(runner):
    run = runner.start(DUMMY_SPEC, {"stubborn": "on"}, stream=False)
    wait_for(lambda: run.total_lines >= 2, what="output lines")

    t0 = time.monotonic()
    runner.stop(run.run_id)
    wait_for(lambda: not run.running, what="SIGKILL")
    assert time.monotonic() - t0 >= 1.0       # grace was honored
    assert run.returncode == -9
    lines, _ = run.lines_since(0)
    assert any("SIGKILL" in l for l in lines)


def test_resource_conflict_names_holder(runner):
    first = runner.start(DUMMY_SPEC, {}, stream=False)
    wait_for(lambda: first.total_lines >= 2, what="first run up")

    with pytest.raises(ResourceBusyError, match="serial is in use by run"):
        runner.start(DUMMY_SPEC, {}, stream=False)

    runner.stop(first.run_id)
    wait_for(lambda: not first.running, what="first run exit")
    second = runner.start(DUMMY_SPEC, {}, stream=False)
    assert second.running
    runner.stop(second.run_id)


def test_external_holder_blocks_and_releases(runner):
    runner.claim_external("camera page stream", {Resource.SERIAL})
    with pytest.raises(ResourceBusyError, match="camera page stream"):
        runner.start(DUMMY_SPEC, {}, stream=False)
    with pytest.raises(ResourceBusyError):
        runner.claim_external("second claimant", {Resource.SERIAL})
    runner.release_external("camera page stream")
    run = runner.start(DUMMY_SPEC, {}, stream=False)
    assert run.running
    runner.stop(run.run_id)


def test_stream_port_allocation_and_exhaustion(tmp_path):
    spec_free = ScriptSpec(
        id="dummy_free", title="Dummy (no hardware)", page="sim",
        module="tests.panel.dummy_panel_script",
        description="test stand-in", supports_stream=True)
    runner = Runner(log_dir=tmp_path / "panel_logs",
                    stream_ports=range(28801, 28803), stop_grace_s=1.0)
    try:
        a = runner.start(spec_free, {}, stream=True)
        b = runner.start(spec_free, {}, stream=True)
        assert (a.stream_port, b.stream_port) == (28801, 28802)
        assert "--stream-port" in a.argv and "28801" in a.argv
        with pytest.raises(ResourceBusyError, match="no free stream ports"):
            runner.start(spec_free, {}, stream=True)
        runner.stop(a.run_id)
        wait_for(lambda: not a.running, what="port release")
        c = runner.start(spec_free, {}, stream=True)
        assert c.stream_port == 28801
    finally:
        runner.shutdown()
        for run in runner.runs():
            wait_for(lambda: not run.running, what="shutdown")


def test_restart_endpoint_relaunches_with_original_values(runner):
    async def exercise_api():
        transport = httpx.ASGITransport(app=create_app(runner))
        async with httpx.AsyncClient(transport=transport,
                                    base_url="http://test") as client:
            assert (await client.post("/api/restart/nope")).status_code == 404

            run = runner.start(DUMMY_SPEC, {"stubborn": ""}, stream=False)
            wait_for(lambda: run.total_lines >= 2, what="run up")
            response = await client.post(f"/api/restart/{run.run_id}")
            assert response.status_code == 409

            runner.stop(run.run_id)
            wait_for(lambda: not run.running, what="exit")
            response = await client.post(f"/api/restart/{run.run_id}")
            assert response.status_code == 200
            rerun = runner.get(response.json()["run_id"])
            assert rerun.run_id != run.run_id
            assert rerun.argv == run.argv
            runner.stop(rerun.run_id)

    asyncio.run(exercise_api())


def test_wait_lines_reports_finish(runner):
    run = runner.start(DUMMY_SPEC, {}, stream=False)
    lines, idx, finished = run.wait_lines(0, timeout=10.0)
    assert lines and not finished
    runner.stop(run.run_id)
    wait_for(lambda: not run.running, what="exit")
    _, _, finished = run.wait_lines(idx, timeout=10.0)
    assert finished


def test_run_link_logs_and_review_survive_panel_restart(tmp_path, monkeypatch):
    spec = replace(DUMMY_SPEC, page="real", args=(ArgSpec("--label", "str", "Label"),))
    monkeypatch.setattr(registry, "SCRIPTS", (*registry.SCRIPTS, spec))
    values = {"label": "two words"}
    first = Runner(log_dir=tmp_path, stream_ports=range(28801, 28802))
    with TestClient(create_app(first)) as client:
        run = first.start(spec, values, stream=True)
        wait_for(lambda: "READY" in run.lines_since(0)[0])
        url = f"/run/{run.run_id}"
        assert client.get(url).status_code == 200
        assert client.get(url).status_code == 200
    # App shutdown must finish the log and save the exit before returning.
    assert run.returncode == 0
    original = run.log_path.read_bytes()

    second = Runner(log_dir=tmp_path, stream_ports=range(28802, 28803))
    with TestClient(create_app(second)) as client:
        old = second.get(run.run_id)
        assert old.proc is None and old.stop_requested and not old.running
        assert old.argv == run.argv and old.values == values and old.started_at == run.started_at
        assert not second.held_resources()
        assert not client.get("/api/status?live_only=true").json()["runs"]
        summary, = client.get("/api/status").json()["runs"]
        assert summary["run_id"] == run.run_id and summary["returncode"] == 0
        assert "exit 0" in client.get(url).text
        stream = client.get(f"/api/logs/{run.run_id}").text
        assert "CLEAN EXIT" in stream and stream.endswith("event: done\ndata: 0\n\n")
        assert client.post(f"/api/restart/{run.run_id}").status_code == 409
        response = client.post(f"/api/restart/{run.run_id}", json={"confirm_hardware": True})
        new = second.get(response.json()["run_id"])
        assert new.run_id == "dummy-2" and new.stream_port == 28802
        assert new.values == values and "two words" in new.argv
        assert run.log_path.read_bytes() == original
        assert [r.run_id for r in second.runs()] == [new.run_id, run.run_id]


def test_import_old_logs_read_only_and_reserve_suffixes(tmp_path):
    log = tmp_path / "eval-42.log"
    log.write_text("$ python -m src.eval env=lift\nold output\npanel: process exited with code -9\n")
    (tmp_path / "retired-42.log").write_text("$ python -m gone\nincomplete\n")
    (tmp_path / "server.log").write_text("server")
    (tmp_path / "unrelated-1.log").write_text("unrelated log")
    (tmp_path / "link-3.log").symlink_to(log)
    for _ in range(2):
        runner = Runner(log_dir=tmp_path)
        with TestClient(create_app(runner)) as client:
            assert {r.run_id for r in runner.runs()} == {"eval-42", "retired-42"}
            assert "exit -9" in client.get("/run/eval-42").text
            assert client.post("/api/restart/eval-42").status_code == 409
            assert "old output" in client.get("/api/logs/eval-42").text
            assert "exit unknown" in client.get("/run/retired-42").text
            assert client.get("/api/logs/retired-42").text.endswith("event: done\ndata: null\n\n")
            assert client.get("/run/no-such-run").status_code == 404
    try:
        assert runner.start(DUMMY_SPEC, {}, stream=False).run_id == "dummy-43"
    finally:
        runner.shutdown()


def test_unfinished_record_is_not_a_live_process(runner, monkeypatch):
    monkeypatch.setattr(registry, "SCRIPTS", (*registry.SCRIPTS, DUMMY_SPEC))
    run = runner.start(DUMMY_SPEC, {}, stream=True)
    wait_for(lambda: "READY" in run.lines_since(0)[0])
    restored = Runner(log_dir=run.log_path.parent)
    with TestClient(create_app(restored)) as client:
        assert not restored.held_resources()
        assert not restored.stop(run.run_id).running
        assert "exit unknown" in client.get(f"/run/{run.run_id}").text
        assert client.post(f"/api/restart/{run.run_id}").status_code == 409
        assert client.get(f"/api/logs/{run.run_id}").text.endswith("event: done\ndata: null\n\n")
    assert run.proc.poll() is None


def test_removed_script_and_missing_log_leave_run_page_available(runner):
    run = runner.start(DUMMY_SPEC, {}, stream=False)
    runner.shutdown()
    run.log_path.unlink()
    with TestClient(create_app(Runner(log_dir=run.log_path.parent))) as client:
        assert "Read-only history" in client.get(f"/run/{run.run_id}").text
        assert "log file unavailable" in client.get(f"/api/logs/{run.run_id}").text
        assert client.post(f"/api/restart/{run.run_id}").status_code == 409


def test_policy_link_survives_restart_but_changed_module_cannot_restart(runner, monkeypatch):
    spec = replace(registry.get_spec("eval"), module=DUMMY_SPEC.module)
    scripts = tuple(spec if s.id == spec.id else s for s in registry.SCRIPTS)
    with monkeypatch.context() as patch:
        patch.setattr(registry, "SCRIPTS", scripts)
        values = {"run": "outputs/policies/example", "checkpoint": "final.pt"}
        run = runner.start(spec, values, stream=False)
        runner.shutdown()
        with TestClient(create_app(Runner(log_dir=run.log_path.parent))) as client:
            summary, = client.get("/api/status").json()["runs"]
            assert summary["policy_url"] == "/?policy=example&checkpoint=final.pt&latest=true"
            assert "View policy" in client.get(f"/run/{run.run_id}").text
    with TestClient(create_app(Runner(log_dir=run.log_path.parent))) as client:
        assert client.get(f"/run/{run.run_id}").status_code == 200
        assert client.post(f"/api/restart/{run.run_id}").status_code == 409


@pytest.mark.parametrize("form", [{"init": "old.pt"}, {"recipe": "continue_drive"}])
def test_retired_training_modes_remain_read_only(tmp_path, form):
    history = Runner(log_dir=tmp_path).history
    run_id = history.reserve(registry.get_spec("train"), ["python", "-m", "src.train"],
                             {"run": "outputs/policies/old", **form}, time.time(), None)
    history.finish(run_id, 0)
    with TestClient(create_app(Runner(log_dir=tmp_path))) as client:
        assert "Read-only history" in client.get(f"/run/{run_id}").text
        assert client.post(f"/api/restart/{run_id}").status_code == 409
