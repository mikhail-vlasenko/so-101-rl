"""Exercise the public launch API and actual subprocess pipe without devices."""
from dataclasses import replace

from fastapi.testclient import TestClient
import pytest

from panel.app import create_app
from panel.registry import Resource, build_command, get_spec, validate_registry
from panel.runner import Runner
from tests.panel.test_panel_runner import wait_for

SPEC = get_spec("wrist_rollout")
LIVE = dict(run="test", live="on", prompt="open the drawer", camera="2", **{"capture-delay-ms": "35"})


def test_wrist_launch_requires_per_run_confirmation():
    validate_registry()
    assert "--live" not in build_command(SPEC, {"run": "test"})
    assert not SPEC.resources_for({})
    assert set(SPEC.resources_for(LIVE)) == {Resource.CAMERA, Resource.SERIAL}
    with pytest.raises(ValueError, match="offline"):
        build_command(SPEC, {**LIVE, "dry-run": "trace.npz"})
    with pytest.raises(ValueError):
        build_command(SPEC, {"run": "--live"})
    with TestClient(create_app()) as client:
        page = client.get("/page/real").text
        assert 'data-spec-id="wrist_rollout"' in page and 'name="live"' in page
        assert client.post("/api/run/wrist_rollout", json={"values": LIVE}).status_code == 409
        assert client.post("/api/settings", json={"field": "live", "value": True}).status_code == 400
        assert not client.app.state.runner.runs()


def test_wrist_prompt_pipe_resource_isolation_and_restart():
    class DummyRunner(Runner):
        def start(self, spec, values, stream):
            return super().start(replace(spec, module="tests.panel.dummy_panel_script"), values, stream)

    runner = DummyRunner()
    with TestClient(create_app(runner)) as client:
        response = client.post("/api/run/wrist_rollout", json={"values": {"run": "test"}})
        dry = runner.get(response.json()["run_id"])
        assert not runner.held_resources() and dry.proc.stdin is None
        assert client.post("/api/prompt/"+dry.run_id, json={
            "text": "open the drawer", "confirm_hardware": True}).status_code == 409
        response = client.post("/api/run/wrist_rollout", json={"values": LIVE, "confirm_hardware": True})
        run = runner.get(response.json()["run_id"])
        wait_for(lambda: "READY" in run.lines)
        assert set(runner.held_resources()) == {Resource.CAMERA, Resource.SERIAL}
        page = client.get("/run/"+run.run_id).text
        assert "p_done · advisory only" in page and 'id="wrist-switch"' in page
        url = "/api/prompt/"+run.run_id
        body = {"text": "close the drawer"}
        assert client.post(url, json=body).status_code == 409
        assert client.post(url, json={"text": "a\nb", "confirm_hardware": True}).status_code == 409
        assert client.post(url, json={**body, "confirm_hardware": True}).status_code == 200
        wait_for(lambda: "received close the drawer" in run.lines)
        runner.stop(run.run_id)
        wait_for(lambda: not run.running)
        assert not runner.held_resources()
        assert client.post("/api/restart/"+run.run_id).status_code == 409
