"""Panel workflows with synthetic artifacts, fake cameras and no CUDA or serial I/O."""

import json
import os
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from panel import camera_service, policies, registry
from panel.app import create_app
from panel.registry import Resource, build_command, get_spec
from panel.runner import ResourceBusyError, Runner


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "outputs/policies"
    root.mkdir(parents=True)
    monkeypatch.setattr(policies, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(policies, "ROOT", root)
    return root


@pytest.fixture
def policy(project):
    folder = project / "aligned"
    folder.mkdir()
    (folder / "config.yaml").write_text(
        "size: 32\nalignment: true\nstart: workspace\neval_seed: 23\nworlds: 512\nhorizon: 48\n")
    for name in ("step11.pt", "step2.pt", "final.pt", "initial.pt", "stepjunk.pt"):
        (folder / name).touch()
    (folder / "train.jsonl").write_text(
        '{"seconds":3,"steps":120,"metrics":{"success":0.1}}\n{"seconds":')
    dest = folder / "eval3"
    dest.mkdir()
    (dest / "metrics.json").write_text(json.dumps({
        "checkpoint": "step2.pt", "history": [{"success": .88, "final": .73}],
        "shift_m": .01, "shift_tick": 3,
    }))
    return folder


@pytest.fixture
def client():
    with TestClient(create_app()) as client:
        yield client


def test_empty_library_and_tools(project, client):
    response = client.get("/")
    assert "No policies yet" in response.text
    assert "New training run" in response.text
    assert "lift.curriculum.threshold" in response.text
    assert "lift.curriculum.easy_start_updates" in response.text
    assert "lift.total_steps" in response.text
    for url in ("/runs", "/page/real", "/page/train", "/page/sim", "/camera", "/page/sysid"):
        assert client.get(url).status_code == 200
    assert "Read joint positions" in client.get("/page/real").text


def test_dynamics_controls(policy, client):
    html = client.get("/").text
    assert 'name="lift.dynamics.scale"' in html and "lift.drive_fit" not in html
    spec = get_spec("train")
    values = {"run": "outputs/policies/new", "lift.dynamics.scale": "1"}
    policies.check_launch(spec, values)
    assert build_command(spec, values)[-1] == "lift.dynamics.scale=1"
    with pytest.raises(ValueError, match="Dynamics scale"):
        policies.check_launch(spec, {**values, "lift.dynamics.scale": "2"})
    with pytest.raises(ValueError, match="unknown form fields"):
        build_command(spec, {**values, "lift.drive_fit": "other.json"})


def test_checkpoints_match_results_and_partial_training_log(policy, client):
    assert policies.library()[0]["files"] == ["final.pt", "step11.pt", "step2.pt", "initial.pt"]
    assert policies.training(policy)["success"] == .1
    assert "No evaluation for final.pt" in client.get("/").text
    response = client.get("/?policy=aligned&checkpoint=step2.pt")
    assert "88.0%" in response.text and "Held-out results" in response.text
    assert client.get("/?policy=aligned&checkpoint=missing").status_code == 404
    assert client.get("/?policy=aligned&checkpoint=final.pt&evaluation=eval3").status_code == 404


def test_original_format_and_bad_artifacts(policy, client):
    (policy / "eval3/metrics.json").write_text('{"history":[{"success":0.55}]}')
    assert "55.0%" in client.get("/").text
    (policy / "eval3/metrics.json").write_text('{"history":')
    assert "Incomplete metrics.json" in client.get("/").text
    (policy / "config.yaml").write_text("size: [")
    assert "Cannot read training artifacts" in client.get("/").text


def test_replay_preserves_rgb_trial_and_time(policy, client):
    for i, name in enumerate(policies.CONDITIONS):
        rgb = np.zeros((3, 2, 4, 4, 3), dtype=np.uint8)
        rgb[2, 1, :, :, i] = 255
        np.savez(policy / "eval3" / f"{name}.npz", rows=[0, 2], rgb=rgb,
                 success=[False, False, i == 1])
    response = client.get("/wrist/aligned/eval3/rgb/1")
    assert response.headers["X-Trial"] == "2"
    assert json.loads(response.headers["X-Outcomes"]) == [False, True, False]
    frame = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert frame.shape == (12, 12, 3)
    np.testing.assert_array_equal(frame[-1, ::4, ::-1], 255 * np.eye(3))
    assert client.get("/wrist/aligned/eval3/rgb/2").status_code == 404
    (policy / "eval3/live.npz").write_bytes(b"partial")
    assert client.get("/wrist/aligned/eval3/rgb/0").status_code == 409


def test_media_allowlist_and_symlinks(policy, client):
    base = "/wrist/aligned/eval3/"
    assert client.get(base + "metrics.json").status_code == 200
    assert client.get(base + "config.yaml").status_code == 404
    (policy / "eval3/rollouts.mp4").symlink_to(policy / "config.yaml")
    assert client.get(base + "rollouts.mp4").status_code == 404
    (policy / "eval4").symlink_to(policy / "eval3")
    assert client.get("/wrist/aligned/eval4/metrics.json").status_code == 404


@pytest.mark.parametrize("run", ["outputs/policies/aligned", "outputs/policies/../x", "/tmp/other", ""])
def test_wrist_destination_must_be_fresh_and_local(policy, client, run):
    response = client.post("/api/run/train", json={"values": {"run": run}})
    assert response.status_code == 400
    assert not client.app.state.runner.runs()


def test_refinement_contract(policy, monkeypatch):
    # Exercise the newer checkout interface even on the first wrist32 commit.
    monkeypatch.setattr(policies, "REFINEMENT", True)
    specs = {spec.id: spec for spec in registry._project_scripts(refinement=True)}
    for name in ("train", "refine"):
        spec = specs[name]
        values = {"init": "outputs/policies/aligned/step2.pt", "dr": "1", "latency": "false",
                  "run": "outputs/policies/new", "lift.alignment": "true", "lift.size": "32"}
        policies.check_launch(spec, values)
        assert build_command(spec, values) == [
            "-m", "src." + name, "--run", "outputs/policies/new",
            "--init", values["init"], "--dr", "1", "--latency", "false",
            "lift.alignment=true", "lift.size=32"]
        with pytest.raises(ValueError, match="existing policy checkpoint"):
            policies.check_launch(spec, dict(values, init="outputs/policies/aligned/unknown.pt"))
    values = {"run": "outputs/policies/aligned", "checkpoint": "step2.pt",
              "lift": "recovery", "lift.eval_seed": "7"}
    policies.check_launch(specs["eval"], values)
    assert build_command(specs["eval"], values)[2:] == [
        "--run", values["run"], "--checkpoint", "step2.pt", "--lift", "recovery", "lift.eval_seed=7"]


def test_no_hardware_without_explicit_review(client, monkeypatch):
    runner = client.app.state.runner
    monkeypatch.setattr(runner, "start", lambda *args, **kwargs: pytest.fail("unexpected launch"))
    values = {"execute": "on", "model": "latest"}
    assert client.post("/api/run/rollout_lift", json={"values": values}).status_code == 409
    assert client.post("/api/run/shake_probe", json={"values": {}}).status_code == 409
    body = {"values": {"model": "wrist.pt"}, "confirm_hardware": True}
    assert client.post("/api/run/rollout_lift", json=body).status_code == 400
    assert client.post("/api/settings", json={"field": "execute", "value": True}).status_code == 400
    old = SimpleNamespace(spec=get_spec("rollout_lift"), values=values,
                          running=False, returncode=0, stream_port=None)
    monkeypatch.setattr(runner, "get", lambda run_id: old)
    assert client.post("/api/restart/old").status_code == 409


class FakeCamera:
    def __init__(self):
        self.open = True
        self.failed = False

    def isOpened(self):
        return self.open

    def set(self, key, value):
        assert key == cv2.CAP_PROP_BUFFERSIZE

    def read(self):
        time.sleep(.005)
        frame = np.zeros((8, 16, 3), dtype=np.uint8)
        frame[:, 4:12] = 255
        return not self.failed, frame

    def release(self):
        self.open = False


def test_single_usb_preview_crop_and_release(monkeypatch):
    runner = Runner()
    camera = camera_service.CameraService(runner)
    cap = FakeCamera()
    monkeypatch.setattr(cv2, "VideoCapture", lambda device, backend: cap)
    camera.start_wrist(4, 3)
    try:
        assert set(camera.boxes) == {"wrist", "crop"}
        jpeg, _ = camera.boxes["crop"].wait_newer(0, timeout=1)
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert frame.shape == (3, 3, 3) and frame.min() > 250
        with pytest.raises(ResourceBusyError):
            runner.claim_external("other", {Resource.CAMERA})
    finally:
        camera.stop()
    assert not cap.open and not runner.held_resources()


def test_camera_failure_releases_claim(monkeypatch, client):
    cap = FakeCamera()
    monkeypatch.setattr(cv2, "VideoCapture", lambda device, backend: cap)
    cap.open = False
    assert client.post("/api/camera/wrist", json={"device": 4}).status_code == 503
    assert not client.app.state.runner.held_resources()
    cap.open = True
    cap.failed = True
    assert client.post("/api/camera/wrist", json={"device": 4}).status_code == 200
    deadline = time.monotonic() + 2
    while client.app.state.runner.held_resources() and time.monotonic() < deadline:
        time.sleep(.01)
    status = client.get("/api/status").json()
    assert not status["holders"] and not status["camera_streaming"]
    assert "read failed" in status["camera_error"]
    assert not cap.open


def test_validation_and_chart_are_independent_of_held_out_scores(policy, client):
    (policy / "recovery_validation.json").write_text(json.dumps({
        "final.pt": {"success": .5, "final": .43, "first": .16, "drop": .04, "floor": .57}
    }))
    response = client.get("/")
    assert "Recovery validation" in response.text and "50.0%" in response.text
    assert "Held-out results" not in response.text
    assert "10.0%" in client.get("/wrist/aligned/progress").text
    (policy / "train.jsonl").write_text('{"seconds":8,"steps":240,"success":0.65,"sps":30}\n')
    updated = client.get("/wrist/aligned/progress").text
    assert "65.0%" in updated and "30 steps/s" in updated


def test_failed_stereo_setup_releases_first_device_and_claim(monkeypatch):
    runner = Runner()
    camera = camera_service.CameraService(runner)
    cap = FakeCamera()

    def open_rig(name, exposure, gain):
        if name == camera_service.CAMERA_NAMES[1]:
            raise RuntimeError("Missing second camera")
        return cap, np.eye(3), np.zeros(5)

    monkeypatch.setattr(camera_service, "open_rig_camera", open_rig)
    monkeypatch.setattr(camera_service, "rig_device_index", lambda name: 0)
    with pytest.raises(RuntimeError, match="Missing second camera"):
        camera.start("aruco", 100, 0)
    assert not runner.held_resources() and not cap.open


def test_wrist_preview_can_remain_open_during_explicit_fk_rollout():
    spec = get_spec("rollout_lift")
    assert spec.resources_for({"marker-source": "fk"}) == (Resource.SERIAL,)
    assert Resource.CAMERA in spec.resources_for({"marker-source": "camera"})
    assert Resource.CAMERA in spec.resources_for({})


def test_existing_policy_remains_available_after_migration(policy, client):
    old = policy.parent.with_name("wrist") / policy.name
    old.parent.mkdir()
    policy.rename(old)
    html = client.get("/").text
    assert 'value="outputs/wrist/aligned/final.pt"' in html
    assert 'data-root="outputs/policies"' in html
    policies.check_launch(get_spec("eval"), {"run": "outputs/wrist/aligned", "checkpoint": "final.pt"})
    policies.check_launch(get_spec("train"), {"run": "outputs/policies/new",
                                             "init": "outputs/wrist/aligned/final.pt"})
    with pytest.raises(ValueError):
        policies.check_launch(get_spec("train"), {"run": "outputs/policies/aligned"})
    assert client.get("/wrist/aligned/progress").status_code == 200


def test_pre_migration_project_uses_its_own_commands(monkeypatch):
    monkeypatch.setattr(registry, "OLD_PROJECT", True)
    specs = {s.id: s for s in registry._project_scripts(True)}
    assert build_command(specs["train"], {"run": "example", "lift.seed": "7"}) == [
        "-m", "research.train_wrist", "--run", "example", "wrist.seed=7"]
    assert specs["bps_train"].module == "src.train"


def test_fitted_recipes_and_paired_audit(policy, client):
    dest = policy/"eval_unassisted"
    dest.mkdir()
    (dest/"metrics.json").write_text(json.dumps(dict(
        worlds=512, seed=10, eval_seed=23, episode_ticks=150,
        mean=dict(ten=334, table=174, recovered=33, retry=88),
        nominal=dict(ten=445), reference_mean=dict(ten=188))))
    html = client.get("/?policy=aligned&checkpoint=final.pt&evaluation=eval_unassisted").text
    assert "Policy audit" in html and "Seed 23" in html
    assert "65.2%" in html and "36.7%" in html and "33 / 88" in html
    assert 'value="staged_drive"' in html and 'value="continue_drive"' in html
    spec = get_spec("train")
    values = {"recipe": "continue_drive", "run": "outputs/policies/new", "lift.parent_job": "12"}
    with pytest.raises(ValueError, match="segmentation.pt"):
        policies.check_launch(spec, values)
    parent = policy.parent/"snellius-12"
    parent.mkdir()
    (parent/"final.pt").touch()
    (parent/"segmentation.pt").touch()
    policies.check_launch(spec, values)
    assert build_command(spec, values)[-2:] == ["lift.parent_job=12", "+recipe=continue_drive"]
    with pytest.raises(ValueError, match="continuation recipe"):
        policies.check_launch(spec, {**values, "recipe": "staged_drive"})


def test_transformer_recipe_and_nominal_deadline(policy, client):
    (policy/"config.yaml").write_text(
        "transformer: true\nsize: 64\ninput_mode: area2\nepisode_ticks: 150\n"
        "start: workspace\nalignment: true\ncurriculum:\n  enabled: true\n")
    path = policy/"eval3/metrics.json"
    metrics = json.loads(path.read_text())
    metrics["nominal"] = True
    metrics["history"][0]["by_deadline"] = .83
    path.write_text(json.dumps(metrics))
    html = client.get("/?policy=aligned&checkpoint=step2.pt").text
    assert "Transformer · 32 × 32 RGB" in html
    assert 'name="recipe" value="transformer"' in html
    assert 'name="nominal"' in html and "nominal workspace" in html
    assert "By training deadline (150 ticks)" in html and "83.0%" in html
    assert 'value="transformer">Staged lift' in html
    train = get_spec("train")
    values = {"recipe": "transformer", "run": "outputs/policies/new"}
    assert build_command(train, values)[-1] == "+recipe=transformer"
    with pytest.raises(ValueError, match="workspace starts"):
        policies.check_launch(train, {**values, "lift.start": "close"})
    assert build_command(get_spec("eval"), {"nominal": "true", "lift.eval_seed": "7"})[-2:] == [
        "--nominal", "lift.eval_seed=7"]


def test_drawer_recipe_and_live_only_replay(policy, client):
    (policy/"config.yaml").write_text(
        "drawer:\n  enabled: true\ngru: true\nsize: 64\ninput_mode: area2\nepisode_ticks: 300\n"
        "start: workspace\nalignment: true\ncurriculum:\n  enabled: false\n")
    dest = policy/"eval_drawer_final_7_dr0_lift_policy"
    dest.mkdir()
    score = dict(success=.1, final=.05, drawer_open=.4, handle_touch=.5, drawer_peak_mm=65)
    (dest/"metrics.json").write_text(json.dumps({"history": [score], "checkpoint": "final.pt"}))
    np.savez(dest/"live.npz", rows=[0], rgb=np.zeros((3, 1, 4, 4, 3), dtype=np.uint8), success=[False])
    html = client.get("/?policy=aligned").text
    assert 'name="recipe" value="drawer"' in html
    assert "Drawer opened" in html and "40.0%" in html
    assert "Drawer · live" in html and "Shift · live" not in html
    assert "Render video" in html
    response = client.get(f"/wrist/aligned/{dest.name}/rgb/0")
    assert json.loads(response.headers["X-Outcomes"]) == [False]
    values = {"recipe": "drawer", "run": "outputs/policies/new"}
    assert build_command(get_spec("train"), values)[-1] == "+recipe=drawer"


def test_library_newest_training_first_even_with_older_selection(policy, client):
    legacy = policy.parent.with_name("wrist") / "previous"
    legacy.mkdir(parents=True)
    (legacy / "config.yaml").write_text("size: 32\n")
    (legacy / "selection.json").write_text("{}")
    (legacy / "final.pt").touch()
    for folder in (policy, legacy):
        for path in folder.iterdir():
            os.utime(path, (100, 100))
    os.utime(policy / "step11.pt", (200, 200))
    (legacy / "eval99").mkdir()
    page = client.get("/")
    assert page.context["current"]["name"] == "aligned"
    assert [item["modified"] for item in page.context["policies"]] == [200, 100]
    assert "Newest first" in page.text and "Selected" in page.text
    (legacy / "train.jsonl").write_text('{"iteration":')
    assert client.get("/").context["current"]["name"] == "previous"
    assert client.get("/?policy=aligned").context["current"]["name"] == "aligned"


def test_policy_aliases_survive_restart_without_changing_artifacts(policy, client):
    url = "/api/policies/aligned/aliases"
    before = {p: p.stat().st_mtime_ns for p in (policy, *policy.rglob("*"))}
    response = client.post(url, json={"aliases": "  Stable grip , ,stable GRIP, <demo> "})
    assert response.json() == {"aliases": ["Stable grip", "<demo>"]}
    with TestClient(create_app()) as restored:
        page = restored.get("/?policy=aligned&checkpoint=step2.pt")
        assert "Stable grip · &lt;demo&gt;" in page.text
        assert "<demo>" not in page.text
        assert 'value="outputs/policies/aligned/step2.pt"' in page.text
        assert 'href="/?policy=aligned"' in page.text
        assert restored.post(url, json={"aliases": "Better grip"}).is_success
        assert client.get("/").context["current"]["aliases"] == ["Better grip"]
        assert restored.post(url, json={"aliases": ""}).json() == {"aliases": []}
        assert not client.get("/").context["current"]["aliases"]
    assert {p: p.stat().st_mtime_ns for p in (policy, *policy.rglob("*"))} == before


def test_aliases_are_local_to_the_exact_policy_folder(policy, client):
    def save(name):
        return client.post(f"/api/policies/{name}/aliases", json={"aliases": "Legacy"})

    old = policy.parent.with_name("wrist") / policy.name
    old.parent.mkdir()
    policy.rename(old)
    assert save("aligned").is_success
    assert client.get("/").context["current"]["aliases"] == ["Legacy"]
    assert save("missing").status_code == 404
    (policy.parent / "link").symlink_to(old)
    assert save("link").status_code == 404
    policy.mkdir()
    (policy / "config.yaml").write_text("size: 32\n")
    assert not client.get("/").context["current"]["aliases"]


def test_checkpoint_summary_matches_update_and_never_uses_last_for_missing_step(policy, client):
    (policy / "train.jsonl").write_text(
        '{"iteration":2,"seconds":5,"steps":1200,"metrics":{"success":0.42}}\n'
        '{"iteration":17,"seconds":60,"steps":8700,"success":0.94}\n{"iteration":')
    (policy / "step2.pt").write_bytes(b"not a torch archive")
    page = client.get("/?policy=aligned&checkpoint=step2.pt")
    assert page.context["progress"]["saved"]["steps"] == 1200
    assert "42.0%" in page.text and "94.0%" in page.text and "88.0%" in page.text
    assert "Update 2 · 42.0%" in client.get("/wrist/aligned/progress?checkpoint=step2.pt").text
    assert "Saved config.yaml" in page.text and "Parallel worlds" in page.text
    assert client.get("/").context["progress"]["saved"]["steps"] == 8700
    for name in ("initial.pt", "step11.pt"):
        page = client.get(f"/?policy=aligned&checkpoint={name}")
        assert page.context["progress"]["saved"] is None
        assert "Train success" not in page.text and "Checkpoint saved" in page.text


def test_machine_forms_and_metrics(policy, client):
    with (policy/"config.yaml").open("a") as out:
        out.write("machine:\n  enabled: true\ngru: true\n")
    folder = policy/"eval_machine_final_1_rule_8"
    folder.mkdir()
    score = dict(stage="rule", success=.5, machine_deposit=.64, destination_accuracy=.75)
    (folder/"metrics.json").write_text(json.dumps(dict(checkpoint="final.pt", lift="rule", history=[score])))
    html = client.get("/?policy=aligned&checkpoint=final.pt").text
    assert "Sponge machine" in html and "Accuracy when placed" in html and "75.0%" in html
    assert 'name="recipe" value="sponge_machine"' in html
    assert policies.replay_conditions(folder.name) == ("live",)
    args = build_command(get_spec("train"), dict(recipe="sponge_machine", run="demo"))
    assert "+recipe=sponge_machine" in args
    args = build_command(get_spec("eval"), {"run": "demo", "lift.machine.stage": "rule"})
    assert args[-1] == "lift.machine.stage=rule"
