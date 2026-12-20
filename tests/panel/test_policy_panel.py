"""Panel workflows with synthetic artifacts, fake cameras and no CUDA or serial I/O."""

import json
import os
import time
from html.parser import HTMLParser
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


class PolicyForm(HTMLParser):
    """Read the submitted control names and default values from one policy form."""

    def __init__(self, response, action):
        super().__init__()
        self.action = action
        self.active = False
        self.values = {}
        self.options = {}
        self.feed(response.text)

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "form":
            self.active = fields.get("data-action") == self.action
        elif self.active and tag == "input":
            self.values[fields["name"]] = fields.get("value", "")
        elif self.active and tag == "select":
            self.key = fields["name"]
            self.options[self.key] = set()
        elif self.active and tag == "option":
            self.options[self.key].add(fields["value"])
            if "selected" in fields or self.key not in self.values:
                self.values[self.key] = fields["value"]

    def handle_endtag(self, tag):
        if tag == "form":
            self.active = False


def test_empty_library_and_tools(project, client):
    response = client.get("/")
    assert not response.context["policies"]
    form = PolicyForm(response, "train")
    assert form.values["recipe"] == "staged"
    assert form.options["recipe"] == set(registry.RECIPES)
    assert {"lift.curriculum.threshold", "lift.curriculum.easy_start_updates",
            "lift.total_steps"} <= form.values.keys()
    for url in ("/runs", "/page/real", "/artifacts", "/page/sim", "/camera", "/page/sysid"):
        assert client.get(url).status_code == 200


@pytest.mark.parametrize("action", ["train", "eval"])
def test_policy_form_launch(policy, client, action, monkeypatch):
    argv = []

    def capture(spec, values, stream):
        argv.extend(build_command(spec, values))
        return SimpleNamespace(run_id="test", stream_port=None)

    monkeypatch.setattr(client.app.state.runner, "start", capture)
    page = client.get("/?policy=aligned&checkpoint=step2.pt")
    form = PolicyForm(page, action)
    if action == "train":
        form.values["run"] = str(page.context["root"] / "new")
    overrides = {"lift.latency.enabled": "false", "lift.dr.scale": "0.5", "lift.dynamics.scale": "1"}
    assert overrides.keys() <= form.values.keys()
    response = client.post(f"/api/run/{action}", json={"values": form.values | overrides})
    assert response.is_success
    assert {f"{key}={value}" for key, value in overrides.items()} <= set(argv)
    if action == "train":
        assert "recipe=staged" in argv and argv[argv.index("--run")+1] == "outputs/policies/new"
    else:
        assert argv[argv.index("--run")+1] == "outputs/policies/aligned"
        assert argv[argv.index("--checkpoint")+1] == "step2.pt"


def test_checkpoints_match_results_and_partial_training_log(policy, client):
    assert policies.library()[0]["files"] == ["final.pt", "step11.pt", "step2.pt", "initial.pt"]
    assert policies.training(policy)["success"] == .1
    assert client.get("/").context["trial"] is None
    response = client.get("/?policy=aligned&checkpoint=step2.pt")
    assert response.context["trial"]["score"]["success"] == .88
    assert client.get("/?policy=aligned&checkpoint=missing").status_code == 404
    assert client.get("/?policy=aligned&checkpoint=final.pt&evaluation=eval3").status_code == 404


def test_original_format_and_bad_artifacts(policy, client):
    (policy / "eval3/metrics.json").write_text('{"history":[{"success":0.55}]}')
    assert client.get("/").context["trial"]["score"]["success"] == .55
    (policy / "eval3/metrics.json").write_text('{"history":')
    assert "error" in client.get("/").context["results"][0]
    (policy / "config.yaml").write_text("size: [")
    assert "error" in client.get("/").context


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


def test_retired_actions_and_invalid_overrides_rejected(project, client):
    for url in ("/page/train", "/api/checkpoints/ppo_lift"):
        assert client.get(url).status_code == 404
    for script in ("bps_train", "bps_eval", "distill", "show_starts", "refine",
                   "rollout_lift", "rollout_reach", "eval_fast_foundation"):
        assert client.post(f"/api/run/{script}", json={"values": {}}).status_code == 404
    for form in ({"init": "old.pt"}, {"recipe": "continue_drive"}, {"lift.start": "close"},
                 {"lift.drive_fit": "other.json"}, {"lift.dynamics.scale": "2"}):
        values = {"run": "outputs/policies/new", **form}
        assert client.post("/api/run/train", json={"values": values}).status_code == 400
    assert not client.app.state.runner.runs()


def test_no_hardware_without_explicit_review(client, monkeypatch):
    runner = client.app.state.runner
    monkeypatch.setattr(runner, "start", lambda *args, **kwargs: pytest.fail("unexpected launch"))
    values = {"execute": "on"}
    assert client.post("/api/run/shake_probe", json={"values": values}).status_code == 409
    assert client.post("/api/settings", json={"field": "execute", "value": True}).status_code == 400
    old = SimpleNamespace(spec=get_spec("shake_probe"), values=values,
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
    assert response.context["validation"][0]["rows"][0][1]["success"] == .5
    assert response.context["trial"] is None
    assert client.get("/wrist/aligned/progress").context["progress"]["success"] == .1
    (policy / "train.jsonl").write_text('{"seconds":8,"steps":240,"success":0.65,"sps":30}\n')
    updated = client.get("/wrist/aligned/progress").context["progress"]
    assert updated["success"] == .65 and updated["last"]["sps"] == 30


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


def test_existing_policy_remains_available_after_migration(policy, client):
    old = policy.parent.with_name("wrist") / policy.name
    old.parent.mkdir()
    policy.rename(old)
    form = PolicyForm(client.get("/"), "eval")
    assert form.values["run"] == "outputs/wrist/aligned"
    policies.check_launch(get_spec("eval"), form.values)
    with pytest.raises(ValueError):
        policies.check_launch(get_spec("train"), {"run": "outputs/policies/aligned"})
    assert client.get("/wrist/aligned/progress").status_code == 200


def test_paired_audit(policy, client):
    dest = policy/"eval_unassisted"
    dest.mkdir()
    (dest/"metrics.json").write_text(json.dumps(dict(
        worlds=512, seed=10, eval_seed=23, episode_ticks=150,
        mean=dict(ten=334, table=174, recovered=33, retry=88),
        nominal=dict(ten=445), reference_mean=dict(ten=188))))
    page = client.get("/?policy=aligned&checkpoint=final.pt&evaluation=eval_unassisted")
    trial = page.context["trial"]
    assert trial["score"]["success"] == 334/512
    assert trial["metrics"]["seed"] == 23
    assert trial["metrics"]["audit"]["reference_mean"]["ten"] == 188


@pytest.mark.parametrize("settings,memory,start", [
    ("memory: gru", "gru", "workspace"),
    ("memory: transformer", "transformer", "workspace"),
    ("memory: feedforward", "feedforward", "workspace"),
    ("gru: true\nstart: workspace", "gru", "workspace"),
    ("transformer: true\nstart: workspace", "transformer", "workspace"),
    ("", "feedforward", "close"),
])
def test_saved_policy_identity(policy, client, settings, memory, start):
    (policy/"config.yaml").write_text(f"size: 32\n{settings}\n")
    config = client.get("/").context["config"]
    assert (config["memory"], config["start"]) == (memory, start)


def test_transformer_recipe_and_nominal_deadline(policy, client):
    (policy/"config.yaml").write_text(
        "memory: transformer\nsize: 64\ninput_mode: area2\nepisode_ticks: 150\n"
        "start: workspace\nalignment: true\ncurriculum:\n  enabled: true\n")
    path = policy/"eval3/metrics.json"
    metrics = json.loads(path.read_text())
    metrics["nominal"] = True
    metrics["history"][0]["by_deadline"] = .83
    path.write_text(json.dumps(metrics))
    page = client.get("/?policy=aligned&checkpoint=step2.pt")
    assert page.context["trial"]["score"]["by_deadline"] == .83
    form = PolicyForm(page, "eval")
    assert "true" in form.options["nominal"]
    args = build_command(get_spec("eval"), form.values | {"nominal": "true", "lift.eval_seed": "7"})
    assert {"--nominal", "lift.eval_seed=7"} <= set(args)


def test_drawer_recipe_and_live_only_replay(policy, client):
    (policy/"config.yaml").write_text(
        "drawer:\n  enabled: true\ngru: true\nsize: 64\ninput_mode: area2\nepisode_ticks: 300\n"
        "start: workspace\nalignment: true\ncurriculum:\n  enabled: false\n")
    dest = policy/"eval_drawer_final_7_dr0_lift_policy"
    dest.mkdir()
    score = dict(success=.1, final=.05, drawer_open=.4, handle_touch=.5, drawer_peak_mm=65)
    (dest/"metrics.json").write_text(json.dumps({"history": [score], "checkpoint": "final.pt"}))
    np.savez(dest/"live.npz", rows=[0], rgb=np.zeros((3, 1, 4, 4, 3), dtype=np.uint8), success=[False])
    page = client.get("/?policy=aligned")
    assert PolicyForm(page, "eval").options["lift"] == {"policy"}
    assert page.context["trial"]["score"]["drawer_open"] == .4
    assert page.context["trial"]["frames"]
    response = client.get(f"/wrist/aligned/{dest.name}/rgb/0")
    assert json.loads(response.headers["X-Outcomes"]) == [False]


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
    assert page.context["policies"][1]["selected"]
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
        assert page.context["checkpoint"] == "step2.pt"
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
    assert page.context["progress"]["success"] == .94
    assert page.context["trial"]["score"]["success"] == .88
    progress = client.get("/wrist/aligned/progress?checkpoint=step2.pt").context["progress"]
    assert progress["metrics"]["success"] == .42
    assert client.get("/").context["progress"]["saved"]["steps"] == 8700
    for name in ("initial.pt", "step11.pt"):
        page = client.get(f"/?policy=aligned&checkpoint={name}")
        assert page.context["progress"]["saved"] is None
        assert page.context["progress"]["metrics"] is None


def test_machine_forms_and_metrics(policy, client):
    with (policy/"config.yaml").open("a") as out:
        out.write("machine:\n  enabled: true\ngru: true\n")
    (policy/"train.jsonl").write_text(
        '{"seconds":3,"steps":120,"stage":"deliver","success":0.5,"stage_success":0.25}\n')
    assert policies.training(policy, "final.pt")["success"] == .25
    folder = policy/"eval_machine_final_1_rule_8"
    folder.mkdir()
    score = dict(stage="rule", success=.5, machine_deposit=.64, destination_accuracy=.75)
    (folder/"metrics.json").write_text(json.dumps(dict(checkpoint="final.pt", lift="rule", history=[score])))
    page = client.get("/?policy=aligned&checkpoint=final.pt")
    assert page.context["trial"]["score"]["destination_accuracy"] == .75
    assert policies.replay_conditions(folder.name) == ("live",)
    for action in ("train", "eval"):
        form = PolicyForm(page, action)
        assert "rule" in form.options["lift.machine.stage"]
        assert "lift.machine.stage=rule" in build_command(get_spec(action), {"lift.machine.stage": "rule"})


def test_sort_panel_shows_paired_results_without_noise_options(policy, client):
    with (policy/"config.yaml").open("a") as out:
        out.write("sort: {}\nmemory: gru\n")
    score = dict(success=.6, hold_success=.9, teal_tray_success=.5,
                 orange_tray_success=.4, wrong_tray=.3, both_trays=.18,
                 all_goals=.15, solver_limit=.02)
    (policy/"train.jsonl").write_text(json.dumps(dict(seconds=3, steps=120, **score))+"\n")
    folder = policy/"eval_sort_final_23"
    folder.mkdir()
    (folder/"metrics.json").write_text(json.dumps(dict(
        checkpoint="final.pt", lift="Workbench sort", starts=12, worlds=36, history=[score])))
    page = client.get("/?policy=aligned&checkpoint=final.pt")
    assert "sort" in PolicyForm(page, "train").options["recipe"]
    form = PolicyForm(page, "eval")
    assert form.options["lift"] == {"policy"}
    assert "lift.dr.scale" not in form.values
    assert "Both trays" in page.text and "18.0%" in page.text
    assert "Wrong tray" in client.get("/wrist/aligned/progress").text
