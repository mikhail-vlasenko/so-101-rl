"""CPU wrist rollout contracts. No physical devices or pretrained downloads."""
import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from real.rollout import wrist_io as io, wrist_rollout as wrist
from real.twin import constants as servo
from src.control.servo_target import ServoTargetLimiter
from src.control.units import max_raw_delta_per_step
from src.policy import instruction
from src.policy.model import Policy, SpatialQueries
from src.policy.settings import config
from src.sim.scene import wrist_arm


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    monkeypatch.setattr(wrist, "LOG_DIR", tmp_path/"logs")
    monkeypatch.setattr(instruction, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(io.cv2, "VideoCapture", Mock(side_effect=AssertionError("opened camera")))
    monkeypatch.setattr(io.Live, "connect", Mock(side_effect=AssertionError("opened devices")))
    torch.set_num_threads(1)


def checkpoint(folder, recipe="staged", mode="area2", dim=0):
    torch.manual_seed(153)
    cfg = config([f"recipe={recipe}", f"lift.input_mode={mode}", "lift.ppo.done_weight=0.1",
                  "lift.ppo.done_streak=2"])
    w = cfg.lift
    data = OmegaConf.to_container(w, resolve=True)
    data.update(drive_session=servo.DRIVE_SESSION, goal_dim=dim)
    OmegaConf.save(data, folder/"config.yaml")
    net = Policy(w, 24+dim, 58, goal_dim=dim).eval()
    with torch.no_grad():
        net.done.bias.fill_(6.)
        # Drive large enough actions to exercise quantization and interpolation.
        net.actor[-2].weight.mul_(100)
        net.actor[-2].bias.copy_(torch.linspace(-2., 2., 6))
    torch.save(net.state_dict(), folder/"final.pt")
    return cfg, net


def run(folder, *args):
    path = wrist.main(["--run", str(folder), *args])
    return [json.loads(line) for line in path.read_text().splitlines()]


def trace(n=4):
    return dict(rgb=np.random.default_rng(127).random((n, 64, 64, 3), dtype=np.float32),
                raw=2048+np.arange(n)[:, None]*np.arange(6))


def test_replayed_packets_and_profile_match_warp_cpu(tmp_path):
    mjw = pytest.importorskip("mujoco_warp")
    import warp as wp

    from src.sim.drive import Drive
    from src.sim.scene import lift_scene

    cfg, _ = checkpoint(tmp_path)
    data = trace()
    path = tmp_path/"trace.npz"
    np.savez(path, **data)
    rows = run(tmp_path, "--dry-run", str(path))
    with wp.ScopedDevice("cpu"):
        model = lift_scene(cfg.lift).compile()
        drive = Drive(model, mjw.put_model(model), 1, cfg.lift_env.action_scale, cfg.lift_env.n_substeps)
        drive.reset(torch.tensor([rows[0]["q"]], dtype=torch.float64), torch.tensor(data["raw"][:1]))
        for row in rows:
            wp.to_torch(drive.actions).copy_(torch.tensor([row["action"]]))
            drive.compute()
            np.testing.assert_array_equal(drive.raw.numpy()[0], row["raw_target"])
            np.testing.assert_allclose(drive.pos.numpy()[0], row["profile"], rtol=0, atol=1e-5)


@pytest.mark.parametrize("recipe,mode,dim", [
    ("staged", "area2", 0), ("drawer", "native", 0),
    ("interactions_dense", "area2", 384), ("chains_sparse", "area2", 384),
])
@torch.inference_mode()
def test_trace_matches_independent_recurrent_actor_and_advisory(tmp_path, recipe, mode, dim, capsys):
    cfg, net = checkpoint(tmp_path, recipe, mode, dim)
    data = trace()
    args = []
    if dim:
        assert isinstance(net.queries, SpatialQueries) and net.goal_skip
        first, second = "open the drawer", "flip the switch up"
        vectors = {first: torch.eye(dim)[0].tolist(), second: torch.eye(dim)[1].tolist()}
        (tmp_path/"bge_small.json").write_text(json.dumps(vectors))
        data["prompt"] = np.array([first, first, second, second])
        args = ["--prompt", first]
    limiter = ServoTargetLimiter(wrist_arm(cfg.lift), cfg.lift_env.action_scale)
    q = np.stack([limiter.decode(raw) for raw in data["raw"]])
    data.update(q=q, qvel=np.arange(24).reshape(4, 6)*.01, target=q+.02)
    actor = net.episode()
    previous = torch.zeros(1, 6)
    motors, actions, probabilities = [], [], []
    for i, rgb in enumerate(data["rgb"]):
        motor = torch.cat([(torch.tensor(q[i]).float()-torch.tensor(list(cfg.lift.arm_low)))*4.,
                           torch.tensor(data["qvel"][i]).float()*.25, previous[0],
                           (torch.tensor(data["target"][i]).float()-torch.tensor(q[i]).float())*10.])
        motors.append(motor.numpy())
        state = torch.cat([motor, torch.tensor(vectors[data["prompt"][i]])]) if dim else motor
        previous = actor.mean(torch.tensor(rgb[None]), state[None])
        actions.append(previous[0].numpy())
        probabilities.append(actor.done_prob.item())
        if i == 2 and dim:
            reset = net.episode().mean(torch.tensor(rgb[None]), state[None])
            assert not torch.allclose(previous, reset, atol=1e-5)
    data.update(action=actions, done_prob=probabilities, motor=motors)
    path = tmp_path/"trace.npz"
    np.savez(path, **data)
    rows = run(tmp_path, "--dry-run", str(path), *args)
    assert len(rows) == 4
    assert [row["done_fired"] for row in rows] == [False, True, False, bool(dim)]
    assert [row["done_latched"] for row in rows] == [False, True, not dim, True]
    status = [json.loads(line[6:]) for line in capsys.readouterr().out.splitlines()
              if line.startswith("WRIST ")]
    assert len(status) == 4 and status[-1]["done_latched"]
    if dim:
        assert [item["prompt"] for item in status] == list(data["prompt"])
    raw = data["raw"][0]
    for row in rows:
        packets = np.array(row["packets"])
        assert packets.shape == (servo.PACKETS_PER_TICK, 6)
        assert np.all((packets >= limiter.jm.cal_min()) & (packets <= limiter.jm.cal_max()))
        assert np.max(np.abs(packets-raw)) <= max_raw_delta_per_step(cfg.lift_env.action_scale)
        np.testing.assert_array_equal(packets[-1], row["raw_target"])
        raw = packets[-1]
    # Reversing the advisory signal cannot change a subsequent action.
    net.done.bias.fill_(-6.)
    torch.save(net.state_dict(), tmp_path/"final.pt")
    del data["done_prob"]
    np.savez(path, **data)
    assert not any(row["done_latched"] for row in run(tmp_path, "--dry-run", str(path), *args))


def test_actual_lift_observe_and_center_crop(tmp_path):
    pytest.importorskip("mujoco_warp")
    from src.sim.env import ANGLE_SCALE, ERROR_SCALE, LiftEnv

    cfg, _ = checkpoint(tmp_path)
    rows = run(tmp_path, "--ticks", "2")
    row = rows[1]
    zeros = torch.zeros(1)
    env = SimpleNamespace(
        q=torch.tensor([row["q"]]), v=torch.tensor([row["qvel"]]),
        joints=slice(None), dof=slice(None), origin=torch.tensor(list(cfg.lift.arm_low)),
        actions=torch.tensor([rows[0]["action"]]), target=torch.tensor([row["target"]]),
        latency=None, noise_model=None, sort=None, drawer=None, machine=None,
        grasp=zeros, touch=zeros, free=zeros, success=zeros, streak=zeros, required=1,
        xyz=torch.zeros(1, 3), ee=torch.zeros(1, 3), sponge=torch.zeros(1, 7),
        alignment=lambda: torch.zeros(1, 8))
    state, _ = LiftEnv.observe(env)
    assert state.shape == (1, 24)
    np.testing.assert_allclose(row["motor"], state[0], atol=1e-6)
    assert ANGLE_SCALE == 4 and ERROR_SCALE == 10
    frame = np.full((1080, 1920, 3), 255, dtype=np.uint8)
    frame[:, 420:1500] = [100, 0, 10]
    rgb = io.sensor_rgb(frame, 64)
    torch.testing.assert_close(rgb, (torch.tensor([100, 0, 10])/255.).expand_as(rgb))


@pytest.mark.parametrize("field,bad,error", [
    ("frame_age_ms", 90., TimeoutError), ("frame_age_ms", 1000., TimeoutError), ("dropped_frames", 20, TimeoutError),
    ("encoder_age_ms", 1000., TimeoutError), ("frame_age_ms", np.nan, TimeoutError),
    ("raw", [0]*6, ValueError), ("q", [10.]*6, ValueError),
    ("action", [0.]*6, ValueError), ("done_prob", .0, ValueError),
])
def test_faulty_replay(tmp_path, field, bad, error):
    checkpoint(tmp_path)
    data = trace()
    data[field] = np.array([bad]*4)
    path = tmp_path/"bad.npz"
    np.savez(path, **data)
    with pytest.raises(error):
        run(tmp_path, "--dry-run", str(path))


LIVE = ["--live", "--camera", "3", "--capture-delay-ms", "10", "--ticks", "2"]


def test_drive_and_cli_guards(tmp_path):
    checkpoint(tmp_path)
    path = tmp_path/"config.yaml"
    w = OmegaConf.load(path)
    w.drive_session = "other"
    OmegaConf.save(w, path)
    with pytest.raises(ValueError, match="drive_session"):
        run(tmp_path)
    with pytest.raises(ValueError, match="drive_session"):
        run(tmp_path, *LIVE)
    assert len(run(tmp_path, "--allow-drive-mismatch", "--ticks", "1")) == 1
    for args in (["--allow-drive-mismatch"], ["--dry-run", "trace.npz"]):
        with pytest.raises(SystemExit):
            run(tmp_path, *LIVE, *args)
    with pytest.raises(SystemExit):
        run(tmp_path, "--liv")
    with pytest.raises(SystemExit):
        run(tmp_path, "--checkpoint", "../other.pt")
    checkpoint(tmp_path, "interactions_dense", dim=384)
    with pytest.raises(ValueError, match="prompt"):
        run(tmp_path, *LIVE)


def test_bad_fit_and_calibration_abort_before_connect(tmp_path, monkeypatch):
    checkpoint(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(servo, "SERVO_ACCEL", 1)
        with pytest.raises(ValueError, match="profile"):
            run(tmp_path, *LIVE)
    monkeypatch.setattr(io, "load_calibration", lambda: np.zeros(6))
    with pytest.raises(ValueError, match="calibration"):
        run(tmp_path, *LIVE)


@pytest.mark.parametrize("fault,error,powered", [
    ("stale", TimeoutError, False), ("resolution", ValueError, False),
    ("drops", TimeoutError, False), ("stall", TimeoutError, False),
    ("moved", RuntimeError, False), ("late", TimeoutError, True),
    ("interrupt", KeyboardInterrupt, True), ("partial", RuntimeError, True),
    ("mid_stall", TimeoutError, True), ("ok", None, True), ("park", None, True),
])
def test_live_preflight_and_recovery(tmp_path, monkeypatch, fault, error, powered):
    """Mock only devices and timestamps. Exercise both sides of torque-on."""
    checkpoint(tmp_path)
    now = 1.
    bus = Mock()
    raw = np.full(6, 2048)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    monkeypatch.setattr(io, "time", SimpleNamespace(monotonic=lambda: now))

    def read():
        nonlocal now
        n = bus.read_all.call_count
        if (fault == "stall" and n == 2) or (fault == "mid_stall" and n == 3):
            now += .5
        return raw+10 if fault == "moved" and n == 2 else raw.copy()

    def capture(seq, timeout):
        nonlocal now
        now += .01
        if seq == 3 and fault == "interrupt":
            raise KeyboardInterrupt
        if seq == 3 and fault == "late":
            raise TimeoutError("Camera lost")
        if seq == 1 and fault == "drops":
            return seq+8, now, frame
        if seq == 1 and fault == "stale":
            return seq+1, now-1, frame
        return seq+1, now-.005, frame[:720] if fault == "resolution" else frame

    def stage(pose, *, before_enable):
        before_enable()
        bus.enable_torque_all()
        if fault == "partial":
            raise RuntimeError("Partial torque write")

    def connect(source, stack, device, port, protection):
        source.bus = bus
        source.feed.wait_next = capture
        stack.callback(bus.close)

    bus.read_all.side_effect = read
    bus.start_calibrated_hold.side_effect = stage
    monkeypatch.setattr(io.Live, "connect", connect)
    park = Mock(return_value=True)
    monkeypatch.setattr(io.ArmLoop, "return_to_rest", park)
    if error:
        with pytest.raises(error):
            run(tmp_path, *LIVE, "--park")
    else:
        rows = run(tmp_path, *LIVE, *(["--park"] if fault == "park" else []))
        assert len(rows) == 2 and rows[-1]["done_fired"]
        assert rows[-1]["encoder_age_ms"] == pytest.approx(10.)
    assert bus.enable_torque_all.call_count == int(powered)
    bus.close.assert_called_once_with()
    assert park.call_count == int(fault == "park")
    if fault == "park":
        np.testing.assert_array_equal(park.call_args.args[0], servo.FOLDED_REST_QPOS)
    elif powered:
        # The last write is the measured hold, never a blind parking ramp.
        np.testing.assert_array_equal(bus.write_all.call_args.args[0], raw)
        assert bus.write_all.call_count <= 2*servo.PACKETS_PER_TICK+1
    else:
        bus.write_all.assert_not_called()


def test_legacy_bit_checkpoint_and_prompt_stream(tmp_path, monkeypatch):
    checkpoint(tmp_path, "interactions", dim=10)
    w = OmegaConf.load(tmp_path/"config.yaml")
    del w.goal_dim
    OmegaConf.save(w, tmp_path/"config.yaml")
    rows = run(tmp_path, "--prompt", "open the drawer", "--ticks", "1")
    assert rows[0]["prompt"] == "open the drawer"
    read, write = os.pipe()
    with os.fdopen(read) as reader, os.fdopen(write, "wb", buffering=0) as writer:
        monkeypatch.setattr(wrist.sys, "stdin", reader)
        updates = wrist.stdin_prompts()
        writer.write(b"open")
        assert next(updates) == ""
        writer.write(b" the drawer\nclose the drawer\n")
        writer.close()
        assert next(updates) == "open the drawer"
        assert next(updates) == "close the drawer"


@pytest.mark.parametrize("key,value", [("min", -1), ("id", 3)])
def test_follower_calibration_file_checked_before_live(tmp_path, monkeypatch, key, value):
    checkpoint(tmp_path)
    data = json.loads(io.DEFAULT_CAL.read_text())
    data["base"][key] = value
    path = tmp_path/"bad_calibration.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(io, "DEFAULT_CAL", path)
    with pytest.raises(ValueError, match="calibration"):
        run(tmp_path, *LIVE)
