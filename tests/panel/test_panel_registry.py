"""Panel command generation without launching scripts or opening devices."""

import pytest

from panel.registry import RECIPES, REPO_ROOT, build_command, get_spec, validate_registry


def test_registry_validates():
    validate_registry()
    for recipe in RECIPES:
        assert (REPO_ROOT / "conf" / "recipe" / f"{recipe}.yaml").is_file()


def test_training_flags_precede_hydra_overrides():
    argv = build_command(get_spec("train"), {
        "recipe": "staged", "run": "new", "dr": "1", "latency": "false",
        "lift.seed": "0", "lift.reward.reach": "0.025", "lift.ppo.lr": "",
    })
    assert argv == ["-m", "src.train", "--run", "new", "--dr", "1", "--latency", "false",
                    "+recipe=staged", "lift.seed=0", "lift.reward.reach=0.025"]


def test_calibration_flags_and_stream():
    spec = get_spec("calibrate_qpos")
    argv = build_command(spec, {"execute": "on", "port": "", "family": "aruco"}, stream_port=8801)
    assert argv == ["-m", "real.calib.calibrate_qpos", "--execute", "--family", "aruco",
                    "--stream-port", "8801"]
    assert build_command(spec, {"execute": "off"}) == ["-m", spec.module]


@pytest.mark.parametrize("name,values", [
    ("train", {"init": "last.pt"}),
    ("train", {"recipe": "continue_drive"}),
    ("train", {"lift.seed": "ten"}),
    ("train", {"dr": "nan"}),
    ("eval", {"lift": "invalid"}),
    ("shake_probe", {"execute": "maybe"}),
])
def test_invalid_form_rejected(name, values):
    with pytest.raises(ValueError):
        build_command(get_spec(name), values)


def test_stream_port_on_nonstreaming_spec_rejected():
    with pytest.raises(ValueError, match="does not support streaming"):
        build_command(get_spec("read_kp"), {}, stream_port=8801)
