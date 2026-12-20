"""Panel command generation without launching scripts or opening devices."""

import hydra
import pytest

from panel.registry import RECIPES, REPO_ROOT, build_command, get_spec, validate_registry


def test_registry_validates():
    validate_registry()


@pytest.mark.parametrize("recipe", RECIPES)
def test_training_recipes_compose(recipe):
    argv = build_command(get_spec("train"), {"run": "new", "recipe": recipe, "lift.seed": "0"})
    with hydra.initialize_config_dir(config_dir=str(REPO_ROOT / "conf"), version_base=None):
        config = hydra.compose(config_name="config", overrides=argv[4:], return_hydra_config=True)
    assert config.hydra.runtime.choices.recipe == recipe
    assert config.lift.seed == 0


def test_calibration_flags_and_stream():
    spec = get_spec("calibrate_qpos")
    argv = build_command(spec, {"execute": "on", "port": "", "family": "aruco"}, stream_port=8801)
    assert "--execute" in argv and "--port" not in argv
    assert argv[argv.index("--family")+1] == "aruco"
    assert argv[argv.index("--stream-port")+1] == "8801"
    assert "--execute" not in build_command(spec, {"execute": "off"})


@pytest.mark.parametrize("name,values", [
    ("train", {"lift.seed": "ten"}),
    ("train", {"lift.dr.scale": "nan"}),
    ("eval", {"lift": "invalid"}),
    ("shake_probe", {"execute": "maybe"}),
])
def test_invalid_form_rejected(name, values):
    with pytest.raises(ValueError):
        build_command(get_spec(name), values)


def test_stream_port_on_nonstreaming_spec_rejected():
    with pytest.raises(ValueError, match="does not support streaming"):
        build_command(get_spec("read_kp"), {}, stream_port=8801)
