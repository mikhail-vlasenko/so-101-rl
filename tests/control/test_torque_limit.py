"""All CPU and Warp scenes must compile to the same calibrated motor model."""
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from real.twin.constants import (
    SERVO_ACCEL, SERVO_POSITION_KD, SERVO_POSITION_KI, SERVO_POSITION_KP,
    SERVO_SPEED, SERVO_TORQUE_LIMITS, STS3215_STALL_TORQUE_NM,
)
from sysid.fitted_drive import ARM_FIT


def test_policy_registers_match_calibration():
    settings = json.loads(ARM_FIT.read_text())["servo_settings"]
    trial = settings["trial_settings"]
    assert (SERVO_SPEED, SERVO_ACCEL) == (settings["speed"], settings["accel"])
    assert list(SERVO_POSITION_KP) == settings["position_kp"]
    assert (SERVO_POSITION_KD, SERVO_POSITION_KI) == (trial["kd"], trial["ki"])
    assert SERVO_TORQUE_LIMITS == (settings["torque_limit"],) * 5 + (trial["gripper_torque"],)


@pytest.mark.parametrize("scene", ["scene.xml", "scene_lift.xml", "scene_pickplace.xml", "scene_box.xml"])
def test_compiled_motor_fit(scene):
    model = mujoco.MjModel.from_xml_path(str(Path(__file__).resolve().parents[2] / "so101" / scene))
    fit = json.loads(ARM_FIT.read_text())
    params = fit["params"]
    assert [model.actuator(i).name for i in range(model.nu)] == fit["joint_order"]
    motor = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    np.testing.assert_array_equal(model.actuator_gainprm[:, 0], params["kp"])
    np.testing.assert_array_equal(-model.actuator_biasprm[:, 1], params["kp"])
    np.testing.assert_array_equal(-model.actuator_biasprm[:, 2], params["kv"])
    np.testing.assert_array_equal(model.actuator_dynprm[:, 0], params["tau"])
    np.testing.assert_array_equal(model.dof_damping[motor], params["damping"])
    np.testing.assert_array_equal(model.dof_frictionloss[motor], params["friction"])
    np.testing.assert_array_equal(model.dof_armature[motor], params["armature"])
    assert model.actuator_forcelimited.all()
    caps = np.array(SERVO_TORQUE_LIMITS) * STS3215_STALL_TORQUE_NM / 1000
    np.testing.assert_allclose(model.actuator_forcerange, np.column_stack([-caps, caps]), atol=1e-14, rtol=0)
