"""Apply a bare-arm motor fit to an already compiled arm.

Mass, geometry and inertia of the links and optional wrist payload come
only from the scene. The firmware profile must travel with the fit.
"""

import json
from pathlib import Path

import mujoco
import numpy as np

from real.twin.constants import STS3215_STALL_TORQUE_NM
from real.twin.mapping import JOINT_NAMES
from src.servo_profile import ServoProfile


# One calibration for all RGB tasks. Session fitting can still test candidate files.
DRIVE_SESSION = "20261219-230156-123663"
ARM_FIT = Path(__file__).resolve().parents[1] / "sysid_logs/sessions" / DRIVE_SESSION / "fit.json"


def configure(model, settings, params):
    """Apply absolute drive parameters to a bare or mounted model in memory."""
    grip = model.actuator("gripper").id
    caps = np.full(model.nu, settings["torque_limit"], dtype=float)
    if settings["trial_settings"] is not None:
        caps[grip] = settings["trial_settings"]["gripper_torque"]
    model.actuator_forcerange[:] = caps[:, None] * (STS3215_STALL_TORQUE_NM / 1000) * np.array([-1, 1])
    if params is None:
        return
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    kp = np.asarray(params["kp"])
    model.actuator_gainprm[:, 0] = kp
    model.actuator_biasprm[:, 1] = -kp
    model.actuator_biasprm[:, 2] = -params["kv"]
    model.dof_damping[dofs] = params["damping"]
    model.dof_armature[dofs] = params["armature"]
    model.dof_frictionloss[dofs] = params["friction"]
    model.actuator_dynprm[:, 0] = params["tau"]
    # Recompute the reference inertia and constraint weights after armature changes.
    mujoco.mj_setConst(model, mujoco.MjData(model))


def load_drive(model, path):
    fit = json.loads(Path(path).read_text())
    if fit["wrist_payload_kg"] != 0:
        raise ValueError("Expected a bare-arm drive fit")
    if fit["joint_order"] != JOINT_NAMES or [model.actuator(i).name for i in range(model.nu)] != JOINT_NAMES:
        raise ValueError("Drive fit and actuator order disagree")
    if fit["params"] is None:
        raise ValueError("Missing fitted motor parameters")
    settings = fit["servo_settings"]
    configure(model, settings, fit["params"])
    return ServoProfile(model.nu, settings["speed"], settings["accel"])
