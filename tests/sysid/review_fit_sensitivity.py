"""Read-only bare-arm sensitivity check. Run explicitly with DRIVE_FIT=.../fit.json.

Changes one quantity at a time without refitting. Also redistribute the
two velocity terms at constant total damping. Gripper distances below use
forward kinematics of the motor coordinates with passive play centered.
"""

import json
import os
from pathlib import Path

import mujoco
from mujoco import rollout
import numpy as np
import pytest

from sysid.fitted_drive import configure
from sysid.session_fit import Replay, bare_model, metrics, read_session


def gripper_positions(model, addr, poses):
    data = mujoco.MjData(model)
    site = model.site("gripperframe").id
    positions = []
    for q in poses:
        data.qpos[addr] = q
        mujoco.mj_forward(model, data)
        positions.append(data.site_xpos[site].copy())
    return np.array(positions)


def test_fit_sensitivity():
    path = Path(os.environ["DRIVE_FIT"])
    fit = json.loads(path.read_text())
    settings, traces, _ = read_session(path.parent)
    assert settings == fit["servo_settings"]
    model = bare_model()
    p = fit["params"]
    batch = Replay(model, traces, settings["speed"], settings["accel"])
    workers = [mujoco.MjData(model) for _ in range(6)]
    print("Perturbation    train, withheld RMSE (deg)")
    with rollout.Rollout(nthread=len(workers)) as pool:
        def score(label, params):
            configure(model, settings, params)
            errors = batch.errors(pool, workers)
            for group, held in (("train", False), ("held_out", True)):
                subset = {n: v for n, v in errors.items() if (n in fit["held_out"]) == held}
                rmse = metrics(subset)["rmse_deg"]
                if label == "fitted":
                    assert rmse == pytest.approx(fit["fitted"][group]["rmse_deg"], abs=1e-5)
                print(label if not held else "", round(rmse, 5), end="\n" if held else " ")
            return errors

        base = score("fitted", p)
        for key in ("armature", "friction", "kv", "damping", "tau", "kp"):
            for scale in (.5, 1.5):
                score(f"{key} x{scale}", {**p, key: np.array(p[key]) * scale})
        total = p["kv"] + p["damping"]
        for fraction in (.1, .9):
            score(f"kv share {fraction}", dict(p, kv=fraction*total, damping=(1-fraction)*total))
        configure(model, settings, p)
        for t in traces:
            if t.name not in fit["held_out"]:
                continue
            e = base[t.name]
            print(t.name, "joint RMSE", np.round(metrics({t.name: e})["per_joint_deg"], 3))
            delta = (gripper_positions(model, batch.addr, t.measured + e)
                     - gripper_positions(model, batch.addr, t.measured))
            distance = np.linalg.norm(delta, axis=1)*1000
            print("Gripper frame mm, median / p95 / max", np.percentile(distance, [50, 95, 100]))
