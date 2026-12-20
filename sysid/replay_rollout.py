"""Replay archived FK lift actions through the current CPU arm model.

    python -m sysid.replay_rollout --csv rollouts/rollout_lift_<timestamp>.csv --seed 2

The FK recording stores post-tick joint angles and a simulated sponge. Its
orientation comes from the original spawn seed. The pre-rollout controller
state and velocities were not logged, so this is an approximate open-loop
comparison starting at the first measured pose.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from real.rollout.rollout_common import REPO_ROOT, load_lift_config
from src.observations.cpu_env import SO101LiftEnv, RuntimeEnvConfig
from src.control.robot_spec import JOINT_NAMES


def load_rollout(path: Path) -> dict:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2:
        raise ValueError("Replay requires at least two post-tick measurements")

    def columns(prefix, names):
        return np.array([[float(row[f"{prefix}_{name}"]) for name in names] for row in rows])

    return {
        "actions": columns("action", JOINT_NAMES),
        "qpos": columns("qpos", JOINT_NAMES),
        "ee": columns("ee", "xyz"),
        "cube": columns("cube", "xyz"),
    }


def run_replay(env: SO101LiftEnv, rec: dict, seed: int) -> dict:
    # FK logs sampled the sponge with the arm in the XML default pose.
    env.reset(seed=seed, options={"qpos": env.model.qpos0[env.joint_qposadr]})
    start = env.cube_qpos_idx
    pose = env.data.qpos[start:start + 7].copy()
    # The first measured row includes one tick of contact and gravity.
    if not np.linalg.norm(pose[:2] - rec["cube"][0, :2]) < 0.005:
        raise ValueError(f"Seed {seed} does not reproduce the recorded FK sponge spawn")
    env.reset(seed=seed, options={"qpos": rec["qpos"][0], "cube_pos": pose[:3],
                                  "cube_quat": pose[3:]})
    n = len(rec["actions"])
    out = {"qpos": np.empty_like(rec["qpos"]), "ee": np.empty_like(rec["ee"]),
           "cube_z": np.empty(n), "floor_force": np.empty(n)}
    for k in range(n):
        # The first action is already reflected in the initial measured pose.
        if k:
            env.step(rec["actions"][k])
        out["qpos"][k] = env._get_joint_pos()
        out["ee"][k] = env._get_ee_pos()
        out["cube_z"][k] = env._get_cube_pos()[2]
        out["floor_force"][k] = env._arm_floor_contact_force()
    return out


def plot_replay(path: Path, rec: dict, replay: dict, dt: float) -> None:
    time = np.arange(len(rec["qpos"])) * dt
    fig, grid = plt.subplots(3, 3, figsize=(16, 10), sharex=True)
    axes = grid.flat
    for j, name in enumerate(JOINT_NAMES):
        axes[j].plot(time, rec["qpos"][:, j], label="measured")
        axes[j].plot(time, replay["qpos"][:, j], label="replay")
        axes[j].set_title(f"{name} [rad]")
    axes[0].legend()
    axes[6].plot(time, rec["ee"][:, 2], label="recorded FK")
    axes[6].plot(time, replay["ee"][:, 2], label="replay")
    axes[6].set_title("End-effector height [m]")
    axes[6].legend()
    axes[7].plot(time, replay["floor_force"], "C1")
    axes[7].set_title("Replay arm–floor force [N]")
    axes[8].plot(time, rec["cube"][:, 2], label="recorded simulation")
    axes[8].plot(time, replay["cube_z"], label="replay")
    axes[8].set_title("Sponge height [m]")
    axes[8].legend()
    fig.supxlabel("Time since first measurement [s]")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, help="Original FK spawn seed")
    args = parser.parse_args()
    rec = load_rollout(args.csv)
    env = SO101LiftEnv(env_cfg=load_lift_config(), cfg=RuntimeEnvConfig(),
                       xml_path=str(REPO_ROOT / SO101LiftEnv.XML_PATH))
    try:
        replay = run_replay(env, rec, args.seed)
        dt = env._step_dt
    finally:
        env.close()

    errors = np.abs(replay["qpos"] - rec["qpos"])
    for j, name in enumerate(JOINT_NAMES):
        print(f"{name:14s} mean absolute error {errors[:, j].mean():.4f} rad, "
              f"max {errors[:, j].max():.4f} rad")
    print(f"Peak replay floor force {replay['floor_force'].max():.2f} N")
    plot_path = args.csv.with_name(f"replay_{args.csv.stem}.png")
    plot_replay(plot_path, rec, replay, dt)
    print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()
