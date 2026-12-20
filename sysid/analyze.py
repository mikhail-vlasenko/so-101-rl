"""Compare a recorded session with the current XML at the recorded profile.

Commands in a completed session have already passed the raw limiter.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import mujoco
from mujoco import rollout

from src.control.robot_spec import JOINT_NAMES
from sysid.fitted_drive import configure
from sysid.io import OUT_DIR, OUT_DIR_PLOTS, REPO_ROOT, session_folder
from sysid.session_fit import Replay, bare_model, read_session


def plot_pair(name: str, t_r: np.ndarray, target: np.ndarray, pos_r: np.ndarray,
              pos_s: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    fig.suptitle(f"{name}: real (solid) vs sim (dashed)")
    for j, joint in enumerate(JOINT_NAMES):
        ax = axes[j // 3, j % 3]
        ax.plot(t_r, target[:, j], color="k", lw=0.7, alpha=0.4, label="target")
        ax.plot(t_r, pos_r[:, j], color="C0", lw=1.2, label="real")
        ax.plot(t_r, pos_s[:, j], color="C1", lw=1.2, ls="--", label="sim")
        ax.set_title(joint)
        ax.set_ylabel("rad")
        ax.grid(alpha=0.3)
        if j == 0:
            ax.legend(fontsize=8, loc="best")
    for ax in axes[1, :]:
        ax.set_xlabel("t [s]")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def per_joint_metrics(target: np.ndarray, pos_r: np.ndarray,
                      pos_s: np.ndarray) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for j, joint in enumerate(JOINT_NAMES):
        out[joint] = {
            "rmse_real_vs_sim":   float(np.sqrt(np.mean((pos_r[:, j] - pos_s[:, j]) ** 2))),
            "rmse_real_vs_target": float(np.sqrt(np.mean((pos_r[:, j] - target[:, j]) ** 2))),
            "rmse_sim_vs_target":  float(np.sqrt(np.mean((pos_s[:, j] - target[:, j]) ** 2))),
        }
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True, type=session_folder)
    p.add_argument("--no-plots", action="store_true",
                   help="Skip plot generation; write the report.tsv only.")
    args = p.parse_args()

    settings, traces, _ = read_session(args.session)
    model = bare_model()
    configure(model, settings, None)
    replay = Replay(model, traces, settings["speed"], settings["accel"])
    with rollout.Rollout(nthread=1) as pool:
        errors = replay.errors(pool, [mujoco.MjData(model)])

    rows: list[dict] = []
    per_joint_sq: dict[str, list[float]] = {j: [] for j in JOINT_NAMES}
    for trace in traces:
        name = trace.name
        predicted = trace.measured + errors[name]
        if not args.no_plots:
            t = np.arange(len(predicted)) / settings["hz"]
            plot_pair(name, t, trace.command, trace.measured, predicted, OUT_DIR_PLOTS / f"{name}.png")
        metrics = per_joint_metrics(trace.command, trace.measured, predicted)
        for joint in JOINT_NAMES:
            rows.append({"traj": name, "joint": joint, **metrics[joint]})
            per_joint_sq[joint].append(metrics[joint]["rmse_real_vs_sim"] ** 2)

    for joint in JOINT_NAMES:
        rows.append({
            "traj": "ALL",
            "joint": joint,
            "rmse_real_vs_sim":  float(np.sqrt(np.mean(per_joint_sq[joint]))),
            "rmse_real_vs_target": float("nan"),
            "rmse_sim_vs_target":  float("nan"),
        })

    report = OUT_DIR / "report.tsv"
    fields = ["session", "traj", "joint", "rmse_real_vs_sim",
              "rmse_real_vs_target", "rmse_sim_vs_target"]
    with report.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for row in rows:
            row["session"] = args.session.name
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v)
                        for k, v in row.items()})
    print(f"wrote {report.relative_to(REPO_ROOT)} ({len(traces)} pairs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
