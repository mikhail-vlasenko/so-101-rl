"""Plotting and tabular summary utilities for Mini-Workbench Stage 2 benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_META: dict[str, tuple[str, str, str]] = {
    "scratch_ppo": ("Scratch PPO (no Stage 1)", "#718096", "--"),
    "ppo": ("PPO (plain transfer)", "#2d3748", "-"),
    "ppo_rnd_batchnorm": ("PPO + RND (batch-norm)", "#e53e3e", "-."),
    "ppo_rnd": ("PPO + RND (decaying)", "#3182ce", "-"),
    "ppo_episodic": ("PPO + Episodic (RE3)", "#805ad5", ":"),
    "ppo_episodic_gated": ("PPO + Gated RE3", "#b83280", "-."),
    "ppo_noveld": ("PPO + Decaying NovelD", "#0f766e", "--"),
    "ppo_sil": ("PPO + SIL (success replay)", "#d69e2e", "-"),
    "ppo_rnd_sil": ("PPO + RND + SIL", "#2f855a", "-"),
    "sac": ("Off-policy SAC (uniform)", "#dd6b20", "--"),
    "sac_rnd": ("Off-policy SAC + RND", "#00b5d8", "-."),
    "sac_rnd_suc": ("Off-policy SAC + RND + SucReplay", "#0987a0", "-"),
}


def _agg_median(vals: list[float]) -> str:
    arr = [v for v in vals if not np.isnan(v)]
    if not arr:
        return "—"
    return f"{np.median(arr) / 1000.0:.0f}k"


def _agg_median_int(vals: list[float]) -> str:
    arr = [v for v in vals if not np.isnan(v)]
    if not arr:
        return "—"
    return f"{np.median(arr):.0f}"


def summarize_markdown_table(payload: dict[str, object], task: str) -> str:
    """Format a multi-seed markdown table separating Discovery, Conversion, and Retention."""
    runs = [r for r in payload["runs"] if r["summary"]["task"] == task]
    methods = payload["methods"]
    lines = [
        "| Method | Disc. | Med. 1st Win | Conv. ≥80% | Med. ΔSteps→80% | Med. Wins→80% | Peak | Final (last 3) | Collapses | Late Distractor | Late Intr. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        m_runs = [r["summary"] for r in runs if r["summary"]["method"] == m]
        if not m_runs:
            continue
        n = len(m_runs)
        disc_n = sum(1 for s in m_runs if s["discovered"])
        conv_n = sum(1 for s in m_runs if s["converted_80"])
        coll_n = sum(1 for s in m_runs if s["collapsed"])
        label = METHOD_META.get(m, (m, "#000", "-"))[0]
        med_1st = _agg_median([float(s["steps_to_first_success"]) for s in m_runs])
        med_d80 = _agg_median([float(s["steps_from_discovery_to_80"]) for s in m_runs])
        med_w80 = _agg_median_int([float(s["successes_before_eval_80"]) for s in m_runs])
        peak = float(np.mean([float(s["peak_eval_success"]) for s in m_runs]))
        last3 = float(np.mean([float(s["last3_eval_success"]) for s in m_runs]))
        dist = float(np.mean([float(s["late_distractor_rate"]) for s in m_runs]))
        intr = float(np.mean([float(s["late_intrinsic_mean"]) for s in m_runs]))
        lines.append(
            f"| {label} | {disc_n}/{n} | {med_1st} | {conv_n}/{n} | {med_d80} | {med_w80} | "
            f"{peak:.2f} | {last3:.2f} | {coll_n}/{n} | {100*dist:.1f}% | {intr:.4f} |"
        )
    return "\n".join(lines)


def _interp_curves(runs_for_method: list[dict[str, object]], key: str, grid_x: np.ndarray) -> np.ndarray:
    curves = []
    for r in runs_for_method:
        hist = r["history"]
        xs = np.array([pt["env_steps"] for pt in hist], dtype=np.float64)
        ys = np.array([pt[key] for pt in hist], dtype=np.float64)
        curves.append(np.interp(grid_x, xs, ys))
    return np.stack(curves, axis=0)


def plot_benchmark(results_path: str | Path, out_dir: str | Path) -> list[Path]:
    payload = json.loads(Path(results_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks: list[str] = payload["tasks"]
    methods: list[str] = payload["methods"]
    total_steps = int(payload["total_env_steps"])
    grid_x = np.linspace(0, total_steps, 60)

    saved: list[Path] = []

    # 1. Learning curves across tasks (Eval Success + Intrinsic Bonus Decay)
    fig, axes = plt.subplots(2, len(tasks), figsize=(6.5 * len(tasks), 7.8), dpi=160, squeeze=False)
    for col, task in enumerate(tasks):
        t_runs = [r for r in payload["runs"] if r["summary"]["task"] == task]
        ax_sr = axes[0, col]
        ax_in = axes[1, col]
        for m in methods:
            m_runs = [r for r in t_runs if r["summary"]["method"] == m]
            if not m_runs:
                continue
            label, color, ls = METHOD_META.get(m, (m, "#333333", "-"))
            sr_arr = _interp_curves(m_runs, "eval_success", grid_x)
            mean_sr = sr_arr.mean(axis=0)
            sem_sr = sr_arr.std(axis=0) / np.sqrt(max(1, sr_arr.shape[0]))
            ax_sr.plot(grid_x / 1000.0, mean_sr, label=label, color=color, linestyle=ls, linewidth=2.0)
            ax_sr.fill_between(grid_x / 1000.0, np.clip(mean_sr - sem_sr, 0, 1), np.clip(mean_sr + sem_sr, 0, 1), color=color, alpha=0.14)

            if m in ("ppo_rnd", "ppo_rnd_batchnorm", "ppo_episodic", "ppo_episodic_gated", "ppo_noveld", "ppo_rnd_sil", "sac_rnd", "sac_rnd_suc"):
                in_arr = _interp_curves(m_runs, "intrinsic_mean", grid_x)
                ax_in.plot(grid_x / 1000.0, in_arr.mean(axis=0), label=label, color=color, linestyle=ls, linewidth=1.8)

        ax_sr.set_title(f"{task} — Greedy Eval Success (mean ± SEM, {len(payload['seeds'])} seeds)", fontsize=10)
        ax_sr.set_ylabel("Eval Success Rate")
        ax_sr.set_ylim(-0.03, 1.05)
        ax_sr.axhline(0.80, color="#a0aec0", linestyle=":", linewidth=1.0)
        ax_sr.grid(True, alpha=0.25)

        ax_in.set_title(f"{task} — Mean Intrinsic Bonus per Macro-Step", fontsize=10)
        ax_in.set_xlabel("Continuous Environment Steps (thousands)")
        ax_in.set_ylabel("Intrinsic Bonus")
        ax_in.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    p1 = out / "learning_and_curiosity.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # 2. Three-bottleneck decomposition bar chart per task
    for task in tasks:
        t_runs = [r for r in payload["runs"] if r["summary"]["task"] == task]
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=160)
        y_pos = np.arange(len(methods))
        y_labels = [METHOD_META.get(m, (m, "#333", "-"))[0] for m in methods]
        colors = [METHOD_META.get(m, (m, "#333", "-"))[1] for m in methods]

        disc_rates = []
        conv_rates = []
        final_srs = []
        peak_srs = []
        dist_rates = []
        for m in methods:
            ms = [r["summary"] for r in t_runs if r["summary"]["method"] == m]
            disc_rates.append(float(np.mean([float(s["discovered"]) for s in ms])))
            conv_rates.append(float(np.mean([float(s["converted_80"]) for s in ms])))
            final_srs.append(float(np.mean([float(s["last3_eval_success"]) for s in ms])))
            peak_srs.append(float(np.mean([float(s["peak_eval_success"]) for s in ms])))
            dist_rates.append(float(np.mean([float(s["late_distractor_rate"]) for s in ms])))

        axes[0].barh(y_pos, disc_rates, color=colors, alpha=0.85)
        axes[0].set_yticks(y_pos, y_labels, fontsize=8.5)
        axes[0].invert_yaxis()
        axes[0].set_xlim(0, 1.08)
        axes[0].set_title("1. Discovery (Seeds Reaching ≥1 Win)", fontsize=9.5)
        axes[0].grid(axis="x", alpha=0.25)

        axes[1].barh(y_pos, conv_rates, color=colors, alpha=0.85)
        axes[1].set_yticks(y_pos, ["" for _ in y_labels])
        axes[1].invert_yaxis()
        axes[1].set_xlim(0, 1.08)
        axes[1].set_title("2. Credit Assignment (Seeds ≥80% Eval)", fontsize=9.5)
        axes[1].grid(axis="x", alpha=0.25)

        axes[2].barh(y_pos - 0.16, peak_srs, height=0.30, color=colors, alpha=0.35, label="Peak eval")
        axes[2].barh(y_pos + 0.16, final_srs, height=0.30, color=colors, alpha=0.90, label="Final (last-3) eval")
        axes[2].set_yticks(y_pos, ["" for _ in y_labels])
        axes[2].invert_yaxis()
        axes[2].set_xlim(0, 1.08)
        axes[2].set_title("3. Retention (Peak vs Final Eval)", fontsize=9.5)
        axes[2].legend(loc="lower right", fontsize=8)
        axes[2].grid(axis="x", alpha=0.25)

        fig.suptitle(f"Bottleneck Breakdown — {task} ({len(payload['seeds'])} seeds)", fontsize=11)
        fig.tight_layout()
        pt = out / f"bottlenecks_{task}.png"
        fig.savefig(pt)
        plt.close(fig)
        saved.append(pt)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Stage 2 benchmark results and print markdown tables.")
    parser.add_argument("results_json", type=str)
    parser.add_argument("--out", type=str, default="outputs/mini_workbench/plots")
    args = parser.parse_args()
    payload = json.loads(Path(args.results_json).read_text())
    for task in payload["tasks"]:
        print(f"\n### {task}\n")
        print(summarize_markdown_table(payload, task))
    saved = plot_benchmark(args.results_json, args.out)
    print("\nSaved plots:", [str(p) for p in saved])


if __name__ == "__main__":
    main()
