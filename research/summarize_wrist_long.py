"""Paired first-hold curves and per-start differences for long GRU training."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from research.summarize_wrist_factorial import paired


def summarize(root, seed):
    dest = root/"gru-reopen"/f"retry_{seed}"
    scores = {}
    reference = None
    curves = {}
    for run, weights, name in (("gru-ten", "initial", "Original"),
                               ("gru-ten", "final", "Longer PPO"),
                               ("gru-reopen", "initial", "Imitation"),
                               ("gru-reopen", "final", "Imitation + PPO")):
        modes = ["policy", "recovery"]
        if run == "gru-reopen" and weights == "final":
            modes.append("reset")
        for mode in modes:
            path = root/run/f"retry_{seed}"/f"{weights}-{mode}.npz"
            with np.load(path) as arrays:
                data = dict(arrays)
            if reference is None:
                reference = data
            for key in ("initial", "half"):
                np.testing.assert_array_equal(reference[key], data[key])
            label = f"{name} / {mode}"
            row = {k: int(v.sum()) for k, v in data.items() if v.dtype == bool}
            row["n"] = len(data["ten"])
            row["vs_original_unassisted"] = paired(reference["ten"], data["ten"])
            scores[label] = row
            curves[name, mode] = data["hold_time"]
    (dest/"comparison.json").write_text(json.dumps(scores, indent=2, allow_nan=False)+"\n")
    fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
    ax.set_title(f"First confirmed lift across {len(reference['ten']):,} matched starts",
                 loc="left", fontsize=15, pad=15, weight="bold")
    for name, mode, label, color, style in (
        ("Original", "policy", "Original GRU", "#637081", "-"),
        ("Longer PPO", "policy", "10 s PPO", "#d47627", "--"),
        ("Imitation + PPO", "policy", "10 s PPO with reopening demonstrations", "#007669", "-"),
        ("Original", "recovery", "Original GRU with scripted recovery", "#6852ad", ":"),
    ):
        t = curves[name, mode]
        times = np.sort(t[(t > 0) & (t <= 10)])
        rate = 100*np.arange(1, len(times)+1)/len(t)
        ax.step(np.r_[0, times, 10], np.r_[0, rate, rate[-1]], where="post",
                label=f"{rate[-1]:.1f}%   {label}", color=color, lw=2.3, ls=style)
    ax.axvline(3.2, color="#919ca9", lw=1, ls="--")
    ax.text(3.3, 5, "Previous cutoff", color="#637081", fontsize=9)
    ax.set(xlim=(0, 10), ylim=(0, 90), xticks=[0, 1, 2, 3.2, 4, 5, 6, 7, 8, 9, 10],
           ylabel="Starts with a confirmed lift (%)", xlabel="Elapsed time (s)")
    ax.grid(axis="y", color="#e4e9ee")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    fig.savefig(dest/"first-hold.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    summarize(args.root, args.seed)
