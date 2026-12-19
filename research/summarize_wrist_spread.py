"""Summarize final-checkpoint mean and stochastic rollouts on common starts."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf

from research.summarize_wrist_factorial import paired


def read_audit(path, window):
    with np.load(path) as arrays:
        x = dict(arrays)
    # The first command following an empty tick e has zero-based index e.
    # Measure equal windows on both sides and exclude post-success frames.
    std = x["spread"]
    t = x["empty_tick"]
    valid = (t >= window) & (t+window <= np.minimum(x["hold_tick"], len(std)))
    i = np.flatnonzero(valid)
    span = t[i, None]+np.arange(-window, window)
    around = std[span, i[:, None]].astype(float)
    before, after = around[:, :window].mean(1), around[:, window:].mean(1)
    live = np.arange(len(std))[:, None] < x["hold_tick"]
    metrics = {k: int(x[k].sum()) for k in ("short", "ten", "empty", "retry", "recovered", "solver_limit")}
    metrics.update(n=len(t), table=int((x["peak_n"] > 0).sum()),
                   peak_p95_n=float(np.percentile(x["peak_n"], 95)), windows=len(i),
                   std_before=before.mean(0).tolist(), std_after=after.mean(0).tolist(),
                   std_ratio=(after/before).mean(0).tolist(),
                   std_ratio_p95=np.percentile(after/before, 95, axis=0).tolist(),
                   std_ratio_max=(after/before).max(0).tolist(),
                   std_percentiles=np.percentile(std[live], [5, 50, 95], axis=0).tolist())
    return metrics, x["ten"]


def chart(report, dest):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.7), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=.08, right=.97, top=.69, bottom=.22, wspace=.28)
    dark = "#172942"
    fig.text(.08, .9, "Did the GRU learn to explore after a miss?", color=dark, weight="bold", fontsize=17)
    n = report["parent"]["n"]
    fig.text(.08, .83, f"{n:,} matched starts   /   10-second lift   /   Mean actions at evaluation",
             color="#52607a", fontsize=11)
    for ax, title in [(a, "Lift success by training seed"), (b, "Learned spread after vs. before a miss")]:
        ax.set_title(title, fontsize=11, color=dark, loc="left", weight="bold", pad=15)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=dark)
        ax.grid(axis="y", color="#e2e8ef")
        ax.set_axisbelow(True)
    a.axhline(100*report["parent"]["ten"]/n, color=dark, linestyle="--", linewidth=1.2, label="Parent")
    b.axhline(0, color=dark, linestyle="--", linewidth=1.2)
    for j, (suffix, color, label) in enumerate([("", "#3763ce", "Independent"),
                                                ("-ar", "#05816f", "Persistent")]):
        offset = (j-.5)*.32
        for i, arm in enumerate(("global", "adaptive")):
            rows = report["runs"][arm+suffix]
            rates = [100*r["mean"]["ten"]/n for r in rows]
            x = i+offset
            a.scatter(x+np.linspace(-.055, .055, len(rows)), rates, s=35, color=color,
                      label=label if i == 0 else None)
            a.hlines(np.mean(rates), x-.11, x+.11, color=color, linewidth=2)
        changes = 100*(np.array([r["mean"]["std_ratio"] for r in report["runs"]["adaptive"+suffix]])-1)
        x = np.arange(6)+offset
        b.vlines(x, changes.min(0), changes.max(0), color=color)
        b.scatter(x, changes.mean(0), s=32, color=color)
    a.set_xticks([0, 1], ["Global spread", "Adaptive spread"])
    a.set_xlim(-.48, 1.48)
    a.yaxis.set_major_formatter("{x:.1f}%")
    b.set_xticks(range(6), ["Pan", "Lift", "Elbow", "Flex", "Roll", "Jaw"])
    b.yaxis.set_major_formatter("{x:+.1f}%")
    a.set_xlabel("Bars show the average across training seeds", labelpad=10)
    b.set_xlabel("One-second windows, range across adaptive runs", labelpad=10)
    fig.legend(*a.get_legend_handles_labels(), frameon=False, loc="lower center", ncol=3)
    fig.savefig(dest/"spread.png", dpi=150)
    plt.close(fig)


def summarize(root, audit, seeds):
    folder = root/f"audit_{audit}"
    names = ("global", "adaptive", "global-ar", "adaptive-ar")
    cfg = OmegaConf.load(root/str(seeds[0])/names[0]/"config.yaml")
    window = cfg.episode_ticks//10
    parent, ref = read_audit(folder/"parent.npz", window)
    result = dict(eval_seed=audit, training_seeds=seeds, parent=parent, runs={}, contrasts={})
    wins = {}
    for name in names:
        rows, trials = [], []
        for seed in seeds:
            log = (root/str(seed)/name/"train.jsonl").read_text().splitlines()
            assert len(log) == cfg.updates
            history = [json.loads(line) for line in log]
            row = dict(seed=seed, steps=history[-1]["steps"], seconds=history[-1]["seconds"],
                       avg_kl=np.mean([x["kl"] for x in history]))
            for mode in ("mean", "sample"):
                row[mode], success = read_audit(folder/f"{seed}-{name}-{mode}.npz", window)
                if mode == "mean":
                    trials.append(success)
            rows.append(row)
        wins[name] = np.stack(trials)
        result["runs"][name] = rows
    for name, a, b in [("global vs parent", ref, wins["global"]),
                       ("adaptive vs global", wins["global"], wins["adaptive"]),
                       ("adaptive-ar vs global-ar", wins["global-ar"], wins["adaptive-ar"]),
                       ("adaptive-ar vs adaptive", wins["adaptive"], wins["adaptive-ar"]),
                       ("global-ar vs global", wins["global"], wins["global-ar"])]:
        diff = b.astype(float)-a
        result["contrasts"][name] = dict(by_seed=diff.mean(1).tolist(),
            over_starts=paired(np.zeros_like(ref), diff.mean(0)))
    (folder/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--audit", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    report = summarize(args.root, args.audit, args.seeds)
    chart(report, args.root/f"audit_{args.audit}")
    print("parent", report["parent"]["ten"], report["parent"]["recovered"])
    for arm, runs in report["runs"].items():
        for r in runs:
            m = r["mean"]
            print(arm, r["seed"], m["short"], m["ten"], m["recovered"], m["table"],
                  np.round(m["std_ratio"], 3), r["sample"]["ten"], r["sample"]["recovered"])
    print(json.dumps(report["contrasts"], indent=2))
