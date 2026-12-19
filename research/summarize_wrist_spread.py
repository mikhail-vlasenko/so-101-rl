"""Summarize final-checkpoint mean and stochastic rollouts on common starts."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf

from research.summarize_wrist_factorial import paired


def read_audit(path, window, parent_misses=None):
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
    if parent_misses is not None:
        lifted = parent_misses & x["ten"]
        metrics.update(parent_misses_lifted=int(lifted.sum()),
                       parent_misses_avoided=int((lifted & ~x["empty"]).sum()),
                       parent_misses_recovered=int((lifted & x["recovered"]).sum()))
    metrics.update(n=len(t), table=int((x["peak_n"] > 0).sum()),
                   peak_p95_n=float(np.percentile(x["peak_n"], 95)), windows=len(i),
                   std_before=before.mean(0).tolist(), std_after=after.mean(0).tolist(),
                   std_ratio=(after/before).mean(0).tolist(),
                   std_ratio_p95=np.percentile(after/before, 95, axis=0).tolist(),
                   std_ratio_max=(after/before).max(0).tolist(),
                   std_percentiles=np.percentile(std[live], [5, 50, 95], axis=0).tolist())
    return metrics, x["ten"], x["recovered"]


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


def wider_chart(report, dest):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    fig.subplots_adjust(left=.06, right=.97, top=.7, bottom=.22, wspace=.28)
    dark = "#172942"
    fig.text(.06, .9, "Does a wider start teach the GRU to recover?", color=dark, weight="bold", fontsize=17)
    n = report["parent"]["n"]
    levels = report["multipliers"]
    fig.text(.06, .82, f"{n:,} matched starts   /   10-second lift   /   Persistent noise during training",
             color="#52607a", fontsize=11)
    for ax, title, mode, key in zip(axes, ("Sampled recoveries", "Mean-action recoveries", "Mean-action lifts"),
                                    ("sample", "mean", "mean"), ("recovered", "recovered", "ten"), strict=True):
        ax.set_title(title, fontsize=11, color=dark, loc="left", weight="bold", pad=12)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=dark)
        ax.grid(axis="y", color="#e2e8ef")
        ax.set_xticks(range(len(levels)), [f"{m}×" for m in levels])
        factor = 100/n if key == "ten" else 1
        if mode == "mean":
            ax.axhline(report["parent"][key]*factor, color=dark, linestyle="--", linewidth=1.2, label="Parent")
        if key == "ten":
            ax.yaxis.set_major_formatter("{x:.1f}%")
        for kind, color in (("global", "#3763ce"), ("adaptive", "#05816f")):
            data = factor*np.array([[r[mode][key] for r in report["runs"][f"{kind}-ar-{m}x"]] for m in levels])
            x = np.arange(len(levels))+(-.04 if kind == "global" else .04)
            ax.vlines(x, data.min(1), data.max(1), color=color)
            ax.plot(x, data.mean(1), "o-", color=color, label=kind.title())
        ax.set_xlim(-.35, len(levels)-.65)
    axes[1].set_xlabel("Initial spread multiplier, ranges across training seeds", labelpad=10)
    fig.legend(*axes[2].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=3)
    fig.savefig(dest/"spread.png", dpi=150)
    plt.close(fig)


def summarize(root, audit, seeds, multipliers=()):
    folder = root/f"audit_{audit}"
    names = ("global", "adaptive", "global-ar", "adaptive-ar")
    if multipliers:
        names = [f"{kind}-ar-{m}x" for m in multipliers for kind in ("global", "adaptive")]
    cfg = OmegaConf.load(root/str(seeds[0])/names[0]/"config.yaml")
    window = cfg.episode_ticks//10
    parent, ref, _ = read_audit(folder/"parent.npz", window)
    with np.load(folder/"parent.npz") as original:
        parent_misses = original["empty"] & ~ref
    parent["failed_after_empty"] = int(parent_misses.sum())
    result = dict(eval_seed=audit, training_seeds=seeds, parent=parent, runs={}, contrasts={},
                  multipliers=multipliers)
    wins = {}
    for name in names:
        rows, trials = [], []
        for seed in seeds:
            log = (root/str(seed)/name/"train.jsonl").read_text().splitlines()
            assert len(log) == cfg.updates
            history = [json.loads(line) for line in log]
            row = dict(seed=seed, steps=history[-1]["steps"], seconds=history[-1]["seconds"],
                       first_std=history[0]["std"], last_std=history[-1]["std"],
                       avg_kl=np.mean([x["kl"] for x in history]))
            recoveries = {}
            for mode in ("mean", "sample"):
                path = folder/f"{seed}-{name}-{mode}.npz"
                row[mode], success, recoveries[mode] = read_audit(path, window, parent_misses)
                if mode == "mean":
                    trials.append(success)
            row["recovered_in_both"] = int((recoveries["mean"] & recoveries["sample"]).sum())
            row["sample_recovery_mean_lift"] = int((trials[-1] & recoveries["sample"]).sum())
            rows.append(row)
        wins[name] = np.stack(trials)
        result["runs"][name] = rows
    if multipliers:
        comparisons = [(f"{kind}-ar-{m}x", f"{kind}-ar-1x") for kind in ("global", "adaptive")
                       for m in multipliers if m != 1]
        comparisons.extend((f"adaptive-ar-{m}x", f"global-ar-{m}x") for m in multipliers)
    else:
        comparisons = [("global", "parent"), ("adaptive", "global"), ("adaptive-ar", "global-ar"),
                       ("adaptive-ar", "adaptive"), ("global-ar", "global")]
    wins["parent"] = ref
    for new, old in comparisons:
        name, a, b = f"{new} vs {old}", wins[old], wins[new]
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
    parser.add_argument("--initial-spreads", type=int, nargs="+", default=())
    args = parser.parse_args()
    if args.initial_spreads and 1 not in args.initial_spreads:
        parser.error("Include the 1x control for paired comparisons")
    report = summarize(args.root, args.audit, args.seeds, sorted(args.initial_spreads))
    draw = wider_chart if args.initial_spreads else chart
    draw(report, args.root/f"audit_{args.audit}")
    print("parent", report["parent"]["ten"], report["parent"]["recovered"])
    for arm, runs in report["runs"].items():
        for r in runs:
            m = r["mean"]
            print(arm, r["seed"], m["short"], m["ten"], m["recovered"], m["table"],
                  np.round(m["std_ratio"], 3), r["sample"]["ten"], r["sample"]["recovered"])
    print(json.dumps(report["contrasts"], indent=2))
