"""Paired credit-assignment effects, holding the trained policies fixed.

Report the two evaluation sets separately. Within each set, average over
training seeds for each start before estimating paired intervals.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from research.summarize_wrist_factorial import paired


def read(path):
    with np.load(path) as x:
        return dict(short=x["short"], ten=x["ten"], recovered=x["recovered"],
                    no_empty_lift=x["ten"] & ~x["empty"],
                    late_lift=x["ten"] & ~x["short"],
                    empty=x["empty"], reopened=x["retry"], table=x["peak_n"] > 0,
                    peak_n=x["peak_n"], solver_limit=x["solver_limit"])


def summarize(folder, grid):
    report = {}
    for mode in ("mean", "sample"):
        group = {}
        for name in grid["settings"]:
            rows = [read(folder/f"{s}-{name}-{mode}.npz") for s in grid["seeds"]]
            group[name] = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
        # A sensitivity check only. Hitting a solver limit depends on the
        # trajectory, including the part replayed after its first successful hold.
        clean = ~np.logical_or.reduce([m["solver_limit"] for m in group.values()])
        report[mode] = {}
        for name, metrics in group.items():
            row = {k: v.sum(1).tolist() for k, v in metrics.items() if k != "peak_n"}
            row["peak_p95_n"] = np.percentile(metrics["peak_n"], 95, axis=1).tolist()
            row["n"] = metrics["ten"].shape[1]
            row["lift_rate"] = metrics["ten"].mean()
            row["matched_clean_starts"] = clean.sum(1).tolist()
            row["matched_clean_lifts"] = (metrics["ten"] & clean).sum(1).tolist()
            row["recovery_rate"] = metrics["recovered"].mean()
            row["table_rate"] = metrics["table"].mean()
            row["vs_baseline"] = {}
            for key in ("ten", "short", "late_lift", "no_empty_lift", "recovered", "empty", "table"):
                before = group["baseline"][key].mean(0)
                row["vs_baseline"][key] = paired(before, metrics[key].mean(0))
            report[mode][name] = row
    return report


def plot(result, dest):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.65))
    fig.subplots_adjust(left=.065, right=.97, top=.7, bottom=.22, wspace=.28)
    dark = "#172942"
    fig.text(.065, .9, "Does longer credit assignment improve the grasp?", color=dark, weight="bold", fontsize=17)
    grid = result["settings"]
    styles = {"baseline": ("Base", "#64748b"), "gamma": ("γ ↑", "#714cca"),
              "lambda": ("λ ↑", "#2864cb"), "both": ("Both", "#06856b")}
    names = [name for name in styles if name in grid]
    labels, colors = zip(*(styles[name] for name in names), strict=True)
    primary = next(iter(result["audits"].values()))["mean"]
    n = primary["baseline"]["n"]
    fig.text(.065, .825, f"{n:,} matched starts per set   /   6× adaptive exploration   /   Mean actions at evaluation",
             color="#52607a", fontsize=11)
    for ax, title in zip(axes, ("Direct reward weight", "Lift by 10 seconds", "Recovered lifts per set"), strict=True):
        ax.set_title(title, fontsize=11, color=dark, loc="left", weight="bold", pad=12)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=dark)
        ax.grid(axis="y", color="#e2e8ef")
        ax.set_axisbelow(True)
    ticks = np.arange(76)
    for i, name in enumerate(names):
        gamma, lam = grid[name]
        axes[0].plot(ticks/15, 100*(gamma*lam)**ticks, color=colors[i], label=labels[i])
        for ax, key in zip(axes[1:], ("ten", "recovered"), strict=True):
            for j, audit in enumerate(result["audits"].values()):
                m = audit["mean"][name]
                values = np.array(m[key])*(100/m["n"] if key == "ten" else 1)
                x = i+(j-(len(result["audits"])-1)/2)*.24
                ax.vlines(x, values.min(), values.max(), color=colors[i], lw=1.5)
                ax.scatter(x, values.mean(), s=46, edgecolor=colors[i],
                           facecolor=colors[i] if j == 0 else "white", zorder=3)
    axes[0].set_xlabel("Reward delay (seconds)", labelpad=10)
    axes[0].legend(frameon=False, fontsize=9, ncol=2)
    for ax in axes[:2]:
        ax.yaxis.set_major_formatter("{x:.0f}%")
    for ax in axes[1:]:
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-.48, len(labels)-.52)
    fig.text(.39, .07, "Filled = fresh starts      Open = previous starts      Lines span the training seeds", fontsize=10, color=dark)
    fig.savefig(dest/"credit.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fresh", type=int, required=True)
    parser.add_argument("--previous", type=int, required=True)
    args = parser.parse_args()
    grid = json.loads((args.root/"grid.json").read_text())
    if args.fresh == args.previous:
        parser.error("Supply two different evaluation seeds")
    result = grid | {"audits": {}}
    for audit in (args.fresh, args.previous):
        result["audits"][audit] = summarize(args.root/f"audit_{audit}", grid)
        for name, m in result["audits"][audit]["mean"].items():
            print(audit, name, m["ten"], m["recovered"], m["vs_baseline"]["ten"])
    (args.root/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    plot(result, args.root)
