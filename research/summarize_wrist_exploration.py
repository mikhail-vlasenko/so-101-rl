"""Aggregate frozen-policy rollouts. Average noise draws within each start first."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from research.summarize_wrist_factorial import paired

SCALES = (1, 3, 6)
CORRELATIONS = (0., .9)


def read(paths):
    rows = []
    for path in paths:
        with np.load(path) as arrays:
            rows.append(dict(arrays))
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]}


def summarize(folder):
    base = read([folder/"baseline.npz"])
    win = base["ten"][0]
    empty = base["empty"][0]
    miss = empty & ~win
    results = dict(starts=len(win), empty=int(empty.sum()), failed_empty=int(miss.sum()))
    for mode in ("full", "miss"):
        report = {}
        seeds = None
        independent = {}
        for tag in ["baseline"] + [f"{s}-{rho}" for rho in CORRELATIONS for s in SCALES]:
            if tag == "baseline":
                x = base
            else:
                paths = sorted(folder.glob(f"{mode}-{tag}-*.npz"))
                draws = [p.stem.split("-")[-1] for p in paths]
                if not draws or (seeds is not None and seeds != draws):
                    raise ValueError(f"Incomplete sweep for {mode} at {tag}")
                seeds = draws
                x = read(paths)
            success = x["ten"]
            lifts = success.mean(0)
            row = dict(draws=len(success), short=x["short"].mean(), ten=lifts.mean(),
                       paired=paired(win, lifts), lost_per_draw=(1-lifts[win]).sum(),
                       new_per_draw=lifts[~win].sum(), retry_lifts_per_draw=x["recovered"].sum(1).mean(),
                       table=(x["peak_n"] > 0).mean(), peak_p95_n=float(np.percentile(x["peak_n"], 95)),
                       solver_limit=x["solver_limit"].mean(),
                       distinct_wins=int(success.any(0).sum()))
            if mode == "miss":
                np.testing.assert_array_equal(success[:, ~empty], np.broadcast_to(win[~empty], success[:, ~empty].shape))
                gains = success[:, miss]
                clean = ~(x["solver_limit"][:, miss] | base["solver_limit"][:, miss])
                row.update(continuations=gains.size, gained=int(gains.sum()),
                           distinct=int(gains.any(0).sum()), reopened=x["retry"][:, miss].mean(),
                           reopened_then_lifted=int(x["recovered"][:, miss].sum()),
                           gained_no_limits=int(gains[clean].sum()), pairs_no_limits=int(clean.sum()),
                           lost=int((~success[:, empty & win]).sum()),
                           table_on_miss=(x["peak_n"][:, miss] > 0).mean())
            if tag != "baseline":
                scale, rho = tag.split("-")
                score = lifts if mode == "full" else lifts[miss]
                if float(rho) == 0:
                    independent[scale] = score
                else:
                    row["vs_independent"] = paired(independent[scale], score)
            report[tag] = row
        results[mode] = report
    (folder/"summary.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    return results


def chart(results, folder):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.subplots_adjust(left=.07, right=.97, top=.69, bottom=.22, wspace=.23)
    dark = "#172942"
    fig.text(.07, .90, "When should the arm explore?", color=dark, weight="bold", fontsize=18)
    fig.text(.07, .83, "Frozen wrist GRU    /    10-second lift    /    Matched starts    /    RTX 4090",
             color="#52607a", fontsize=11)
    for ax, title in [(left, "Noise from the start"), (right, "Noise only after an empty closure")]:
        ax.set_title(title, fontsize=12, color=dark, loc="left", weight="bold", pad=12)
        ax.set_xticks(range(len(SCALES)), [f"{s}×" for s in SCALES])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=dark)
        ax.grid(axis="y", color="#e2e8ef")
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter("{x:.0f}%")
    ref = results["full"]["baseline"]["ten"]*100
    left.axhline(ref, color=dark, linestyle="--", linewidth=1.2, label=f"Mean action ({ref:.1f}%)")
    for i, (rho, color, label) in enumerate(zip(CORRELATIONS, ("#3763ce", "#05816f"),
                                              ("Independent", "Persistent (ρ = 0.9)"), strict=True)):
        tags = [f"{s}-{rho}" for s in SCALES]
        episodes = [100*results["full"][tag]["ten"] for tag in tags]
        after = [results["miss"][tag] for tag in tags]
        gains = [100*r["gained"]/r["continuations"] for r in after]
        for ax, data in ((left, episodes), (right, gains)):
            bars = ax.bar(np.arange(len(tags))+(i-.5)*.37, data, .34, color=color, label=label)
            if ax is left:
                ax.bar_label(bars, fmt="%.1f", fontsize=10, padding=-23, color="white")
            else:
                ax.bar_label(bars, fmt="%.1f", fontsize=10, padding=3, color=dark)
    for ax in (left, right):
        ax.set_ylim(0, ax.get_ylim()[1]*1.17)
    left.set_xlabel(f"Lift rate across {results['starts']:,} starts", labelpad=8)
    right.set_xlabel(f"Recovery rate across {results['failed_empty']} baseline misses", labelpad=8)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(.5, .012))
    fig.savefig(folder/"exploration.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    results = summarize(folder)
    chart(results, folder)
    print(json.dumps(results, indent=2))
