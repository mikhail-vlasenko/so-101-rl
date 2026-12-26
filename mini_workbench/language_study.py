"""Run the fixed seed grid, then evaluate the final frozen networks.

The only online evaluation is the training-vocabulary gate probe. Each test
family reuses identical layouts across prompt variants and runs. Report counts
so first-contact failures and second-contact failures can be separated.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path

import torch
from torch import Tensor
from torch.nn.functional import normalize

from mini_workbench.language_desk import MARK_START, Scene, contact, near, reset
from mini_workbench.language_goals import (
    ALIAS,
    COLORS,
    COVERED,
    GOALS,
    MARKS,
    NOVEL,
    SEEN,
    Goal,
    load_cache,
)
from mini_workbench.language_train import (
    GENERIC,
    JOINT,
    TRAIN,
    Policy,
    Setting,
    rollout,
    train,
)

SEEDS = (41, 42, 43, 44, 45)
SETTINGS = [
    Setting(f, g, d) for f, g, d in product(("concat", "film"), (False, True), (0.0, 0.15, 0.35))
]
SETTINGS.append(Setting("film", False, 0.0, random_text=True))
# Follow up on implicit retrieval failures in the original grid.
SETTINGS.extend(
    Setting("concat", True, 0.15, preview=p, generic=g)
    for p, g in ((False, True), (True, False), (True, True))
)
CONFIRM = [Setting("concat", True, 0.15, preview=p) for p in (False, True)]
FRESH_SEEDS = (71, 72, 73, 74, 75)
UPDATES = 600
LAYOUTS = 64


def probes():
    for verb in JOINT:
        yield "L0", verb, "seen", TRAIN[verb], SEEN
        yield "L1", verb, "new", TRAIN[verb], NOVEL
        if verb not in ("open", "drop"):
            yield "alias", verb, "color", TRAIN[verb], (ALIAS,)
    for verb in ("place", "retrieve", "access"):
        pool = torch.tensor(
            [i for i, g in enumerate(GOALS) if g.verb == verb and g.split != "train"]
        )
        level = GOALS[int(pool[0])].split
        yield level, verb, "outcome", pool, SEEN[::2]
        yield level, verb, "explicit", pool, SEEN[1::2]
        yield level, verb, "new", pool, NOVEL
        if verb in COVERED:
            # Keep the covered worlds but remove every linguistic cue to the
            # precondition. The generic command now requires an extra move.
            yield level, verb, "implicit", pool, SEEN


def swap_cover(scene: Scene) -> None:
    """Corrupt perception only. Swap one random inside and outside item."""
    inside = scene.features[:, :, -1]
    items = scene.features[:, :, : len(COLORS)].sum(2).bool()
    ranks = torch.rand_like(inside)
    remove = ranks.masked_fill(~inside.bool(), -1).argmax(1)
    add = ranks.masked_fill(~items | inside.bool(), -1).argmax(1)
    rows = torch.arange(len(items))
    inside[rows, remove] = 0
    inside[rows, add] = 1


@torch.inference_mode()
def evaluate(policy: Policy, vectors: Tensor) -> list[dict]:
    policy.eval()
    counts = []
    for level, verb, style, pool, variants in probes():
        ids = pool.repeat_interleave(LAYOUTS)
        commands = GENERIC[ids] if style == "implicit" else ids
        totals = {"n": 0, "first": 0, "success": 0, "direct": 0, "wrong_jaw": 0, "wrong_site": 0}
        if style == "implicit":
            totals.update(paired=0, swapped=0)
        for variant in variants:
            torch.manual_seed(801 + int(pool[0]))
            desk = reset(ids)
            text = vectors[commands, variant]
            action, first, nxt, success = rollout(policy, desk, text)
            target = torch.where(desk.two_moves[:, None], desk.second, desk.first)
            final = torch.where(desk.two_moves[:, None], nxt, action)
            attempted = first | ~desk.two_moves
            on_site = near(final, target[:, :2])
            totals["n"] += len(ids)
            totals["first"] += int(first.sum())
            totals["success"] += int(success.sum())
            totals["direct"] += int((desk.two_moves & near(action, target[:, :2])).sum())
            totals["wrong_jaw"] += int((attempted & on_site & ~success).sum())
            totals["wrong_site"] += int((attempted & ~on_site).sum())
            if style == "implicit":
                # Require both moves when blocked and immediate contact on
                # the identical open layout, then stress the cover estimate.
                desk.scene.closed.zero_()
                immediate, _ = contact(policy(desk.scene, text), desk.second)
                totals["paired"] += int((immediate & success).sum())
                desk.scene.closed.fill_(True)
                swap_cover(desk.scene)
                totals["swapped"] += int(rollout(policy, desk, text)[-1].sum())
        counts.append(dict(level=level, verb=verb, style=style, **totals))
    return counts


@torch.inference_mode()
def all_trays(policy: Policy, vectors: Tensor) -> float:
    """Change only the tray name on each L2 scene, requiring all three drops."""
    pool = [g for g in GOALS if g.split == "L2"]
    torch.manual_seed(987)
    ids = torch.tensor([GOALS.index(g) for g in pool]).repeat_interleave(LAYOUTS)
    desk = reset(ids)
    good = torch.ones(len(ids), dtype=torch.bool)
    for mark in range(len(MARKS)):
        commands = torch.tensor([GOALS.index(Goal("place", g.color, g.shape, mark)) for g in pool])
        text = vectors[commands.repeat_interleave(LAYOUTS), 0]
        hit, _ = contact(policy(desk.scene, text), desk.first)
        rows = torch.where(hit)[0]
        scene = desk.advance(rows)
        action = policy(scene, text[rows])
        site = scene.features[:, :, MARK_START + mark].bool()
        goal = torch.cat((scene.xy[site], -torch.ones(len(rows), 1)), 1)
        good &= hit
        good[rows] &= contact(action, goal)[0]
    return good.float().mean().item()


def geometry(vectors: Tensor) -> dict:
    """Cosines against a canonical seen placement and PCA energy on training text."""
    ids = TRAIN["place"]
    anchor = vectors[ids, 0]
    other = []
    for i in ids:
        g = GOALS[i]
        other.append(
            next(
                j for j in ids if GOALS[j].color == g.color and GOALS[j].shape == g.shape and j != i
            )
        )
    train_text = vectors[torch.cat(list(TRAIN.values())), : len(SEEN)].flatten(0, 1)
    energy = torch.linalg.svdvals(train_text - train_text.mean(0)).square()
    return {
        "paraphrase": float((anchor * vectors[ids, NOVEL[0]]).sum(1).mean()),
        "change_tray": float((anchor * vectors[other, 0]).sum(1).mean()),
        "pc2": float(energy[:2].sum() / energy.sum()),
    }


def run(job: tuple[Setting, int]) -> tuple[dict, list[dict]]:
    torch.set_num_threads(1)
    setting, seed = job
    vectors = torch.from_numpy(load_cache())
    if setting.random_text:
        generator = torch.Generator().manual_seed(314)
        vectors = normalize(torch.randn(vectors.shape, generator=generator), dim=-1)
    policy, unlock, history = train(setting, seed, vectors, UPDATES)
    key = dict(seed=seed, **asdict(setting))
    reached = next((r for r in history if r["joint"] >= 0.9), None)
    summary = dict(
        **key,
        unlock=unlock,
        moves=history[-1]["moves"],
        step90=reached["step"] if reached else None,
        moves90=reached["moves"] if reached else None,
        mean_joint=sum(r["joint"] for r in history) / len(history),
        peak_atomic=max(r["atomic"] for r in history),
        final_atomic=history[-1]["atomic"],
        final_joint=history[-1]["joint"],
    )
    with torch.inference_mode():
        projected = normalize(policy.project(vectors), dim=-1)
        for space, values in (("input", vectors), ("projected", projected)):
            for name, value in geometry(values).items():
                summary[f"{space}_{name}"] = value
    summary["all_trays"] = all_trays(policy, vectors)
    return summary, [{**key, **r} for r in evaluate(policy, vectors)]


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("research"))
    args = parser.parse_args()
    summaries, results = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [*product(SETTINGS, SEEDS), *product(CONFIRM, FRESH_SEEDS)]
        for summary, rows in pool.map(run, jobs):
            summaries.append(summary)
            results.extend(rows)
            print(len(summaries), summary, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "language_runs.csv", summaries)
    write(args.out / "language_eval.csv", results)


if __name__ == "__main__":
    main()
