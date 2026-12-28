"""Validate run identities, event denominators and coverage before publication.

Join tables on the run directory name. The training seed is the experimental
unit. Layouts repeat across goals and evaluations share starting states.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .audit import STRESS
from .checks import read
from .commands import COLOR_TASKS, COMMANDS, PLACE, ROOT, SIDE_TASKS
from .runs import CONFIRM_SEEDS, HIDDEN_BLOCKS, INTEGRATION_SEEDS, jobs, write

BLOCKS = (
    "state",
    "language",
    "ladder",
    "camera",
    "fusion",
    "grounded",
    "recovery",
    "overview",
    "trays",
    "pixels",
    "footprint",
    "crop",
    "direct",
    "confirm",
    "optics",
    "history",
    "validation",
    "integration",
    "timing",
)
# Preserve the original measurements referenced by the pre-fix report.
OUT = Path("research/transfer_fixed")


def reduce_rows(rows: list[dict]) -> dict:
    keys = (
        "n",
        "win",
        "first_win",
        "grasp",
        "lift",
        "halfway",
        "opposite",
        "center",
        "over",
        "released",
        "wrong",
        "shove",
        "empty",
        "retry_win",
    )
    return {k: sum(int(r[k]) for r in rows) for k in keys}


def training(path, cfg, seed):
    rows = read(path / "dev.csv")
    # Per-task and per-range tallies include the omission only at evaluation.
    ids = COLOR_TASKS if cfg.color else SIDE_TASKS
    expected = {(COMMANDS[i].name, str(far)) for i in ids for far in (0, 1)}
    if len(rows) != len(expected) or {(r["task"], r["far"]) for r in rows} != expected:
        raise ValueError(path)
    for row in rows:
        if int(row["n"]) != 64 or int(row["seed"]) != seed:
            raise ValueError(path)
        if not 0 <= int(row["first_win"]) <= int(row["win"]) <= int(row["n"]):
            raise ValueError(path)
        for k, v in asdict(cfg).items():
            if k in row and str(v) != row[k]:
                raise ValueError((path, k, v, row[k]))
    omit = COMMANDS[cfg.omit].name if cfg.omit >= 0 else ""
    seen = [r for r in rows if r["task"] != omit]
    held = [r for r in rows if r["task"] == omit]
    if len(held) != 2 * int(cfg.omit >= 0):
        raise ValueError(path)
    meta = {
        "run": path.name,
        "seed": seed,
        "split": "confirm" if seed in CONFIRM_SEEDS else "dev",
        **asdict(cfg),
        "omission": omit,
        "layouts": 128,
        "joint": int(rows[0]["joint"]),
    }
    if seed in INTEGRATION_SEEDS:
        meta["split"] = "integration"
    meta["start"] = int(rows[0]["start"]) if cfg.mastery else (0 if cfg.disturb else -1)
    placements = {c.name for c in COMMANDS if c.verb == PLACE}
    for name, group in (("seen", seen), ("held", held)):
        tally = reduce_rows(group)
        for k, v in tally.items():
            meta[f"{name}_{k}"] = v
        for label, test in (
            ("near", lambda r: r["far"] == "0"),
            ("far", lambda r: r["far"] == "1"),
            ("place", lambda r: r["task"] in placements),
        ):
            selected = reduce_rows([r for r in group if test(r)])
            meta[f"{name}_{label}_n"] = selected["n"]
            meta[f"{name}_{label}_win"] = selected["win"]
    tasks = [
        {"run": path.name, "task": r["task"], "far": r["far"], **reduce_rows([r])} for r in rows
    ]
    return meta, tasks


def checked_stress(path, cfg, seed):
    rows = read(path / "stress.csv")
    n = 128 if seed in CONFIRM_SEEDS else 64
    forms = 0 if cfg.language == "bits" else (2 if seed in CONFIRM_SEEDS else 1)
    if len(rows) != 2 * (len(STRESS) + 1 + forms):
        raise ValueError(path)
    for row in rows:
        count = int(row["n"])
        if count != n * (4 if row["family"] == "place" or cfg.color else 2):
            raise ValueError(path)
        if not 0 <= int(row["recovered"]) <= int(row["affected"]) <= count:
            raise ValueError(path)
        if int(row["baseline"]) + int(row["gained"]) - int(row["lost"]) != int(row["win"]):
            raise ValueError(path)
        yield {"run": path.name, **row}


def scenarios(path: Path, file: str, expected: set[str], n: int):
    rows = read(path / f"{file}.csv")
    if len(rows) != len(expected) or {r["scenario"] for r in rows} != expected:
        raise ValueError((path, file))
    for row in rows:
        if int(row["n"]) != n or not 0 <= int(row["win"]) <= n:
            raise ValueError((path, file))
        yield {"run": path.name, **row}


def archive():
    OUT.mkdir(parents=True, exist_ok=True)
    runs, stress, recall, probes, hidden = [], [], [], [], []
    commands, visibility, search, patches = [], [], [], []
    for block in BLOCKS:
        for path, cfg, seed in jobs(block):
            summary, counts = training(path, cfg, seed)
            runs.append(summary)
            commands.extend(counts)
            if block == "validation":
                paired = read(path / "patch.csv")
                if len(paired) != 6 or any(int(r["n"]) != 256 for r in paired):
                    raise ValueError(path)
                patches.extend({"run": path.name, **r} for r in paired)
                search.extend(scenarios(path, "search", {"edge", "suppressed"}, 512))
            if (
                block in ("confirm", "optics")
                and cfg.omit >= 0
                and cfg.language == "bits"
                and cfg.fusion == "dual"
            ):
                visibility.extend(
                    scenarios(
                        path,
                        "visibility",
                        {"narrow", "wide", "items revealed", "trays revealed"},
                        128,
                    )
                )
            if cfg.omit < 0:
                stress.extend(checked_stress(path, cfg, seed))
                if cfg.color and cfg.view == "wrist":
                    values = read(path / "memory.csv")
                    if len(values) != 4:
                        raise ValueError(path)
                    for row in values:
                        if (
                            not 0
                            <= 2 * int(row["both"])
                            <= int(row["correct"])
                            <= 2 * int(row["pairs"])
                        ):
                            raise ValueError(path)
                        recall.append({"run": path.name, **row})
            if block in HIDDEN_BLOCKS and cfg.color:
                hidden.extend(scenarios(path, "vanish", {"clean", "vanish"}, 512))
            if (cfg.omit < 0 and cfg.view in ("wrist", "pixels")) or (
                cfg.omit >= 0 and cfg.fusion == "dual" and cfg.language == "bits"
            ):
                values = read(path / "probe.csv")
                if len(values) != (5 if cfg.omit < 0 else 3):
                    raise ValueError(path)
                probes.extend({"run": path.name, **r} for r in values)
    if len({r["run"] for r in runs}) != len(runs):
        raise ValueError("Duplicate run identity")
    timing = read(ROOT / "timing.csv")
    if len(timing) != 560:
        raise ValueError("Incomplete timing analysis")
    direct = read(ROOT / "direct.csv")
    if len(direct) != 360:
        raise ValueError("Incomplete direct language check")
    verbs = read(ROOT / "verbs.csv")
    if len(verbs) != 480:
        raise ValueError("Incomplete verb follow-up")
    sustain = read(ROOT / "sustain.csv")
    if len(sustain) != 100:
        raise ValueError("Incomplete hold audit")
    joint = read(ROOT / "joint.csv")
    joint.extend(read(ROOT / "integration.csv"))
    retention = read(ROOT / "retention.csv")
    if len(joint) != 960 or len(retention) != 1080:
        raise ValueError("Incomplete follow-up")
    for r in joint + timing:
        if int(r["oracle"]) + int(r["gained"]) - int(r["lost"]) != int(r["win"]):
            raise ValueError(r)
    for name, rows in (
        ("timing", timing),
        ("direct", direct),
        ("verbs", verbs),
        ("sustain", sustain),
        ("joint", joint),
        ("retention", retention),
        ("runs", runs),
        ("stress", stress),
        ("recall", recall),
        ("hidden", hidden),
        ("commands", commands),
        ("visibility", visibility),
        ("search", search),
        ("patch", patches),
        ("probes", probes),
        ("language", read(ROOT / "roles.csv")),
    ):
        write(OUT / f"{name}.csv", rows)
    for name in ("parse", "adapt"):
        dev = read(ROOT / f"{name}.csv")
        fresh = read(ROOT / f"{name}_confirm.csv")
        if name == "adapt":
            for r in dev:
                r["rho"] = 0.0
        if (len(dev), len(fresh)) != ((600, 900) if name == "parse" else (50, 100)):
            raise ValueError(name)
        write(OUT / f"{name}.csv", dev + fresh)
    print(Counter(r["split"] for r in runs))


if __name__ == "__main__":
    archive()
