"""Cross-check published transfer counts without weights or encoder downloads."""

from collections import Counter
from pathlib import Path

from mini_workbench.transfer.archive import BLOCKS, OUT
from mini_workbench.transfer.checks import read
from mini_workbench.transfer.commands import COMMANDS
from mini_workbench.transfer.runs import jobs

DATA = Path(__file__).resolve().parents[2] / OUT


def test_every_trained_network_has_the_right_omission_and_denominators():
    runs = read(DATA / "runs.csv")
    expected = {p.name: cfg for block in BLOCKS for p, cfg, _ in jobs(block)}
    assert len(runs) == len(expected)
    assert {r["run"] for r in runs} == set(expected)
    wins = Counter()
    total = Counter()
    for row in read(DATA / "commands.csv"):
        key = row["run"]
        cfg = expected[key]
        held = cfg.omit >= 0 and row["task"] == COMMANDS[cfg.omit].name
        wins[key, held] += int(row["win"])
        total[key, held] += int(row["n"])
    for run in runs:
        key = run["run"]
        for field, held in (("seen", False), ("held", True)):
            assert int(run[field + "_n"]) == total[key, held]
            assert int(run[field + "_win"]) == wins[key, held]
        assert total[key, True] == (int(run["layouts"]) if expected[key].omit >= 0 else 0)
        assert total[key, False] + total[key, True] == int(run["layouts"]) * (
            8 if expected[key].color else 6
        )


def test_joint_clean_trials_repeat_the_frozen_reader_on_the_same_layouts():
    published = {
        (r["parent"], r["form"]): (r["n"], r["win"])
        for r in read(DATA / "parse.csv")
        if r["decoder"] == "bge" and r["partial"] == "12" and r["form"] in ("6", "7")
    }
    paired = {
        (r["run"], r["form"]): (r["n"], r["win"])
        for r in read(DATA / "joint.csv")
        if r["scenario"] == "clean" and r["run"].startswith("confirm-")
    }
    assert paired and paired == published


def test_decoy_control_reconstructs_aggregate_score_per_policy():
    totals = Counter()
    for r in read(DATA / "patch.csv"):
        if r["scenario"] == "decoy":
            totals[r["run"]] += int(r["win"])
    probes = {
        r["run"]: int(r["win"])
        for r in read(DATA / "probes.csv")
        if r["scenario"] == "decoy" and r["run"].startswith("validation-")
    }
    assert probes and dict(totals) == probes


def test_timing_controls_reproduce_the_original_joint_comparison():
    def comparison(file):
        return {
            (r["run"], r["form"], r["scenario"]): r
            for r in read(DATA / file)
            if r["run"].startswith(
                ("integration-08-", "integration-09-", "integration-10-", "integration-11-")
            )
            and r["scenario"] in ("clean", "delay", "slip")
        }

    baseline = comparison("joint.csv")
    assert baseline and baseline == comparison("timing.csv")


def test_no_tray_exposures_or_recoveries_without_a_destination():
    other = [
        r for r in read(DATA / "stress.csv") if r["stress"] == "tray" and r["family"] == "other"
    ]
    assert other
    assert all(int(r["affected"]) == int(r["recovered"]) == 0 for r in other)
    assert all(int(r["win"]) == int(r["baseline"]) for r in other)


def test_contact_reference_reproduces_corrected_drop_counts():
    from research.transfer_contact import OUT as contact

    directory = Path(__file__).resolve().parents[2] / contact
    reference = {
        r["run"]: (r["seed"], r["omission"])
        for r in read(DATA / "runs.csv")
        if r["run"].startswith("integration-") and r["auxiliary"] == "True"
    }
    current = {
        r["run"]: (r["seed"], r["withheld"])
        for r in read(directory / "runs.csv")
        if r["treatment"] == "fixed"
    }

    def rates(folder, models):
        return {
            (*models[r["run"]], r["form"], r["condition"], r["layout"]): (
                r["win40"],
                r["affected"],
                r["after40"],
            )
            for r in read(folder / "deadlines.csv")
            if r["run"] in models and r["condition"] != "sensor"
        }

    expected = rates(DATA, reference)
    assert len(expected) == 20 * 2 * 3 * 2
    assert rates(directory, current) == expected


def test_late_drops_cannot_inflate_the_conditional_recovery_rate():
    from research.transfer_contact import OUT as contact

    directory = Path(__file__).resolve().parents[2] / contact
    for folder in (DATA, directory):
        for row in read(folder / "deadlines.csv"):
            assert 0 <= int(row["after28"]) <= int(row["after40"]) <= int(row["affected"])
            assert int(row["affected"]) <= int(row["n"])
            assert int(row["recovered40"]) <= int(row["regained40"]) <= int(row["affected"])
