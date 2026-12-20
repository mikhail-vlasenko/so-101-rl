"""Wrist trial event times, success summaries and matched comparisons."""
import numpy as np
import torch


def first_event(mask):
    """First one-based row per world, or one past the trace for no event."""
    return torch.where(mask.any(0), mask.int().argmax(0)+1, len(mask)+1)


def hold_events(high, required):
    """Continuous holds in physics substeps, including mid-tick completions.

    Return the first completion step, longest streak and end-of-trial hold.
    A later release changes retention without erasing a completed hold.
    """
    steps = torch.arange(1, len(high)+1, device=high.device, dtype=torch.int)[:, None]
    streak = steps - torch.where(high, 0, steps).cummax(0).values
    return first_event(streak >= required), streak.amax(0), streak[-1] >= required


def jaw_events(jaw, grip, empty_rad):
    """First empty closure and subsequent reopening in one-based control ticks."""
    ticks = torch.arange(1, len(jaw)+1, device=jaw.device)[:, None]
    loaded = grip.reshape(len(jaw), -1, jaw.size(1)).any(1)
    empty = first_event((jaw < empty_rad) & ~loaded)
    retry = first_event((ticks > empty) & (jaw > .1))
    return empty, retry


def sustained(mask, count):
    return mask.unfold(0, count, 1).all(-1)


def grasp_events(grip, high, first_hold, steps):
    # First attempt ends at first release after a loaded pinch lasting a full tick.
    acquired = sustained(grip, steps).cummax(0).values
    release_step = first_event(acquired & ~grip[steps-1:]) + steps - 1
    first = first_hold < release_step
    # Count a drop only after an opposed lift above target. Require loss of
    # loaded contact for an entire control interval to reject momentary gaps.
    drops = (sustained(~grip, steps) & high.cummax(0).values[steps-1:]).any(0)
    return first, drops


def report(result, mask):
    return {key: round(float(x[mask].mean()), 6)
            for key, x in result.items()
            if x.ndim == 1 and key not in {"sign", "hold_time", "empty_tick", "retry_tick"}}


def by_start(live, cube_index):
    xyz = live["initial"][:, cube_index:cube_index+3]
    height_axis = live["half"] == xyz[:, 2:3]
    assert (height_axis.sum(1) == 1).all()
    gap = np.linalg.norm(xyz[:, :2]-live["initial_ee"][:, :2], axis=1)
    groups = {"tall": height_axis[:, 0], "side": height_axis[:, 1], "flat": height_axis[:, 2],
              "under_5cm": gap < .05, "5_to_10cm": (gap >= .05) & (gap < .10),
              "over_10cm": gap >= .10}
    return {name: dict(n=int(mask.sum()), **report(live, mask))
            for name, mask in groups.items() if mask.any()}


def compare(trials):
    ref = trials["live"]
    eligible = np.logical_and.reduce([x["valid"] for x in trials.values()])
    assert eligible.any(), "No collision-free pre-contact shifts"
    for r in trials.values():
        np.testing.assert_array_equal(r["initial"], ref["initial"])
        np.testing.assert_array_equal(r["half"], ref["half"])
    scores = {name: report(x, eligible) for name, x in trials.items()}
    y = {name: x["success"][eligible].astype(float) for name, x in trials.items()}
    effect = y["shift_live"] - y["shift_frozen"] - y["live"] + y["frozen"]
    # Remove the ordinary motion due to freezing, project onto shift direction.
    x = {name: v["obs"][:, eligible, 3] for name, v in trials.items()}
    dx = x["shift_live"] - x["shift_frozen"] - x["live"] + x["frozen"]
    correction = (dx * ref["sign"][eligible]).mean(axis=1)*1000
    return dict(n=int(eligible.sum()), scores=scores, advantage=float(effect.mean()),
                paired_se=float(effect.std()/np.sqrt(len(effect))),
                correction_mm=correction.round(3).tolist()), eligible
