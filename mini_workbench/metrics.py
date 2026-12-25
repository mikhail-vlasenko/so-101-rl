"""Metrics separating Discovery, Credit Assignment (Conversion), and Retention."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np


@dataclass
class EvalPoint:
    env_steps: int
    episodes_completed: int
    train_successes_cum: int
    eval_success: float
    eval_distractor_rate: float
    intrinsic_mean: float
    raw_novelty_mean: float


@dataclass
class BottleneckSummary:
    task: str
    method: str
    seed: int
    total_env_steps: int
    # 1. Discovery
    discovered: bool
    steps_to_first_success: float  # NaN if never discovered
    episodes_to_first_success: float  # NaN if never discovered
    total_train_successes: int
    # 2. Credit assignment / conversion
    converted_80: bool
    steps_to_eval_80: float  # NaN if never reached 0.80
    steps_from_discovery_to_80: float  # NaN if never converted
    successes_before_eval_80: float  # NaN if never converted
    peak_eval_success: float
    # 3. Retention
    final_eval_success: float
    last3_eval_success: float
    retention_drop: float  # peak - last3
    collapsed: bool  # peak >= 0.80 and (last3 < 0.50 or drop >= 0.25)
    late_distractor_rate: float
    early_intrinsic_mean: float
    late_intrinsic_mean: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def summarize_run(
    task: str,
    method: str,
    seed: int,
    total_env_steps: int,
    first_success_step: int | None,
    first_success_episode: int | None,
    total_train_successes: int,
    eval_history: list[EvalPoint],
    convert_thresh: float = 0.80,
) -> BottleneckSummary:
    """Compute Discovery, Credit-Assignment, and Retention summary for one seed."""
    discovered = first_success_step is not None
    steps_first = float(first_success_step) if discovered else float("nan")
    eps_first = float(first_success_episode) if first_success_episode is not None else float("nan")

    if not eval_history:
        raise ValueError("eval_history must be non-empty")

    eval_rates = [p.eval_success for p in eval_history]
    peak = float(max(eval_rates))
    final = float(eval_rates[-1])
    last3 = float(np.mean(eval_rates[-3:]))

    conv_pt: EvalPoint | None = None
    for pt in eval_history:
        if pt.eval_success >= convert_thresh:
            conv_pt = pt
            break

    converted = conv_pt is not None
    steps_80 = float(conv_pt.env_steps) if conv_pt is not None else float("nan")
    if conv_pt is not None and discovered:
        delta_80 = float(max(0, conv_pt.env_steps - int(first_success_step)))
        succ_before_80 = float(conv_pt.train_successes_cum)
    else:
        delta_80 = float("nan")
        succ_before_80 = float("nan")

    drop = max(0.0, peak - last3)
    collapsed = bool(peak >= convert_thresh and (last3 < 0.50 or drop >= 0.25))

    n_pts = len(eval_history)
    q = max(1, n_pts // 4)
    early_intr = float(np.mean([p.intrinsic_mean for p in eval_history[:q]]))
    late_intr = float(np.mean([p.intrinsic_mean for p in eval_history[-q:]]))
    late_dist = float(np.mean([p.eval_distractor_rate for p in eval_history[-q:]]))

    return BottleneckSummary(
        task=task,
        method=method,
        seed=seed,
        total_env_steps=total_env_steps,
        discovered=discovered,
        steps_to_first_success=steps_first,
        episodes_to_first_success=eps_first,
        total_train_successes=total_train_successes,
        converted_80=converted,
        steps_to_eval_80=steps_80,
        steps_from_discovery_to_80=delta_80,
        successes_before_eval_80=succ_before_80,
        peak_eval_success=peak,
        final_eval_success=final,
        last3_eval_success=last3,
        retention_drop=drop,
        collapsed=collapsed,
        late_distractor_rate=late_dist,
        early_intrinsic_mean=early_intr,
        late_intrinsic_mean=late_intr,
    )
