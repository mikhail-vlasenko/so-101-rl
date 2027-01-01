"""One observation per control tick. Reduce only live ticks of the scored objective."""
import torch


def first_event(mask):
    """First one-based row per world, or one past the trace for no event."""
    return torch.where(mask.any(0), mask.int().argmax(0)+1, len(mask)+1)


def done_stop_events(probs, truth, live, *, threshold=0.9, streak=1):
    """Causal first advisory Done signal per world over live ticks."""
    if not 0 < threshold < 1 or streak < 1:
        raise ValueError("Done stop rule requires threshold in (0, 1) and streak >= 1")
    above = (probs >= threshold) & live
    if streak == 1:
        triggered = above
    else:
        steps = torch.arange(1, len(above)+1, device=above.device, dtype=torch.int)[:, None]
        run = steps - torch.where(above, 0, steps).cummax(0).values
        triggered = run >= streak
    stop = first_event(triggered)
    fired = stop <= len(above)
    index = (stop-1).clamp_max(len(above)-1)
    at_stop = truth.gather(0, index.unsqueeze(0)).squeeze(0)
    return stop, fired & at_stop, fired & ~at_stop


def scalars(metrics):
    """Transfer once per rollout. A conditional time is undefined without wins."""
    values = torch.stack(tuple(metrics.values())).tolist()
    row = dict(zip(metrics, values, strict=True))
    if not row["success"]:
        row.pop("time_to_success_fraction")
    if "done_precision" in row and not (row["done_valid_stop"] + row["done_false_stop"]):
        row.pop("done_precision")
    return row


class Episodes:
    def __init__(self):
        self.rows = []
        self.done_rows = []

    def record(self, env, action, *, done_prob=None, done_truth=None):
        # q and the servo targets are live views. Snapshot them before the next step.
        q = env.q[:, env.joints]
        self.rows.append((action, q, env.target.to(dtype=torch.float32, copy=True), env.joint_limited,
                          env.touch, env.grasp, env.free, env.table_contact,
                          env.table_peak_n, env.table_impulse_ns, env.xyz[:, 2].clone()))
        if done_prob is not None:
            if done_truth is None:
                raise ValueError("Advisory done probabilities require matching truth targets")
            self.done_rows.append((done_prob.detach().clone(), done_truth.bool().clone()))

    def pool_repeats(self, limit, repeats, *, rows=None):
        """Score repeated instructions together, preserving tick order and global quantiles."""
        if len(self.rows) != limit*repeats:
            raise ValueError("Expected one full trace per instruction")

        def pool(column):
            values = torch.cat(column)
            return values if rows is None else values.index_select(0, rows)

        blocks = [self.rows[i:i+limit] for i in range(0, len(self.rows), limit)]
        self.rows = [tuple(pool(column) for column in zip(*tick, strict=True))
                     for tick in zip(*blocks, strict=True)]
        if self.done_rows:
            done_blocks = [self.done_rows[i:i+limit] for i in range(0, len(self.done_rows), limit)]
            self.done_rows = [tuple(pool(column) for column in zip(*tick, strict=True))
                              for tick in zip(*done_blocks, strict=True)]

    def score(self, env, first, end, limit):
        """first is the first successful tick, end includes unsuccessful terminations."""
        w = env.w
        main = ~env.machine.rehearsal if env.machine else torch.ones_like(first, dtype=torch.bool)
        won = (first <= limit) & main
        failed = (end <= limit) & ~won & main
        ticks = torch.arange(1, limit+1, device=first.device)[:, None]
        live = (ticks <= end) & main
        n = main.sum()
        count = live.sum()
        action, q, target, limited, touch, grasp, free, table, peak, impulse, z = (
            torch.stack(column) for column in zip(*self.rows, strict=True))

        def any_rate(mask):
            return (mask & live).any(0).sum()/n

        def motor_mean(x):
            return (x.float().mean(-1)*live).sum()/count

        command = action.clamp(-1, 1)
        peak = peak.masked_fill(~live, 0).amax(0)
        # Exclude rehearsal worlds from the order statistic without a device sync.
        ordered = peak.masked_fill(~main, torch.inf).sort().values
        p95 = ordered.gather(0, ((95*n+99)//100-1).view(1))[0]
        result = dict(
            success=won.sum()/n, short=(won & (first <= w.horizon)).sum()/n,
            time_to_success_fraction=(first*won).sum()/won.sum().clamp_min(1)/limit,
            terminal_failure=failed.sum()/n, timeout=((end > limit) & main).sum()/n,
            touch=any_rate(touch), grasp=any_rate(grasp), pickup=any_rate(grasp & free),
            high=any_rate(grasp & (z >= env.height)), peak_z=z.masked_fill(~live, 0).amax(0).sum()/n,
            empty_close=any_rate((q[:, :, -1] < w.recovery.empty_rad) & ~grasp),
            action_magnitude=motor_mean(command.abs()), action_saturation=motor_mean(action.abs() > 1),
            joint_limit_rate=motor_mean(limited), tracking_error_rad=motor_mean((target-q).abs()),
            table_rate=any_rate(table), table_peak_n=peak.sum()/n, table_peak_p95_n=p95,
            table_impulse_ns=(impulse*live).sum()/n)
        pairs = live[1:]
        result["action_delta"] = (command.diff(dim=0).abs().mean(-1)*pairs).sum()/pairs.sum().clamp_min(1)
        if self.done_rows:
            probs, truth = (torch.stack(column) for column in zip(*self.done_rows, strict=True))
            _, valid_stop, false_stop = done_stop_events(
                probs, truth, live, threshold=w.ppo.done_threshold, streak=w.ppo.done_streak)
            valid_count = (valid_stop & main).sum()
            false_count = (false_stop & main).sum()
            result["done_valid_stop"] = valid_count / n
            result["done_false_stop"] = false_count / n
            result["done_precision"] = valid_count / (valid_count + false_count).clamp_min(1)
        return result
