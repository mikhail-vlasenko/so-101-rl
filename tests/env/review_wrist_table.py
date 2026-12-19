"""Compare contact-cost fine-tunes on identical delayed wrist trials.

WRIST_RUN is the combined-cost run. WRIST_BINARY_RUN uses the same fixed
cost alone. Both must start from the same weights and run the same updates.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch

from research.eval_wrist import report, rollout, saved_config
from research.train_wrist import policy, setup
from research.wrist import Wrist


def test_table_tradeoff():
    out = Path(os.environ["WRIST_RUN"])
    binary = Path(os.environ["WRIST_BINARY_RUN"])
    seeds = [int(x) for x in os.environ["WRIST_TEST_SEEDS"].split(",")]
    cfg = saved_config(out)
    control = saved_config(binary)
    w = cfg.wrist
    assert w.reward.table_per_n > 0 and control.wrist.reward.table_per_n == 0
    # A shorter run can use the prefix of a longer schedule. Check actual
    # rates and step counts up to the exact matched checkpoint.
    binary_weights = binary/("final.pt" if control.wrist.updates == w.updates else f"step{w.updates}.pt")
    assert binary_weights.is_file()
    logs = []
    for folder in (binary, out):
        lines = (folder/"train.jsonl").read_text().splitlines()
        assert len(lines) >= w.updates
        logs.append([json.loads(line) for line in lines[:w.updates]])
    np.testing.assert_array_equal([r["steps"] for r in logs[0]], [r["steps"] for r in logs[1]])
    np.testing.assert_allclose([r["lr"] for r in logs[0]], [r["lr"] for r in logs[1]], rtol=1e-12)
    control.wrist.updates = w.updates
    control.wrist.ppo.final_lr = w.ppo.final_lr
    control.wrist.reward.table_per_n = w.reward.table_per_n
    assert control.wrist == w
    assert w.latency.enabled and w.dr.scale > 0
    assert len(set(seeds)) == len(seeds) and not {w.seed, w.eval_seed}.intersection(seeds)
    weights = {"baseline": out/"initial.pt", "binary": binary_weights, "combined": out/"final.pt"}
    torch.testing.assert_close(torch.load(binary/"initial.pt", weights_only=True),
                               torch.load(weights["baseline"], weights_only=True), atol=0, rtol=0)
    results = {name: [] for name in weights}
    for seed in seeds:
        w.eval_seed = seed
        setup(seed)
        env = Wrist(cfg, evaluation=True)
        net = policy(env).eval()
        for name, path in weights.items():
            net.load_state_dict(torch.load(path, weights_only=True))
            data = rollout(env, net, "live", False, lift="recovery")
            if name == "baseline":
                initial, half = data["initial"], data["half"]
            np.testing.assert_array_equal(initial, data["initial"])
            np.testing.assert_array_equal(half, data["half"])
            assert np.isfinite(data["table_peak_n"]).all()
            assert not data["table_peak_n"][~data["floor"]].any()
            assert (data["missed_ticks"] <= data["floor_ticks"]).all()
            trials = {key: value for key, value in data.items() if value.ndim == 1}
            results[name].append(trials)
            print(seed, name, report(trials, slice(None)), flush=True)
        del net, env
    summary = {}
    for name, groups in results.items():
        trials = {k: np.concatenate([group[k] for group in groups]) for k in groups[0]}
        np.savez(out/f"table_{name}.npz", **trials)
        row = report(trials, slice(None))
        peaks = trials["table_peak_n"]
        row.update(n=len(peaks), successes=int(trials["success"].sum()),
                   p95_peak_n=float(np.percentile(peaks, 95)),
                   mean_peak_on_contact_n=float(peaks[trials["floor"]].mean()),
                   missed_tick_fraction=float(trials["missed_ticks"].sum()/trials["floor_ticks"].sum()))
        summary[name] = row
    (out/"table_comparison.json").write_text(json.dumps(dict(seeds=seeds, scores=summary),
                                                        indent=2, allow_nan=False)+"\n")
