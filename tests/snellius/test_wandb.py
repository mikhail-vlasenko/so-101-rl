import json
import sys
from unittest.mock import MagicMock

import pytest
import yaml

from snellius.log_wandb import history, publish


def test_publish(tmp_path, monkeypatch):
    folder = tmp_path/"snellius-123"
    folder.mkdir()
    cfg = dict(seed=10, updates=2, ppo=dict(adaptive_spread=True, noise_rho=.9, std=.32),
               hiwonder=dict(teacher=None), init_checkpoint="/private", init_decoder=None)
    (folder/"config.yaml").write_text(yaml.safe_dump(cfg))
    (folder/"train.jsonl").write_text('{"iteration": 1}\n{"iteration": 2, "success": 0.25}\n')
    (folder/"commit.txt").write_text("abc\n")
    wandb = MagicMock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    publish(folder, None, None)
    wandb.init.assert_not_called()
    cfg["updates"] = None
    cfg.update(parent_job=121, parent_run="/private", drive_session="20261219-230156-123663")
    (folder/"config.yaml").write_text(yaml.safe_dump(cfg))
    data = dict(worlds=4, mean=dict(ten=2, short=1, empty=1, retry=1, recovered=0,
                                    table=3, solver_limit=0))
    data["reference_mean"] = dict(data["mean"], ten=1)
    data["reference_nominal"] = dict(data["mean"], ten=3)
    (folder/"eval_unassisted").mkdir()
    (folder/"eval_unassisted/metrics.json").write_text(json.dumps(data))
    run = wandb.init.return_value
    run.step, run.url, run.summary = 2, "https://wandb.fake/run", {}
    done = tmp_path/"done"
    done.write_text("0")
    publish(folder, done, None)
    args = wandb.init.call_args.kwargs
    assert args["mode"] == "online" and args["id"] == "wrist-snellius-123"
    assert args["config"]["init_checkpoint"] is True
    assert "parent_run" not in args["config"]
    assert args["name"] == "lift-adaptive-fitted-full-dr-from-121-123"
    run.log.assert_called_once_with(dict(iteration=2, success=.25), step=2)
    assert run.summary["eval/mean/ten"] == .5
    assert run.summary["eval/reference_mean/ten"] == .25
    assert run.summary["eval/reference_nominal/ten"] == .75
    run.finish.assert_called_once_with(exit_code=0)
    cfg.update(machine=dict(enabled=True, stage="deposit"))
    (folder/"config.yaml").write_text(yaml.safe_dump(cfg))
    dest = folder/"eval_machine_final_1_rule_8"
    dest.mkdir()
    stats = dict(stage="rule", destination_accuracy=.75, **{"reset/any_placement": .25})
    (dest/"metrics.json").write_text(json.dumps(dict(history=[stats])))
    publish(folder, done, None)
    args = wandb.init.call_args.kwargs
    assert args["name"] == "machine-deposit-from121-gru-s10-123"
    assert "sponge_machine" in args["tags"]
    assert run.summary["eval/rule/destination_accuracy"] == .75
    assert run.summary["eval/rule/reset/any_placement"] == .25
    del cfg["machine"]
    cfg.update(drawer=dict(enabled=True, experiment="delayed"))
    cfg["ppo"]["init_spread_multiplier"] = 1.7
    (folder/"config.yaml").write_text(yaml.safe_dump(cfg))
    publish(folder, done, None)
    args = wandb.init.call_args.kwargs
    assert args["name"] == "drawer-delayed-from121-adaptive-fitted-x1.7-rho0.9-s10-123"
    assert "drawer" in args["tags"]
    publish(folder, done, "abc", local=True)
    args = wandb.init.call_args.kwargs
    assert args["id"] == "wrist-local-snellius-123"
    assert "local" in args["tags"] and "slurm_job" not in args["config"]


def test_partial_line(tmp_path, monkeypatch):
    log = tmp_path/"history"
    done = tmp_path/"done"
    log.write_text('{"iteration": ')
    with pytest.raises(ValueError, match="Incomplete"):
        list(history(log, None))

    def complete(seconds):
        with log.open("a") as out:
            out.write("1}\n")
        done.touch()

    monkeypatch.setattr("snellius.log_wandb.time.sleep", complete)
    assert list(history(log, done)) == [{"iteration": 1}]
