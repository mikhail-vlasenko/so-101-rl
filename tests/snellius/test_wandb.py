import json
import sys
from unittest.mock import MagicMock

import pytest
import yaml

from snellius.log_wandb import evaluation, history, publish, training_metrics


def test_publish(tmp_path, monkeypatch):
    folder = tmp_path/"snellius-123"
    folder.mkdir()
    cfg = dict(seed=10, updates=2, gru=True, curriculum=dict(enabled=False), ppo=dict(adaptive_spread=True, noise_rho=.9, std=.32),
               hiwonder=dict(teacher=None), init_checkpoint="/private", init_decoder=None)
    (folder/"config.yaml").write_text(yaml.safe_dump(cfg))
    (folder/"train.jsonl").write_text('{"iteration": 1}\n{"iteration": 2, "steps": 500, "success": 0.25}\n')
    (folder/"commit.txt").write_text("abc\n")
    wandb = MagicMock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    publish(folder, None, None)
    wandb.init.assert_not_called()
    cfg["updates"] = None
    cfg.update(parent_job=121, parent_run="/private", drive_session="20261219-230156-123663")
    (folder/"config.yaml").write_text(yaml.safe_dump(cfg))
    data = dict(worlds=4, eval_seed=7, mean=dict(ten=2, short=1, empty=1, retry=1, recovered=0,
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
    assert args["config"]["task"] == "lift" and args["config"]["memory"] == "gru"
    assert "teacher" not in args["config"]["hiwonder"]
    run.define_metric.assert_any_call("train/*", step_metric="progress/steps")
    run.log.assert_called_once_with({"progress/iteration": 2, "progress/steps": 500, "train/success": .25}, step=2)
    assert run.summary["eval/success"] == .5
    assert run.summary["eval_reference_mean/success"] == .25
    assert run.summary["eval_reference_nominal/success"] == .75
    run.finish.assert_called_once_with(exit_code=0)
    cfg.update(machine=dict(enabled=True, stage="deposit"))
    (folder/"config.yaml").write_text(yaml.safe_dump(cfg))
    dest = folder/"eval_machine_final_1_rule_8"
    dest.mkdir()
    stats = dict(stage="rule", success=.5, destination_accuracy=.75, **{"reset/any_placement": .25})
    (dest/"metrics.json").write_text(json.dumps(dict(history=[stats], seed=1, worlds=8, horizon=450, checkpoint="final.pt")))
    publish(folder, done, None)
    args = wandb.init.call_args.kwargs
    assert args["config"]["experiment"] == "deposit"
    assert "sponge_machine" in args["tags"]
    assert run.summary["eval/stage"] == "rule"
    assert run.summary["eval/destination_accuracy"] == .75
    assert run.summary["eval/reset/any_placement"] == .25
    del cfg["machine"]
    cfg.update(drawer=dict(enabled=True, experiment="delayed"))
    cfg["ppo"]["init_spread_multiplier"] = 1.7
    (folder/"config.yaml").write_text(yaml.safe_dump(cfg))
    publish(folder, done, None)
    args = wandb.init.call_args.kwargs
    assert args["config"]["task"] == "drawer" and args["config"]["experiment"] == "delayed"
    assert "drawer" in args["tags"]
    publish(folder, done, "abc", local=True)
    args = wandb.init.call_args.kwargs
    assert args["id"] == "wrist-local-snellius-123"
    assert "local" in args["tags"] and "slurm_job" not in args["config"]


def test_task_metrics_are_comparable():
    common = dict(success=.5, grasp=.75, steps=4096, peak_z=.125, loss=1., bonus=.025)
    lift = training_metrics(common, "lift")
    drawer = training_metrics(dict(common, drawer_open=.8), "drawer")
    assert drawer.pop("drawer/open") == .8
    assert lift == drawer
    assert lift["train/peak_z_mm"] == 125
    assert lift["ppo/loss"] == 1 and lift["exploration/bonus"] == .025
    machine = training_metrics(dict(common, stage="rule", stage_success=.25,
                                    correct_placement=.25), "sponge_machine")
    assert machine["train/success"] == .25 and machine["train/success_all"] == .5
    assert machine["curriculum/stage"] == "rule"
    assert machine["sponge_machine/correct_placement"] == .25


def test_evaluation_matches_deadline_and_keeps_conditions_separate(tmp_path):
    def save(name, score, nominal=False, checkpoint="final.pt"):
        folder = tmp_path/name
        folder.mkdir()
        (folder/"metrics.json").write_text(json.dumps(dict(
            seed=12, worlds=8, horizon=300, nominal=nominal, history=[score], checkpoint=checkpoint)))
    save("eval3_final_12_dr1_lift_policy", dict(success=.75, by_deadline=.5, final=.625, pinch=.875))
    save("eval3_final_12_dr0_lift_policy_nominal", dict(success=1., by_deadline=.875), nominal=True)
    save("eval3_final_12_dr1_lift_recovery", dict(success=1.))
    scores = evaluation(tmp_path, "lift")
    assert scores["eval/success"] == .5 and scores["eval/full_success"] == .75
    assert scores["eval/grasp"] == .875 and scores["eval/retained"] == .625
    assert scores["eval_nominal/success"] == .875
    save("eval3_lift_policy", dict(success=.875, short=.25, peak_mm=105))
    save("eval3_step12_13_dr0_lift_policy", dict(success=1.), checkpoint="step12.pt")
    scores = evaluation(tmp_path, "lift")
    assert scores["eval/success"] == .25 and scores["eval/full_success"] == .875
    assert scores["eval/peak_z_mm"] == 105 and "eval/grasp" not in scores
    save("eval_machine_final_12_rule_8", {"success": .25, "stage": "rule", "reset/success": 0.})
    scores = evaluation(tmp_path, "sponge_machine")
    assert scores["eval/success"] == .25 and scores["eval/stage"] == "rule"
    assert scores["eval/reset/success"] == 0.
    assert "eval_nominal/success" not in scores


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
