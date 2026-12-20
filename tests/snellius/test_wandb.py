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
    assert "lift" not in args["name"] and "fixed" not in args["name"]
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
    assert "sponge_machine" not in args["name"] and "deposit" not in args["name"]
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


@pytest.mark.parametrize("recipe,task,critic,masks,curriculum", [
    ("staged", "lift", "privileged", "lift", "staged"),
    ("curious", "drawer", "sensors", "none", "fixed"),
    ("drawer_visual", "drawer", "privileged", "handle", "fixed"),
    ("single_tray", "sponge_machine", "privileged", "lift", "machine"),
])
def test_run_filters_come_from_effective_settings(recipe, task, critic, masks, curriculum):
    from omegaconf import OmegaConf
    from src.metrics.schema import run_config
    from src.policy.settings import config

    w = config([f"recipe={recipe}", "lift.init_checkpoint=/private/parent.pt"]).lift
    raw = OmegaConf.to_container(w, resolve=True)
    raw.update(critic_init="scratch" if critic == "sensors" else "transfer", hardware="NVIDIA H100 80GB HBM3")
    cfg = run_config(raw)
    assert cfg["task"] == task and cfg["critic_inputs"] == critic
    assert cfg["actor_init"] == "transfer" and cfg["hardware"] == "H100"
    assert cfg["critic_init"] == ("scratch" if critic == "sensors" else "transfer")
    assert cfg["curriculum_type"] == curriculum and cfg["segmentation"] == masks
    assert cfg["short_ticks"] == w.horizon and cfg["deadline_ticks"] == w.episode_ticks
    assert cfg["domain_randomization"] == (task != "sponge_machine")
    assert "/private" not in str(cfg)


def test_paired_conditions_use_one_seed_and_keep_short_deadlines(tmp_path):
    def score(wins, early):
        return dict(success=wins/8, short=early/8, time_to_success_fraction=.625)

    pair = dict(mean=score(6, 2), sample=score(4, 1))
    matrix = dict(dr_on=pair, dr_off=dict(mean=score(7, 4), sample=score(5, 3)))
    folder = tmp_path/"eval_drawer_final_7_dr0_lift_policy"
    folder.mkdir()
    data = dict(seed=7, worlds=8, horizon=300, episode_ticks=150, short_ticks=48, conditions=matrix,
                checkpoint="final.pt", history=[dict(success=1., by_deadline=.75, table_peak_n=99.)])
    (folder/"metrics.json").write_text(json.dumps(data))
    scores = evaluation(tmp_path, "drawer")
    assert scores["eval/success"] == .75
    assert scores["eval/success_short_sample_dr_on"] == .125
    assert scores["eval/success_full_mean_dr_off"] == .875
    assert scores["eval/late_success_mean_dr_on"] == .5
    assert scores["eval/sampling_gap_dr_on"] == .25
    assert scores["eval/randomization_gap_mean"] == .125
    assert scores["eval/time_to_success_fraction"] == .625
    assert scores["eval/horizon_ticks"] == 150
    assert "eval/table_peak_n" not in scores
    machine = tmp_path/"eval_machine_final_7_rule_8"
    machine.mkdir()
    data.update(conditions={"dr_off": pair}, history=[dict(stage="rule", success=.75)])
    (machine/"metrics.json").write_text(json.dumps(data))
    scores = evaluation(tmp_path, "sponge_machine")
    assert scores["eval/stage"] == "rule"
    assert "eval/randomization_gap_mean" not in scores
    assert "eval/success_full_mean_dr_on" not in scores


def test_replay_uses_the_same_primary_keys_as_video(tmp_path):
    trial = dict(success=.5, short=.25, time_to_success_fraction=.625)
    pair = dict(mean=trial, sample=trial)
    folder = tmp_path/"eval_unassisted"
    folder.mkdir()
    counts = dict(ten=2, short=1, empty=1, retry=1, recovered=1, table=0, solver_limit=0)
    data = dict(seed=23, eval_seed=724, worlds=4, episode_ticks=150, short_ticks=48,
                conditions=dict(dr_on=pair, dr_off=pair), mean=counts, reference_mean=counts)
    (folder/"metrics.json").write_text(json.dumps(data))
    scores = evaluation(tmp_path, "lift")
    assert scores["eval/seed"] == 724 and scores["eval/success"] == .5
    assert scores["eval/success_short_sample_dr_off"] == .25
    assert scores["eval/time_to_success_fraction"] == .625
    assert scores["eval_reference_mean/success"] == .5
    assert scores["eval_lift/recovered"] == .25


def test_local_sort_curriculum_publishes_matched_results(tmp_path, monkeypatch):
    from omegaconf import OmegaConf
    from src.policy.settings import config

    w = config(["recipe=sort_curriculum"]).lift
    OmegaConf.save(w, tmp_path/"config.yaml", resolve=True)
    row = dict(iteration=1, steps=500, seconds=2, success=.5, swapped_success=.25,
               stage="mix_layouts", curriculum_progress=.5, swap_fraction=.25)
    (tmp_path/"train.jsonl").write_text(json.dumps(row)+"\n")
    folder = tmp_path/"eval_sort_final_7"
    folder.mkdir()
    mean = dict(short=.25, success=.5, timeout=.25, terminal_failure=.25)
    pair = dict(mean=mean, sample=dict(mean, success=.375, timeout=.375))
    data = dict(seed=7, worlds=12, short_ticks=2, episode_ticks=4, checkpoint="final.pt",
                history=[dict(success=.5, both_trays=.25)], conditions=dict(dr_off=pair))
    (folder/"metrics.json").write_text(json.dumps(data))
    wandb = MagicMock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    run = wandb.init.return_value
    run.step, run.url, run.summary = 0, "https://wandb.fake/run", {}
    publish(tmp_path, None, "revision", local=True)
    cfg = wandb.init.call_args.kwargs["config"]
    assert cfg["task"] == "sort" and cfg["curriculum_type"] == "tray_layout"
    assert not cfg["domain_randomization"] and not cfg["latency_enabled"]
    log = run.log.call_args.args[0]
    assert log["sort/swapped_success"] == .25 and log["curriculum/progress"] == .5
    assert run.summary["eval/success_full_sample_dr_off"] == .375
    assert run.summary["eval/terminal_failure"] == .25
    assert run.summary["eval_sort/both_trays"] == .25
    assert "eval/success_full_mean_dr_on" not in run.summary
