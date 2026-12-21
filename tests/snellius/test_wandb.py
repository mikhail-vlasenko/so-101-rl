import json
import sys
from unittest.mock import MagicMock

from omegaconf import OmegaConf
import pytest
import yaml

from snellius.log_wandb import evaluation, history, publish
from src.metrics.schema import run_config, training_metrics
from src.policy.settings import config


def run_settings(recipe, *overrides, critic_init="scratch"):
    w = config([f"recipe={recipe}", *overrides]).lift
    raw = OmegaConf.to_container(w, resolve=True)
    raw.update(critic_init=critic_init, hardware="NVIDIA H100 80GB HBM3")
    return raw


@pytest.mark.parametrize("local,overrides,expected_name", [
    (True, (), "fixed"),
    (False, ("lift.run_name=low-lr",), "low-lr"),
])
def test_publish(tmp_path, monkeypatch, local, overrides, expected_name):
    folder = tmp_path/("desktop" if local else "snellius-123")
    folder.mkdir()
    cfg = run_settings("continue_drive", "lift.parent_job=121", "lift.updates=2",
                       "lift.curriculum.window_updates=2", *overrides, critic_init="transfer")
    (folder/"config.yaml").write_text(yaml.safe_dump(cfg))
    rows = [dict(iteration=1, seconds=2, steps=250, success=.75),
            dict(iteration=2, seconds=3.5, steps=500, success=.25)]
    (folder/"train.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    (folder/"commit.txt").write_text("abc\n")
    wandb = MagicMock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    publish(folder, None, None, local=local)
    wandb.init.assert_not_called()
    cfg["updates"] = None
    (folder/"config.yaml").write_text(yaml.safe_dump(cfg))
    run = wandb.init.return_value
    run.step, run.url, run.summary = 2, "https://wandb.fake/run", {}
    done = tmp_path/"done"
    done.write_text("0")
    publish(folder, done, None, local=local)
    args = wandb.init.call_args.kwargs
    assert args["name"] == expected_name
    assert args["config"]["experiment"] == "fixed"
    assert args["mode"] == "online"
    if local:
        assert args["id"] == "wrist-local-desktop"
        assert "local" in args["tags"] and "slurm_job" not in args["config"]
    else:
        assert args["id"] == "wrist-snellius-123"
    assert args["config"]["init_checkpoint"] is True
    assert "parent_run" not in args["config"]
    assert args["config"]["task"] == "lift" and args["config"]["memory"] == "gru"
    assert args["config"]["init_decoder"] is True
    assert args["config"]["origin"] == "from121"
    run.define_metric.assert_any_call("progress/seconds")
    for group in ("train", "ppo", "lift"):
        run.define_metric.assert_any_call(group+"/*", step_metric="progress/seconds")
    run.log.assert_called_once_with({"progress/iteration": 2, "progress/seconds": 3.5,
                                     "progress/steps": 500, "train/success": .25}, step=2)
    assert run.summary["progress/seconds_to_50"] == 3.5
    run.finish.assert_called_once_with(exit_code=0)

    publish(folder, done, None, local=local)
    assert wandb.init.call_args.kwargs["name"] is None


def test_task_metrics_are_comparable():
    common = dict(success=.5, grasp=.75, steps=4096, peak_z=.125, loss=1., bonus=.025)
    lift = training_metrics(common, "lift")
    drawer = training_metrics(dict(common, drawer_open=.8), "drawer")
    assert drawer.pop("drawer/open") == .8
    assert lift == drawer
    assert lift["train/peak_z_mm"] == 125
    assert lift["ppo/loss"] == 1 and lift["exploration/bonus"] == .025
    machine = training_metrics(dict(common, stage="rule", rehearsal_success=.25,
                                    correct_placement=.25), "sponge_machine")
    assert machine["train/success"] == .5 and machine["sponge_machine/rehearsal_success"] == .25
    assert machine["curriculum/stage"] == "rule"
    assert machine["sponge_machine/correct_placement"] == .25


def test_only_final_policy_evaluations_get_published(tmp_path):
    for name in ("eval3_step12_lift_policy", "eval3_final_lift_recovery"):
        folder = tmp_path/name
        folder.mkdir()
        checkpoint = "step12.pt" if "step12" in name else "final.pt"
        (folder/"metrics.json").write_text(json.dumps(dict(checkpoint=checkpoint)))
    assert evaluation(tmp_path, "lift") == {}


def test_missing_critic_initialization_is_not_inferred_from_actor():
    cfg = run_settings("staged", "lift.init_checkpoint=/private/parent.pt")
    del cfg["critic_init"]
    with pytest.raises(ValueError, match="critic_init"):
        run_config(cfg)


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
    ("sort", "sort", "privileged", "none", "fixed"),
    ("sort_curriculum", "sort", "privileged", "none", "tray_layout"),
])
def test_run_filters_come_from_effective_settings(recipe, task, critic, masks, curriculum):
    raw = run_settings(recipe, "lift.init_checkpoint=/private/parent.pt",
                       critic_init="scratch" if critic == "sensors" else "transfer")
    cfg = run_config(raw.copy())
    assert cfg["training_stack"] == "torchrl"
    assert cfg["task"] == task and cfg["critic_inputs"] == critic
    assert cfg["actor_init"] == "transfer" and cfg["hardware"] == "H100"
    assert cfg["critic_init"] == ("scratch" if critic == "sensors" else "transfer")
    assert cfg["curriculum_type"] == curriculum and cfg["segmentation"] == masks
    assert cfg["short_ticks"] == raw["horizon"] and cfg["deadline_ticks"] == raw["episode_ticks"]
    assert cfg["domain_randomization"] == (task in {"lift", "drawer"})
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
    data.update(conditions={"dr_off": pair}, history=[dict(stage="rule", success=.75, destination_accuracy=.875)])
    (machine/"metrics.json").write_text(json.dumps(data))
    scores = evaluation(tmp_path, "sponge_machine")
    assert scores["eval/stage"] == "rule"
    assert scores["eval_sponge_machine/destination_accuracy"] == .875
    assert "eval/randomization_gap_mean" not in scores
    assert "eval/success_full_mean_dr_on" not in scores


def test_replay_uses_the_same_primary_keys_as_video(tmp_path):
    trial = dict(success=.5, short=.25, time_to_success_fraction=.625)
    pair = dict(mean=trial, sample=trial)
    folder = tmp_path/"eval_unassisted"
    folder.mkdir()
    counts = dict(ten=2, short=1, empty=1, retry=1, recovered=1, table=0, solver_limit=0)
    data = dict(seed=23, eval_seed=724, worlds=4, episode_ticks=150, short_ticks=48,
                conditions=dict(dr_on=pair, dr_off=pair), mean=counts,
                reference_mean=dict(counts, ten=1), reference_nominal=dict(counts, ten=3))
    (folder/"metrics.json").write_text(json.dumps(data))
    scores = evaluation(tmp_path, "lift")
    assert scores["eval/seed"] == 724 and scores["eval/success"] == .5
    assert scores["eval/success_short_sample_dr_off"] == .25
    assert scores["eval/time_to_success_fraction"] == .625
    assert scores["eval_reference_mean/success"] == .25
    assert scores["eval_reference_nominal/success"] == .75
    assert scores["eval_lift/recovered"] == .25


def test_local_sort_curriculum_publishes_matched_results(tmp_path, monkeypatch):
    settings = run_settings("sort_curriculum", "lift.run_name=fixed-then-shuffled")
    (tmp_path/"config.yaml").write_text(yaml.safe_dump(settings))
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
    assert wandb.init.call_args.kwargs["name"] == "fixed-then-shuffled"
    run.define_metric.assert_any_call("sort/*", step_metric="progress/seconds")
    cfg = wandb.init.call_args.kwargs["config"]
    assert cfg["training_stack"] == "torchrl" and cfg["experiment"] == "layout_curriculum"
    assert cfg["task"] == "sort" and cfg["curriculum_type"] == "tray_layout"
    assert not cfg["domain_randomization"] and not cfg["latency_enabled"]
    log = run.log.call_args.args[0]
    assert log["sort/swapped_success"] == .25 and log["curriculum/progress"] == .5
    assert run.summary["eval/success_full_sample_dr_off"] == .375
    assert run.summary["eval/terminal_failure"] == .25
    assert run.summary["eval_sort/both_trays"] == .25
    assert "eval/success_full_mean_dr_on" not in run.summary


def test_success_replay_history_includes_effective_mask_weight(tmp_path, monkeypatch):
    folder = tmp_path/"snellius-330"
    folder.mkdir()
    cfg = run_settings("drawer_visual", "lift.run_name=frozen-replay",
                       "lift.drawer.curiosity.visual.encoder=frozen", "lift.drawer.success_replay=true",
                       "lift.init_checkpoint=/local/parent.pt", critic_init="transfer")
    (folder/"config.yaml").write_text(yaml.safe_dump(cfg))
    row = dict(iteration=1, seconds=4., steps=120, success=.01, mask_weight=.12,
               replay_episodes=3, replay_loss=2.3)
    (folder/"train.jsonl").write_text(json.dumps(row)+"\n")
    wandb = MagicMock()
    run = wandb.init.return_value
    run.step, run.url, run.summary = 0, "https://wandb.fake/run", {}
    done = tmp_path/"done"
    done.write_text("0")
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    publish(folder, done, "abc")
    point = run.log.call_args.args[0]
    assert point["exploration/replay_episodes"] == 3 and point["exploration/replay_loss"] == 2.3
    assert point["ppo/mask_weight"] == .12
