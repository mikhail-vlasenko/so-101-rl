"""Opt-in CPU baselines and fixed replay inputs for review_warp.py.

Use the original mujoco_env without the Warp overlay. The open-loop replay
uses actual profile outputs, so both engines integrate the same controls.
"""
import copy
from pathlib import Path
from statistics import median
from time import perf_counter

from hydra import compose, initialize
import mujoco
from mujoco.rollout import Rollout
import numpy as np
import pytest
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3 import PPO

from src.controller_state import CONTROLLER_OBS_DIM
from src.base_env import GRASP_MAX_DISTANCE_M
from src.bps_lift_env import GRASP_HOLD_REWARD, HEIGHT_PROGRESS_COEFF, LIFT_BONUS
from src.reward_norm import training_reward_env
from src.surface_cloud import transform_box_surface_points_world, visible_surface_mask
from src.bps_train import env_specs, runtime_cfg_from_hydra

OUT = Path("outputs/warp_bench")
SEED = 173
TASKS = ("lift", "reach", "pickplace")
LIFT_MODEL = Path("logs/ppo_lift/bps_grasp_only_full_20m_20260919/final_model.zip")


def setup_task(task, overrides):
    with initialize(config_path="../../conf", version_base=None):
        cfg = compose(config_name="config", overrides=[f"env={task}", *overrides])
    workers, env, _ = env_specs(cfg, str(Path.cwd()), runtime_cfg_from_hydra(cfg),
                                cfg.train.n_envs)
    return cfg, workers, env


def actions(n, steps, joints):
    return np.random.default_rng(SEED).uniform(-1, 1, (steps, n, joints)).astype(np.float32)


def cloud_reference(env):
    points, normals = transform_box_surface_points_world(
        env.data, env.cube_geom_id, env.cube_half_extents,
        env._combined_surface_unit_points, env._combined_surface_unit_normals)
    return np.concatenate([visible_surface_mask(
        env.model, env.data, camera, env.cube_body_id, points, normals)[0]
        for camera in env.cube_cams])


@pytest.mark.parametrize("task", (*TASKS, "contact"))
def test_trace(task, monkeypatch):
    policy = None
    if task == "contact":
        if not LIFT_MODEL.exists():
            pytest.skip("Optional local BPS policy unavailable")
        policy = PPO.load(LIFT_MODEL, device="cpu")
    cfg, _, env = setup_task("lift" if policy else task, ["dr=none", "shaping=none"])
    assert env.use_servo_profile
    m = env.model
    count, ticks = cfg.train.n_envs, 160 if policy else 64
    commands = actions(count, ticks, m.nu)
    controls = []
    initial, acts, masks, rings = [], [], [], []
    raw, pickups, rewards = [], [], []
    on_substep = env._on_substep

    def record():
        controls.append(env.data.ctrl.copy())
        if policy:
            on_substep()

    monkeypatch.setattr(env, "_on_substep", record)
    for i in range(count):
        obs, _ = env.reset(seed=SEED+i)
        raw.append(env._target_limiter.previous_raw.copy())
        assert not env.data.qvel.any()
        initial.append(env.data.qpos.copy())
        acts.append(env.data.act.copy())
        if task == "pickplace":
            rings.append(m.body("ring").pos.copy())
        if task == "lift":
            masks.append(cloud_reference(env))
        done = False
        for command in commands[:, i]:
            if policy:
                # Keep the last target after pickup to stress continuous contacts.
                if done:
                    command[:] = 0
                else:
                    # Local BPS checkpoint predates the controller feature block.
                    tail = env.priv_dim
                    old_obs = np.concatenate((obs[:-tail-CONTROLLER_OBS_DIM], obs[-tail:]))
                    command[:] = policy.predict(old_obs, deterministic=True)[0]
                obs, reward, terminated, truncated, _ = env.step(command)
                assert not truncated
                rewards.append(reward)
                done |= terminated
            else:
                env._apply_action(command)
            raw.append(env._target_limiter.previous_raw.copy())
        if done:
            pickups.append(i)
    if policy:
        print("CPU pickups", pickups)
        assert pickups
    ctrl = np.asarray(controls).reshape(count, -1, m.nu)
    q = np.array(initial)
    state = np.column_stack((np.zeros(count), q, np.zeros((count, m.nv)), acts))
    models = m
    if rings:
        models = [copy.copy(m) for _ in rings]
        for model, pos in zip(models, rings, strict=True):
            model.body("ring").pos[:] = pos
    for threads in (8, 16):
        data = [mujoco.MjData(m) for _ in range(threads)]
        with Rollout(nthread=threads) as pool:
            rates = []
            for _ in range(5):
                start = perf_counter()
                states, _ = pool.rollout(models, data, state, ctrl)
                rates.append(count*ticks/(perf_counter()-start))
            assert np.isfinite(states).all()
            assert np.all(np.diff(states[:, :, 0], axis=1) > 0)
            print("CPU replay", task, threads, median(rates[1:]), rates[1:])
    OUT.mkdir(parents=True, exist_ok=True)
    artifact = dict(q=q, act=acts, joints=env.joint_qposadr, ctrl=ctrl, rings=rings, ticks=ticks,
                    raw=np.array(raw).reshape(count, ticks+1, m.nu), commands=commands,
                    scale=env.action_scale, pickups=np.array(pickups, dtype=int),
                    final=states[:, -1, 1:1+m.nq], xml=env.XML_PATH)
    if masks:
        artifact.update(masks=masks, live_count=env._live_surface_count, points=env._combined_surface_unit_points,
                        normals=env._combined_surface_unit_normals,
                        pos=[c.pos for c in env.cube_cams], mat=[c.mat for c in env.cube_cams],
                        intr=[[c.intr.fx, c.intr.fy, c.intr.cx, c.intr.cy,
                               c.intr.width, c.intr.height] for c in env.cube_cams])
    if policy:
        assert not any((env.cube_motion_coeff, env.poke_force_coeff, env.cube_tip_coeff,
                        env.floor_contact_penalty, env.floor_force_coeff, env.floor_proximity_penalty))
        jaw = np.full(m.ngeom, -1, dtype=int)
        jaw[list(env.fixed_jaw_geom_ids)] = 0
        jaw[list(env.moving_jaw_geom_ids)] = 1
        artifact.update(jaw=jaw, rewards=np.array(rewards).reshape(count, ticks),
                        ee=env.ee_site_id, cube=env.cube_geom_id, floor=env.floor_geom_id,
                        gripper=env.gripper_idx, grasp_dist=GRASP_MAX_DISTANCE_M,
                        tip_coeff=env.ee_cube_coeff, time_cost=env.time_penalty,
                        jaw_reward=env.jaw_contact_reward, closure=env.gripper_close_coeff,
                        hold=GRASP_HOLD_REWARD, progress=HEIGHT_PROGRESS_COEFF,
                        bonus=LIFT_BONUS, height=env.target_height)
    np.savez(OUT / f"{task}.npz", **artifact)
    env.close()


@pytest.mark.parametrize("task", (*TASKS, "multitask"))
def test_current_cpu(task):
    cfg, workers, env = setup_task(task, [])
    env.close()
    # Fork avoids importing torch 32 more times. No CUDA context in this process.
    vec = training_reward_env(SubprocVecEnv(workers, start_method="fork"),
                              cfg.train.gamma, None)
    vec.seed(SEED)
    try:
        vec.reset()
        commands = actions(vec.num_envs, 512, vec.action_space.shape[0])
        rates, resets = [], 0
        for batch in np.split(commands, 4):
            start = perf_counter()
            for a in batch:
                obs, rewards, done, _ = vec.step(a)
                resets += done.sum()
            rates.append(len(batch)*vec.num_envs/(perf_counter()-start))
            assert np.isfinite(obs).all() and np.isfinite(rewards).all()
        print("CPU env", task, vec.num_envs, median(rates[1:]), rates, "resets", resets)
    finally:
        vec.close()
