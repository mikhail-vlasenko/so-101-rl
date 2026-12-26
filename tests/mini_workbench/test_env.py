"""Tests for the Mini-Workbench vectorized continuous environment."""

from __future__ import annotations

import numpy as np
import pytest

from mini_workbench.env import (
    ATOMIC_SKILLS,
    BUTTON_C_POS,
    COMPOSITIONAL_TASKS,
    DRAWER_OPEN_THRESH,
    HOLD_BLOCK,
    HOLD_HANDLE,
    HOLD_NONE,
    OBS_DIM,
    SW_A_POS,
    TRAY_CENTER,
    MiniWorkbenchEnv,
)


def _move_to(env: MiniWorkbenchEnv, target: np.ndarray, grip_cmd: float, max_ticks: int = 25) -> None:
    """Deterministic helper controller to steer env 0 to a target 2D point."""
    for _ in range(max_ticks):
        delta = target - env.ee_pos[0]
        dist = float(np.linalg.norm(delta))
        act = np.zeros((env.num_envs, 3), dtype=np.float32)
        if dist > 1e-4:
            act[0, :2] = np.clip(delta / 0.14, -1.0, 1.0)
        act[0, 2] = grip_cmd
        env.step(act, auto_reset=False)
        if dist < 0.03:
            break


def test_obs_shape_and_masking_when_drawer_closed() -> None:
    env = MiniWorkbenchEnv(num_envs=8, task_name="unlock_open_pick_place", seed=42)
    obs = env.get_obs()
    assert obs.shape == (8, OBS_DIM)
    assert np.all(np.isfinite(obs))
    # Drawer locked & closed: Switch B and Block must be hidden (masked to 0)
    assert np.all(obs[:, 9] == 0.0)   # drawer_unlocked == 0
    assert np.all(obs[:, 11] == 0.0)  # sw_b_visible == 0
    assert np.all(obs[:, 12:15] == 0.0)
    assert np.all(obs[:, 15] == 0.0)  # block_visible == 0
    assert np.all(obs[:, 16:18] == 0.0)


def test_locked_drawer_cannot_open_before_switch_a() -> None:
    env = MiniWorkbenchEnv(num_envs=1, task_name="unlock_open_pick_place", seed=1)
    # Approach handle with open gripper, close to grasp, pull downward
    _move_to(env, env._handle_pos()[0], grip_cmd=-1.0)
    env.step(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), auto_reset=False)
    assert env.holding[0] == HOLD_HANDLE

    for _ in range(10):
        env.step(np.array([[0.0, -1.0, 1.0]], dtype=np.float32), auto_reset=False)

    assert env.drawer_pos[0] < 0.10
    assert not env._block_visible()[0]


def test_scripted_full_4step_chain_gives_terminal_sparse_reward_only() -> None:
    env = MiniWorkbenchEnv(num_envs=1, task_name="unlock_open_pick_place", seed=7)
    rewards = []

    def step_act(ax: float, ay: float, ag: float) -> tuple[np.ndarray, float, bool]:
        obs, rew, done, _ = env.step(np.array([[ax, ay, ag]], dtype=np.float32), auto_reset=False)
        rewards.append(float(rew[0]))
        return obs, float(rew[0]), bool(done[0])

    # Step 1: flip Switch A (must be unlocked)
    for _ in range(25):
        delta = SW_A_POS - env.ee_pos[0]
        if np.linalg.norm(delta) < 0.04:
            break
        ax, ay = np.clip(delta / 0.14, -1.0, 1.0)
        step_act(float(ax), float(ay), -1.0)
    step_act(0.0, 0.0, 1.0)
    step_act(0.0, 0.0, 1.0)
    assert env.sw_a[0] == 1.0
    assert env._drawer_unlocked()[0]

    # Step 2: release gripper, approach handle, grasp, pull open
    step_act(0.0, 0.0, -1.0)
    step_act(0.0, 0.0, -1.0)
    for _ in range(25):
        delta = env._handle_pos()[0] - env.ee_pos[0]
        if np.linalg.norm(delta) < 0.04:
            break
        ax, ay = np.clip(delta / 0.14, -1.0, 1.0)
        step_act(float(ax), float(ay), -1.0)
    step_act(0.0, 0.0, 1.0)
    assert env.holding[0] == HOLD_HANDLE
    for _ in range(6):
        step_act(0.0, -1.0, 1.0)
    assert env.drawer_pos[0] >= DRAWER_OPEN_THRESH
    assert env._block_visible()[0]

    # Step 3: release handle, move to revealed block, grasp block
    step_act(0.0, 0.0, -1.0)
    step_act(0.0, 0.0, -1.0)
    assert env.holding[0] == HOLD_NONE
    for _ in range(20):
        delta = env.block_pos[0] - env.ee_pos[0]
        if np.linalg.norm(delta) < 0.04:
            break
        ax, ay = np.clip(delta / 0.14, -1.0, 1.0)
        step_act(float(ax), float(ay), -1.0)
    step_act(0.0, 0.0, 1.0)
    assert env.holding[0] == HOLD_BLOCK

    # Step 4: carry block to goal tray, verify holding does NOT score yet, then release
    for _ in range(25):
        delta = TRAY_CENTER - env.ee_pos[0]
        if np.linalg.norm(delta) < 0.04:
            break
        ax, ay = np.clip(delta / 0.14, -1.0, 1.0)
        step_act(float(ax), float(ay), 1.0)
    assert sum(rewards) == 0.0  # held block cannot score!

    _, final_r, final_done = step_act(0.0, 0.0, -1.0)
    if not final_done:
        _, final_r, final_done = step_act(0.0, 0.0, -1.0)

    assert final_done
    assert final_r == 1.0
    assert all(r == 0.0 for r in rewards[:-1])


def test_closed_fist_cannot_vacuum_grasp_block() -> None:
    env = MiniWorkbenchEnv(num_envs=1, task_name="pick_block", seed=3)
    env.grip[0] = 1.0
    # Move onto block while keeping gripper already closed
    _move_to(env, env.block_pos[0], grip_cmd=1.0)
    assert env.holding[0] == HOLD_NONE


def test_button_c_is_edge_triggered() -> None:
    env = MiniWorkbenchEnv(num_envs=1, task_name="open_and_flip", seed=0)
    _move_to(env, BUTTON_C_POS, grip_cmd=-1.0)
    # Press once
    env.step(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), auto_reset=False)
    assert env.button_c[0] == 1.0
    # Staying closed on button should NOT flicker it back off
    env.step(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), auto_reset=False)
    assert env.button_c[0] == 1.0
    # Release and press again SHOULD toggle back off
    env.step(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), auto_reset=False)
    env.step(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), auto_reset=False)
    env.step(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), auto_reset=False)
    assert env.button_c[0] == 0.0


@pytest.mark.parametrize("task_name", list(ATOMIC_SKILLS) + list(COMPOSITIONAL_TASKS))
def test_all_tasks_step_and_autoreset(task_name: str) -> None:
    env = MiniWorkbenchEnv(num_envs=16, task_name=task_name, seed=0)
    rng = np.random.default_rng(123)
    for _ in range(50):
        acts = rng.uniform(-1.0, 1.0, size=(16, 3)).astype(np.float32)
        obs, rew, done, info = env.step(acts, auto_reset=True)
        assert obs.shape == (16, OBS_DIM)
        assert rew.shape == (16,)
        assert done.shape == (16,)
        assert np.all(np.isfinite(obs))
        assert np.all(np.isfinite(rew))


def test_randomized_layout_varies_poses_without_overlap() -> None:
    env = MiniWorkbenchEnv(num_envs=256, task_name="double_lock_pick_place", seed=7, randomize_layout=True)
    obs = env.get_obs()
    # Fixture coordinates must vary across envs and match observation slots
    assert np.std(env.sw_a_pos[:, 0]) > 0.05
    assert np.std(env.drawer_x) > 0.05
    assert np.std(env.tray_center[:, 0]) > 0.05
    np.testing.assert_allclose(obs[:, 25:27], env.sw_a_pos)
    np.testing.assert_allclose(obs[:, 27:29], env.btn_c_pos)
    np.testing.assert_allclose(obs[:, 29:31], env.tray_center)
    # Station clearance: Switch A, Button C, and Tray never collide
    d_ab = np.linalg.norm(env.sw_a_pos - env.btn_c_pos, axis=-1)
    d_bt = np.linalg.norm(env.btn_c_pos - env.tray_center, axis=-1)
    assert float(d_ab.min()) > 0.20
    assert float(d_bt.min()) > 0.25
    # Drawer handle (even fully open) stays cleanly above slider track
    open_handle_y = env.drawer_handle_y0 - 0.40
    assert float((open_handle_y - env.slider_y).min()) > 0.30


def test_snapshot_and_restore_roundtrip() -> None:
    env = MiniWorkbenchEnv(num_envs=8, task_name="unlock_open_pick_place", seed=11, randomize_layout=True)
    rng = np.random.default_rng(0)
    for _ in range(12):
        env.step(rng.uniform(-1.0, 1.0, size=(8, 3)).astype(np.float32), auto_reset=False)
    snap_all = env.snapshot_states()
    obs_before = env.get_obs().copy()
    step_before = env.step_count.copy()

    # Mutate env via reset + stepping, then restore exact state
    env.reset()
    env.step(rng.uniform(-1.0, 1.0, size=(8, 3)).astype(np.float32), auto_reset=False)
    env.restore_states(np.arange(8, dtype=np.int32), snap_all, reset_step_count=False)
    np.testing.assert_allclose(env.get_obs(), obs_before)
    np.testing.assert_array_equal(env.step_count, step_before)

    # Single-env slice restoration resets step_count when requested
    one = snap_all.take_one(3)
    env.restore_states(np.array([0], dtype=np.int32), [one], reset_step_count=True)
    np.testing.assert_allclose(env.get_obs()[0], obs_before[3])
    assert int(env.step_count[0]) == 0
