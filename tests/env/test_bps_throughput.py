"""Dense geometry capture follows the worker schedule."""

import numpy as np
import pytest
from hydra import compose, initialize

from src.observations.cpu_env import SO101LiftEnv, runtime_cfg_from_hydra


def test_light_dr_constructs_dense_clouds_at_worker_rate(monkeypatch):
    with initialize(config_path="../../conf", version_base=None):
        cfg = compose(config_name="config", overrides=["dr=light"])
    env = SO101LiftEnv(
        env_cfg=cfg.lift_env,
        xml_path="so101/scene_lift.xml",
        cfg=runtime_cfg_from_hydra(cfg),
    )
    original_whole_view_lost = env._bps_generator.whole_view_lost
    dense_jobs = 0

    def count_dense_job(rng):
        nonlocal dense_jobs
        dense_jobs += 1
        return original_whole_view_lost(rng)

    monkeypatch.setattr(
        env._bps_generator, "whole_view_lost", count_dense_job)
    try:
        env.reset(seed=123)
        action = np.zeros(6, dtype=np.float32)
        n_steps = 60
        for _ in range(n_steps):
            env.step(action)

        duration_s = n_steps * env._step_dt
        # One boot capture plus the measured 18 Hz worker schedule, allowing
        # one capture of phase slack at either end.
        expected = 1.0 + duration_s / env._camera.object_frame_s
        assert dense_jobs == pytest.approx(expected, abs=2.0)
        assert dense_jobs < duration_s / env._camera.frame_s * 0.7
    finally:
        env.close()
