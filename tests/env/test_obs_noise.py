"""Encoder noise is sampled per tick. Marker and object noise follow capture times."""

import numpy as np
import pytest

from hydra import compose, initialize

from src.observations.cpu_env import SO101LiftEnv, RuntimeEnvConfig, markers_visible, obs_dim_for, state_dim_for
from src.observations.marker_noise import pos_noise_sigmas


# Behavioral tests use distinct values per knob so the per-channel oracles
# catch a key mix-up.
SIGMAS = {
    "qpos_sigma": 0.005,
    "marker_rot_sigma": 0.02,
    "tag_px_noise": 0.4,
    "tag_depth_factor": 2.0,
    "live_sigma": 0.004,
    "precise_sigma": 0.002,
}

# Two previous actions and both position and rotation for each marker.
QPOS = slice(0, 6)
QVEL = slice(6, 12)
MARKER_AGE = slice(24, 26)
LIVE = slice(26, 29)
LIVE_AGE = 29
PREV_ACTIONS = slice(30, 42)
_STATE_DIM = state_dim_for(2, True)
CENTER = slice(_STATE_DIM + 64, _STATE_DIM + 67)
PRECISE_AGE = CENTER.stop
OBS_DIM = obs_dim_for(2, True)


@pytest.fixture(scope="module")
def cfg():
    with initialize(config_path="../../conf", version_base=None):
        return compose(config_name="config")


# These tests exercise the marker-rotation obs slices, so they pin the (non-default)
# marker_include_rot=True layout; the indices/OBS_DIM below assume it.
def _lift(cfg, obs_noise):
    runtime = RuntimeEnvConfig(obs_noise=obs_noise, marker_include_rot=True)
    return SO101LiftEnv(env_cfg=cfg.lift_env, cfg=runtime)


def _zero_action():
    return np.zeros(6, dtype=np.float32)


def test_no_noise_produces_deterministic_obs(cfg):
    """obs_noise=None → identical obs from identical seeds."""
    env = _lift(cfg, obs_noise=None)
    env.reset(seed=0)
    obs_a, *_ = env.step(_zero_action())
    env.reset(seed=0)
    obs_b, *_ = env.step(_zero_action())
    assert np.array_equal(obs_a, obs_b)


def test_noise_perturbs_obs_relative_to_clean(cfg):
    """With noise enabled, obs differs from the clean obs at the same true state."""
    env_clean = _lift(cfg, obs_noise=None)
    env_noisy = _lift(cfg, obs_noise=SIGMAS)

    env_clean.reset(seed=0)
    env_noisy.reset(seed=0)
    obs_clean, *_ = env_clean.step(_zero_action())
    obs_noisy, *_ = env_noisy.step(_zero_action())

    assert not np.allclose(obs_clean, obs_noisy)


def test_constant_obs_dims_are_not_noised(cfg):
    env_clean = _lift(cfg, obs_noise=None)
    env_noisy = _lift(cfg, obs_noise=SIGMAS)

    env_clean.reset(seed=0)
    env_noisy.reset(seed=0)
    obs_clean, *_ = env_clean.step(_zero_action())
    obs_noisy, *_ = env_noisy.step(_zero_action())

    # Prev actions are commanded values, not measurements — must not be noised.
    assert np.array_equal(obs_clean[PREV_ACTIONS], obs_noisy[PREV_ACTIONS])
    # Marker/channel ages are frame-schedule timing, not measurements — identical
    # too (detection here is geometric-only, so it matches across the two envs).
    assert np.array_equal(obs_clean[MARKER_AGE], obs_noisy[MARKER_AGE])
    assert obs_clean[LIVE_AGE] == obs_noisy[LIVE_AGE]
    assert obs_clean[PRECISE_AGE] == obs_noisy[PRECISE_AGE]


def test_per_step_noise_magnitude_matches_derived_sigmas(cfg):
    """Per-tag position noise is anisotropic in the camera frame: projected onto
    each tag's own ray, the depth component matches the depth sigma and the
    lateral component the lateral sigma that src.observations.marker_noise derives from that
    tag's live distance and size. The cube channels are isotropic: live and
    precise-center noise match their own sigmas per axis. qpos/qvel and the
    rotation channels stay isotropic too."""
    env_clean = _lift(cfg, obs_noise=None)
    env_noisy = _lift(cfg, obs_noise=SIGMAS)

    cam = env_noisy.tag_cam_pos       # position, for the camera-frame noise geometry
    focal = env_noisy._focal_px
    kdepth = SIGMAS["tag_depth_factor"]
    # (obs pos slice, obs rot slice, tag size) per arm marker, in obs order.
    tags = [(slice(12, 15), slice(15, 18), env_noisy._marker_tag_sizes[0]),
            (slice(18, 21), slice(21, 24), env_noisy._marker_tag_sizes[1])]

    n_samples = 500
    norm_depth = []      # depth component / depth_sigma  -> N(0,1)
    norm_lat_sq = []     # |lateral|^2 / lateral_sigma^2  -> chi^2 with 2 dof (mean 2)
    rot_diffs = []       # rotation channels stay isotropic
    live_diffs = []      # isotropic live-centroid noise
    precise_diffs = []   # isotropic precise-center noise
    qpos_diffs = np.empty((n_samples, 6))
    qvel_diffs = np.empty((n_samples, 6))
    for i in range(n_samples):
        env_clean.reset(seed=i)
        env_noisy.reset(seed=i)
        oc, *_ = env_clean.step(_zero_action())
        on, *_ = env_noisy.step(_zero_action())
        qpos_diffs[i] = on[QPOS] - oc[QPOS]
        qvel_diffs[i] = on[QVEL] - oc[QVEL]
        marker_vis = markers_visible(env_noisy.data, env_noisy.marker_site_ids, env_noisy.tag_cam)
        for slot, (pos_sl, rot_sl, size) in enumerate(tags):
            if not marker_vis[slot]:
                continue  # a hidden tag holds a stale pose in both envs -> zero diff
            true_pos = oc[pos_sl]
            noise = on[pos_sl] - oc[pos_sl]
            lat_s, dep_s, depth_dir = pos_noise_sigmas(
                true_pos, cam, size, focal, SIGMAS["tag_px_noise"], kdepth)
            depth_c = noise @ depth_dir
            lat_c = noise - depth_c * depth_dir
            norm_depth.append(depth_c / dep_s)
            norm_lat_sq.append((lat_c @ lat_c) / (lat_s * lat_s))
            rot_diffs.append(on[rot_sl] - oc[rot_sl])
        # The spawn guarantees both-view live detection, so both envs serve
        # fresh channels at the same capture instants: the diff is the noise.
        live_diffs.append(on[LIVE] - oc[LIVE])
        precise_diffs.append(on[CENTER] - oc[CENTER])

    norm_depth = np.array(norm_depth)
    norm_lat_sq = np.array(norm_lat_sq)
    rot_diffs = np.array(rot_diffs)
    assert len(norm_depth) > 100, "too few tag-visible samples"

    # After dividing by its own derived sigma, the depth component is unit-normal.
    np.testing.assert_allclose(norm_depth.std(), 1.0, rtol=0.15)
    # Bound the sample mean in standard-error units rather than relying on one
    # particular RNG stream from unrelated camera-cloud sampling.
    np.testing.assert_allclose(
        norm_depth.mean(), 0.0, atol=4.0 / np.sqrt(len(norm_depth)))
    # The lateral part spans the 2D image plane: |lateral|^2/lateral_sigma^2 is
    # chi-squared with 2 dof, mean 2.
    np.testing.assert_allclose(norm_lat_sq.mean(), 2.0, rtol=0.15)
    # Rotation noise is unchanged (isotropic marker_rot_sigma on every axis).
    np.testing.assert_allclose(rot_diffs.std(), SIGMAS["marker_rot_sigma"], rtol=0.15)
    # Cube channels: isotropic per-axis sigmas, each from its own knob.
    np.testing.assert_allclose(np.array(live_diffs).std(),
                               SIGMAS["live_sigma"], rtol=0.15)
    np.testing.assert_allclose(np.array(precise_diffs).std(),
                               SIGMAS["precise_sigma"], rtol=0.15)

    # qpos noise std matches; qvel = (qpos_t - qpos_{t-1})/dt inherits sqrt(2)*qpos_sigma/dt.
    np.testing.assert_allclose(qpos_diffs.std(axis=0).mean(), SIGMAS["qpos_sigma"], rtol=0.15)
    qvel_sigma = np.sqrt(2.0) * SIGMAS["qpos_sigma"] / env_noisy._step_dt
    np.testing.assert_allclose(qvel_diffs.std(axis=0).mean(), qvel_sigma, rtol=0.15)


def test_depth_noise_dominates_lateral(cfg):
    """The whole point of the anisotropy: along the camera ray the position noise
    is many times larger than in the image plane."""
    env_clean = _lift(cfg, obs_noise=None)
    env_noisy = _lift(cfg, obs_noise=SIGMAS)
    cam = env_noisy.tag_cam_pos       # position, for the camera-frame noise geometry
    depth_abs, lat_abs = [], []
    for i in range(150):
        env_clean.reset(seed=i)
        env_noisy.reset(seed=i)
        oc, *_ = env_clean.step(_zero_action())
        on, *_ = env_noisy.step(_zero_action())
        vis = markers_visible(env_noisy.data, env_noisy.marker_site_ids, env_noisy.tag_cam)
        for slot, pos_sl in enumerate((slice(12, 15), slice(18, 21))):
            if not vis[slot]:
                continue
            depth_dir = (oc[pos_sl] - cam) / np.linalg.norm(oc[pos_sl] - cam)
            noise = on[pos_sl] - oc[pos_sl]
            depth_c = noise @ depth_dir
            depth_abs.append(abs(depth_c))
            lat_abs.append(np.linalg.norm(noise - depth_c * depth_dir))
    assert np.mean(depth_abs) > 5.0 * np.mean(lat_abs)


def test_noise_does_not_corrupt_true_state(cfg):
    """The reward path uses true cube/ee state; noise must not leak into self.data."""
    env = _lift(cfg, obs_noise=SIGMAS)
    env.reset(seed=0)
    pre_cube = env._get_cube_pos().copy()
    env.step(_zero_action())  # serving the observation adds encoder noise
    post_cube = env._get_cube_pos()
    # _get_cube_pos reads from self.data — must remain physically meaningful (unchanged
    # apart from physics; with zero action and 1 step, cube hardly moves).
    assert np.linalg.norm(post_cube - pre_cube) < 0.01
    # Reward info uses true grasped/dist — both sane (no NaN, no extreme values).
    obs, reward, term, trunc, info = env.step(_zero_action())
    assert np.isfinite(reward)
    assert isinstance(info["grasped"], (bool, np.bool_))


def test_lift_env_compatible_with_noise(cfg):
    env = _lift(cfg, obs_noise=SIGMAS)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    # Prev actions are zero immediately after reset (no action has been taken yet).
    assert np.array_equal(obs[PREV_ACTIONS], np.zeros(12, dtype=np.float32))


def test_prev_actions_track_last_two_actions(cfg):
    """After stepping, obs[PREV_ACTIONS] = [a(t-1), a(t)] (12 dims = 2 actions * 6 joints)."""
    env = _lift(cfg, obs_noise=None)
    env.reset(seed=0)
    a0 = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6], dtype=np.float32)
    a1 = np.array([-0.7, 0.8, -0.9, 0.4, -0.3, 0.2], dtype=np.float32)
    obs0, *_ = env.step(a0)
    # After first step: slot 0 still zero, slot 1 = a0.
    np.testing.assert_array_equal(obs0[PREV_ACTIONS][:6], np.zeros(6, dtype=np.float32))
    np.testing.assert_allclose(obs0[PREV_ACTIONS][6:], a0)
    obs1, *_ = env.step(a1)
    # After second step: slot 0 = a0, slot 1 = a1.
    np.testing.assert_allclose(obs1[PREV_ACTIONS][:6], a0)
    np.testing.assert_allclose(obs1[PREV_ACTIONS][6:], a1)
