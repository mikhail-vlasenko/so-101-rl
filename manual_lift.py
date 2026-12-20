"""Manually drive the SO-101 arm in the lift scene, no time limit.

Use the viewer's Control sliders to move the arm. Press R to resample the
arm and sponge. Marker colors show visibility with detector dropout disabled.

    conda run -n mujoco_env python manual_lift.py
"""

import os
import time

import mujoco
import mujoco.viewer
from hydra import compose, initialize_config_dir

from src.observations.cpu_env import SO101LiftEnv, runtime_cfg_from_hydra


def build_lift_env():
    orig_dir = os.path.dirname(os.path.abspath(__file__))
    with initialize_config_dir(config_dir=os.path.join(orig_dir, "conf"),
                               version_base=None):
        cfg = compose(config_name="config", overrides=["dr=none"])
    return SO101LiftEnv(env_cfg=cfg.lift_env, cfg=runtime_cfg_from_hydra(cfg),
                        xml_path=os.path.join(orig_dir, SO101LiftEnv.XML_PATH))


def refresh_tag_colors(env):
    """Update visibility colors at the current manual pose."""
    state = env._capture_camera_state()
    frame = env._process_frame(state)
    env._ingest_frame(env.data.time, frame)


def main():
    env = build_lift_env()
    env.reset()  # places sponge (camera-visible) + arm; ctrl set to hold pose
    model, data = env.model, env.data
    dt = model.opt.timestep
    # Refresh tag colors at the real camera's 30 fps rather than every physics
    # step — matches the rig and keeps the occlusion ray-casts cheap.
    refresh_every = max(1, round((1.0 / 30.0) / dt))

    print("Open the left panel and expand 'Control' to move each joint.")
    print("R = re-sample sponge/arm layout. Close window to exit.")

    def on_key(keycode):
        if keycode == ord("R"):
            env.reset()

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        step = 0
        while viewer.is_running():
            t0 = time.time()
            mujoco.mj_step(model, data)
            if step % refresh_every == 0:
                refresh_tag_colors(env)
            viewer.sync()
            step += 1
            # Real-time pacing so the arm moves at a natural speed.
            time.sleep(max(0.0, dt - (time.time() - t0)))


if __name__ == "__main__":
    main()
