"""Close-range occlusion of the mounted wrist camera by a real drawer geom."""
import os

import mujoco
import numpy as np
import pytest

from src.workbench import generate, settings
from src.workbench.teleop import Command, Teleop
from src.workbench.viewer import scene_options


def test_near_plane_is_inside_lens():
    world = generate(24, settings())
    m, d = world.model, world.data
    lens, cam = d.geom("lens_contact"), d.camera("wrist")
    local = lens.xmat.reshape(3, 3).T @ (cam.xpos-lens.xpos)
    setback = m.geom("lens_contact").size[2] + local[2]
    assert 0 < m.vis.map.znear*m.stat.extent < setback


@pytest.mark.skipif(os.environ.get("MUJOCO_GL") not in ("egl", "osmesa"),
                    reason="Offscreen render test requires MUJOCO_GL=egl or osmesa")
def test_drawer_handle_occludes_wrist_before_and_during_contact():
    cfg = settings()
    world = generate(24, cfg)
    m, d = world.model, world.data
    # A seated wrist pose with the central ray hitting the handle 13 mm away.
    joints = m.jnt_qposadr[m.actuator_trnid[:, 0]]
    d.qpos[joints] = d.ctrl[:] = d.act[:] = [.593336, .115351, .323156, .966079, -.240239, .68]
    mujoco.mj_forward(m, d)
    sim = Teleop(world, world.goals[0], cfg)
    opts = scene_options()
    opts.geomgroup[5] = 0
    cam = d.camera("wrist")
    bar, lens = m.geom("pull_bar").id, m.geom("lens_contact").id
    with mujoco.Renderer(m, height=192, width=192) as renderer:
        renderer.enable_segmentation_rendering()
        for pressing in (False, True):
            if pressing:
                for _ in range(3):
                    sim.step(Command(up=-1))
            assert any(set(c.geom) == {bar, lens} for c in d.contact) == pressing
            hit = np.array([-1], dtype=np.int32)
            distance = mujoco.mj_ray(m, d, cam.xpos, -cam.xmat.reshape(3, 3)[:, 2],
                                     opts.geomgroup, 1, -1, hit)
            assert hit[0] == bar and 0 < distance < .02
            renderer.update_scene(d, camera="wrist", scene_option=opts)
            assert (renderer.render()[94:98, 94:98, 0] == bar).all()
