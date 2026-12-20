"""One local, simulation-only table. The client clocks one bounded tick per POST.

All GL operations run on the same thread. A fresh reset replaces the session,
invalidating outstanding commands from other tabs. No background integration,
serial access or script launch. Sample the pad only on a live request.
"""
from __future__ import annotations

import asyncio
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated
from uuid import uuid4

import cv2
from fastapi import APIRouter, HTTPException, Request
import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from src.control.robot_spec import EE_SITE_NAME


router = APIRouter(prefix="/api/workbench")
Axis = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]


class Reset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = Field(ge=0, le=2**31-1)
    layout: str | None
    goal: int = Field(ge=0)


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session: str
    frame: int = Field(ge=0)
    right: Axis
    forward: Axis
    up: Axis
    roll: Axis
    pitch: Axis
    grip: Axis
    fine: StrictBool
    vertical: StrictBool
    overhead: StrictBool


def jpeg(renderer):
    ok, encoded = cv2.imencode(".jpg", renderer.render()[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("Workbench JPEG encoding failed")
    return "data:image/jpeg;base64," + b64encode(encoded).decode("ascii")


class Views:
    def __init__(self, model):
        from src.workbench.viewer import scene_options

        self.options = scene_options()
        self.cam = mujoco.MjvCamera()
        self.cam.azimuth = 90
        model.vis.map.shadowclip = .42
        model.vis.global_.offwidth, model.vis.global_.offheight = 768, 512
        self.table = mujoco.Renderer(model, height=512, width=768)
        self.wrist = mujoco.Renderer(model, height=192, width=192)

    def close(self):
        self.wrist.close()
        self.table.close()

    def images(self, data, overhead):
        self.cam.elevation = -90 if overhead else -49
        self.cam.distance = .61 if overhead else .69
        self.cam.lookat[:] = [.21, 0., .02 if overhead else .066]
        self.options.geomgroup[5] = 1
        self.table.update_scene(data, camera=self.cam, scene_option=self.options)
        # A vertical plumb line is visible in the operator view only. It
        # follows the gripper site and never snaps to objects or goals.
        scene = self.table.scene
        tip = data.site(EE_SITE_NAME).xpos
        if tip[2] > .003:
            line = scene.geoms[scene.ngeom]
            scene.ngeom += 1
            mujoco.mjv_initGeom(line, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3),
                                np.zeros(3), np.eye(3).ravel(), np.array([1., .18, .45, 1.], np.float32))
            mujoco.mjv_connector(line, mujoco.mjtGeom.mjGEOM_LINE, 2., tip, np.r_[tip[:2], .002])
        self.options.geomgroup[5] = 0
        self.wrist.update_scene(data, camera="wrist", scene_option=self.options)
        return jpeg(self.table), jpeg(self.wrist)


class Table:
    def __init__(self):
        self.thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workbench")
        self.views = None
        self.pad = None
        self.cfg = None
        self.session = None

    def close(self):
        if self.views is not None:
            self.thread.submit(self.views.close).result()
        self.thread.shutdown()
        if self.pad is not None:
            self.pad.close()

    def reset(self, req: Reset):
        from panel.workbench_pad import Pad
        from src.workbench import generate, settings
        from src.workbench.teleop import Teleop
        from src.workbench.world import LAYOUTS

        if req.layout is not None and req.layout not in LAYOUTS:
            raise HTTPException(422, "Unknown Workbench layout")
        if self.cfg is None:
            self.cfg = settings()
            self.pad = Pad()
        world = generate(req.seed, self.cfg, req.layout)
        if req.goal >= len(world.goals):
            raise HTTPException(422, "Goal unavailable in this scene")
        sim = Teleop(world, world.goals[req.goal], self.cfg)
        if self.views is not None:
            self.views.close()
        self.views = Views(world.model)
        self.sim = sim
        self.session = uuid4().hex
        self.frame = 0
        self.fine = False
        return dict(layout=world.layout, goals=[str(g) for g in world.goals],
                    rewards=sim.monitor.rewards, tick_ms=sim.dt*1000, **self.state(False))

    def step(self, req: Input):
        from src.workbench.teleop import Command

        if req.session != self.session or req.frame != self.frame:
            raise HTTPException(409, "Scene changed or stale frame. Reset to take control.")
        pad = self.pad.sample()
        keyboard = Command(right=req.right, forward=req.forward, up=req.up, roll=req.roll,
                           pitch=req.pitch, grip=req.grip, fine=req.fine, vertical=req.vertical)
        command = keyboard if keyboard != Command() else pad
        self.fine = command.fine
        self.sim.step(command)
        self.frame += 1
        return self.state(req.overhead)

    def state(self, overhead):
        sim = self.sim
        d = sim.world.data
        overview, wrist = self.views.images(d, overhead)
        gap = np.linalg.norm(d.geom("fixed_jaw_sph_tip1").xpos-d.geom("moving_jaw_sph_tip1").xpos)
        return dict(session=self.session, frame=self.frame, overview=overview, wrist=wrist,
                    height=round(d.site(EE_SITE_NAME).xpos[2]*1000), gap=round(gap*1000),
                    connected=self.pad.device is not None, fine=self.fine,
                    score=sim.score, success=sim.success, earned=sorted(sim.monitor.earned),
                    time=round(d.time, 1))


@router.post("/reset")
async def reset(request: Request, body: Reset):
    table = request.app.state.workbench
    return await asyncio.get_running_loop().run_in_executor(table.thread, table.reset, body)


@router.post("/step")
async def step(request: Request, body: Input):
    table = request.app.state.workbench
    return await asyncio.get_running_loop().run_in_executor(table.thread, table.step, body)
