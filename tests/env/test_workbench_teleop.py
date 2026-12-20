"""Simulated joystick requests through IK, servo limits and live goal checks."""
import numpy as np
import pytest

from src.workbench import Goal, generate, settings
from src.workbench.teleop import Command, Teleop


@pytest.fixture(scope="module")
def cfg():
    return settings()


def ticks(sim, command, count):
    for _ in range(count):
        sim.step(command)


def tip(sim):
    return sim.world.data.site("gripperframe").xpos.copy()


def test_sticks_move_in_table_coordinates_and_fine_input_accumulates(cfg):
    def displacement(command):
        w = generate(24, cfg)
        sim = Teleop(w, w.goals[0], cfg)
        ticks(sim, Command(), 15)
        start = tip(sim)
        ticks(sim, command, 12)
        ticks(sim, Command(), 8)
        return tip(sim)-start

    normal = displacement(Command(right=1))
    fine = displacement(Command(right=1, fine=True))
    assert normal[0] > .06 and np.linalg.norm(normal[1:]) < .02
    assert .12 < fine[0]/normal[0] < .4
    assert displacement(Command(forward=.3, fine=True))[1] > .002
    assert displacement(Command(up=-1))[2] < -.06


def test_tilt_assist_near_table_and_at_wrist_stop(cfg):
    w = generate(29, cfg)
    sim = Teleop(w, w.goals[0], cfg)
    ticks(sim, Command(), 10)
    start = tip(sim)
    ticks(sim, Command(vertical=True), 40)
    assert np.linalg.norm(tip(sim)-start) < .01
    ticks(sim, Command(up=-1), 11)
    ticks(sim, Command(pitch=-1), 10)
    axis = w.data.joint("wrist_roll").xaxis
    assert axis[2] < .95
    ticks(sim, Command(vertical=True), 24)
    assert axis[2] > .99


def test_cartesian_controls_can_pick_and_place(cfg):
    """Test-only feedback using known poses. The live controller sees no target."""
    w = generate(29, cfg, "sort")
    sim = Teleop(w, Goal("inside", "sponge", "teal_tray"), cfg)
    d = w.data
    sponge = d.geom("cube_geom")
    target = w.supports["teal_tray"].center(w.model, d)

    def yaw(axis):
        return np.arctan2(axis[1], axis[0])

    def move(xy, height):
        for _ in range(60):
            roll = yaw(d.body("gripper").xmat.reshape(3, 3)[:, 0])
            angle = (narrow-roll+np.pi/2) % np.pi - np.pi/2
            delta = np.r_[xy, height]-tip(sim)
            if np.linalg.norm(delta) < .0025 and abs(angle) < .05:
                break
            speed = np.clip(delta*28, -1, 1)
            sim.step(Command(*speed, roll=np.clip(angle*3, -1, 1), vertical=True))
        ticks(sim, Command(), 5)

    ticks(sim, Command(), 8)
    source = sponge.xpos[:2].copy()
    narrow = yaw(sponge.xmat.reshape(3, 3)[:, 1])
    move(source, .075)
    move(source, .015)
    ticks(sim, Command(grip=-.55), 15)
    move(source, .128)
    assert "lift" in sim.monitor.earned
    move(target[:2], .090)
    move(target[:2], .031)
    assert not sim.success
    ticks(sim, Command(grip=.65), 10)
    ticks(sim, Command(up=1), 23)
    assert sim.success and "release" in sim.monitor.earned
    assert sim.score == sum(sim.monitor.rewards.values())
    done = d.time
    sim.step(Command(right=1))
    assert d.time == done
