"""CPU-only admission test for finite tabletop layouts.

Solve for fingertip poses, then interpolate actuator references through the
fitted XML drives. Check contacts after *every* MuJoCo step. Only the IK
scratch data teleports. These paths test physical feasibility only. They
bypass the policy action interface and firmware profile.
"""
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from src.sim.geometry import FIXED_JAW_NAMES, MOVING_JAW_NAMES, opposed_grip
from src.tasks.placement import placement, settled
from src.workbench.interactions import HIGH, SPRING, TRAVEL
from src.workbench.layouts import TAP_LIMIT, candidates
from src.workbench.world import TRAYS, _geom_name, bounds, half_size, object_geoms


class Unreachable(ValueError):
    pass


class Replay:
    def __init__(self, model, layout, subjects, *, opened=False, high=False):
        self.model = m = model
        self.scratch = mj.MjData(m)
        self.data = d = mj.MjData(m)
        self.joints = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        self.dofs = m.jnt_dofadr[m.actuator_trnid[:, 0]]
        self.previous = np.array([0., -.8, .4, 1.58, 0., .6])
        d.qpos[self.joints] = d.ctrl[:] = d.act[:] = self.previous
        for name, pose in zip(subjects, layout.poses, strict=True):
            d.joint(("cube" if name == "sponge" else name)+"_joint").qpos[:] = pose
        if layout.mount:
            for name, pos in zip(TRAYS, layout.trays, strict=True):
                d.mocap_pos[m.body(name).mocapid[0]] = pos
            d.mocap_pos[m.body("fixture_mount").mocapid[0]] = layout.mount
        self.travel = m.joint("drawer_slide").range[1]
        d.joint("drawer_slide").qpos[0] = self.travel*opened
        self.toggle = d.joint("toggle_slide")
        self.toggle.qpos[0] = TRAVEL*high
        self.weight = -m.body("toggle").mass[0]*m.opt.gravity[2]
        self.fixed = {m.geom(n).id for n in FIXED_JAW_NAMES}
        self.jaws = self.fixed | {m.geom(n).id for n in MOVING_JAW_NAMES}
        self.fingers = {i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name in
                        ("gripper", "moving_jaw_so101_v1")}
        self.floor = m.geom("floor").id
        self.parts = {m.geom(_geom_name(n)).id: object_geoms(m, n) for n in subjects}
        self.loose = {g for parts in self.parts.values() for g in parts}
        self.steps = 0
        mj.mj_forward(m, d)
        self.check(None, None)

    def check(self, target, support):
        touched = False
        parts = self.parts.get(target, (target,))
        for c in self.data.contact:
            a, b = c.geom
            if (a == self.floor and b in self.loose) or (b == self.floor and a in self.loose):
                continue
            if a in parts or b in parts:
                other = b if a in parts else a
                if other in self.fingers:
                    touched |= other in self.jaws or target not in self.loose
                    continue
                if other == support:
                    continue
            names = [self.model.geom(g).name or self.model.body(self.model.geom_bodyid[g]).name
                     for g in (a, b)]
            raise Unreachable(f"collision at {self.steps}: {names}")
        return touched

    def advance(self):
        h = self.toggle.qpos[0]
        self.toggle.qfrc_applied[0] = self.weight + SPRING*((TRAVEL if h > TRAVEL/2 else 0.)-h)
        mj.mj_step(self.model, self.data)
        self.steps += 1

    def go(self, x, y, z, opening, tilt=0., angle=0., *, target=None, support=None, steps=85,
           hold=0):
        m, d, ik = self.model, self.data, self.scratch

        def residual(q):
            ik.qpos[self.joints] = [*q, opening]
            mj.mj_kinematics(m, ik)
            rot = ik.body("gripper").xmat.reshape(3, 3)
            return np.r_[ik.site("gripperframe").xpos-[x, y, z],
                         .04*(q[1:4].sum()-np.pi/2+tilt),
                         .04*(rot[1, 0]*np.cos(angle)-rot[0, 0]*np.sin(angle))]

        pan = -np.arctan2(y, x)
        q = least_squares(residual, [pan, -.3, .5, 1.4, angle+pan],
                          bounds=m.actuator_ctrlrange[:5].T, gtol=1e-10).x
        if np.linalg.norm(residual(q)[:3]) > .005:
            raise Unreachable(f"IK failed at {(x, y, z)}")
        destination = np.r_[q, opening]
        touched = False
        for t in range(steps+40+hold):
            f = min(1., (t+1)/steps)
            goal = self.previous+(destination-self.previous)*(.5-.5*np.cos(np.pi*f))
            bias = d.qfrc_bias[self.dofs]/m.actuator_gainprm[:, 0]
            d.ctrl[:] = np.clip(goal+bias, *m.actuator_ctrlrange.T)
            self.advance()
            touched |= self.check(target, support)
            if t >= steps+40:
                obj = d.geom(target)
                if (obj.xpos[2] < .10 or abs(obj.xpos[1]) > .055
                        or not opposed_grip(m, d, target, self.jaws, self.fixed)):
                    raise Unreachable("interrupted hold")
        self.previous = destination
        return touched

    def tap(self, name):
        target = self.model.geom(_geom_name(name))
        obj = self.data.body(target.bodyid[0])
        x, y, z = obj.xpos.copy()
        # Lower the fixed tip onto the top and withdraw without a pinch.
        self.go(x+.020, y, .08, .20, .18)
        touched = self.go(x+.020, y, 2*z+.001, .20, target=target.id)
        self.go(x+.020, y, .122, .20, .35, target=target.id)
        if not touched or np.linalg.norm(obj.xpos-[x, y, z]) > TAP_LIMIT:
            raise Unreachable(f"missed tap on {name}")

    def pick(self, name, *, hold=0):
        m, d = self.model, self.data
        geom = m.geom(_geom_name(name))
        obj = d.body(geom.bodyid[0])
        x, y, z = obj.xpos
        angle = np.arctan2(-obj.xmat[0], obj.xmat[3])
        axis = np.array([np.cos(angle), np.sin(angle)])
        width = half_size(m, name)[1]
        # At zero tilt the inner fixed pad is 20 mm behind the site.
        # Keep it 6 mm off the near face during descent. Approximate the
        # moving fingertip arc locally, then preload the fitted drive.
        approach = [x, y]+(.014-width)*axis
        # Keep the lower moving mesh clear of the floor for shallow cartons.
        pinch_z = max(z+.002, .012)
        closed = (2*width-.017)/.076-.035
        self.go(*approach, .062, .53, .10, angle)
        self.go(*approach, pinch_z, .53, 0., angle)
        self.go(*(approach+.006*axis), pinch_z, closed, 0., angle, target=geom.id)
        self.go(*approach, .06, closed, .1, angle, target=geom.id)
        self.go(.22, 0., .123, closed, .28, angle, target=geom.id, steps=120, hold=hold)
        if obj.xpos[2] < .1 or not opposed_grip(m, d, geom.id, self.jaws, self.fixed):
            raise Unreachable("missed lift")
        return closed, angle

    def place(self, name, side, *, hold=0):
        m, d = self.model, self.data
        geom = m.geom(_geom_name(name))
        closed, angle = self.pick(name, hold=hold)
        tx, ty = d.body(TRAYS[side]).xpos[:2]
        self.go(tx, ty, .106, closed, .24, angle, target=geom.id, steps=130)
        self.go(tx, ty, .052, closed, .06, angle, target=geom.id)
        if not opposed_grip(m, d, geom.id, self.jaws, self.fixed):
            raise Unreachable("lost carry")
        base = m.geom(TRAYS[side]+"_base").id
        self.go(tx, ty, .036, .47, 0., angle, target=geom.id, support=base)
        self.go(tx, ty, .122, .47, .3, angle, target=geom.id, support=base)
        if not any(base in c.geom and self.loose_target(geom.id, c) for c in d.contact):
            raise Unreachable("no tray contact")

    def loose_target(self, target, contact):
        return contact.geom1 in self.parts[target] or contact.geom2 in self.parts[target]

    def verify_release(self, name, side, cfg, steps):
        """Require the full withdrawal and quiet contact window, even after landing."""
        m, d = self.model, self.data
        target = m.geom(_geom_name(name))
        obj = d.body(target.bodyid[0])
        base = m.geom(TRAYS[side]+"_base").id
        limits = m.geom_size[base, :2]-cfg.wall
        joint = m.body_jntadr[m.geom_bodyid[target.id]]
        velocity = d.joint(joint).qvel
        for _ in range(cfg.settle_ticks*steps):
            self.advance()
            touched = self.check(target.id, base)
            center, extent = bounds(m, d, self.parts[target.id])
            delta = center-d.geom(base).xpos
            on_base = any(base in c.geom and self.loose_target(target.id, c) for c in d.contact)
            released = placement(delta[:2], extent[:2], -limits, limits, rim=cfg.rim,
                                 carried=True, carrying=False, on_base=on_base, clear=not touched)[3]
            distance = np.linalg.norm(d.site("gripperframe").xpos-obj.xpos)
            if not settled(released, distance, np.linalg.norm(velocity[:3]), np.linalg.norm(velocity[3:]), cfg):
                raise Unreachable("unstable release")

    def fixture(self, name, positive):
        switch = name == "switch"
        if switch and positive:
            path = [(.2, .07, .28, .55), (.222, .034, .28, .22), (.246, .030, .28, .22),
                    (.246, .092, .28, .28), (.215, .10, .28, .40)]
        elif switch:
            path = [(.214, .133, .15, .39), (.275, .135, .15, .42),
                    (.275, .052, .15, .22), (.275, .135, .15, .42)]
        else:
            start, finish = (.304, .304-self.travel) if positive else (.304-self.travel, .304)
            path = [(.23, .14, .21, .48), (start, .094, .21, .31), (start, .045, .21, .14),
                    (finish+(-.022 if positive else .017), .045, .21, .1),
                    (finish, .045, .21, .13), (finish, .112, .21, .36)]
        device = self.model.geom("paddle" if switch else "pull_bar").id
        y = self.data.geom(device).xpos[1]
        touched = False
        for x, z, opening, tilt in path:
            touched |= self.go(x, y, z, opening, tilt, target=device)
        self.go(.22, 0., .133, .42, .4)
        fraction = (self.toggle.qpos[0]/TRAVEL if switch else
                    self.data.joint("drawer_slide").qpos[0]/self.travel)
        if not touched or (fraction if positive else 1-fraction) < HIGH/TRAVEL:
            raise Unreachable(f"{name} {positive} ended at {fraction}")


def verified_layouts(env, subjects):
    """Check each active request against the fitted scene before admitting the bank."""
    model = env.model
    bank = tuple(candidates(model, subjects))
    for i, layout in enumerate(bank):
        name = "reset"
        try:
            for opened in (False, True):
                for high in (False, True):
                    Replay(model, layout, subjects, opened=opened, high=high)
            for name, active in zip(subjects, layout.active, strict=True):
                if not active:
                    continue
                Replay(model, layout, subjects, opened=True, high=True).tap(name)
                for side in (0, 1):
                    replay = Replay(model, layout, subjects, opened=True, high=True)
                    replay.place(name, side, hold=env.required)
                    replay.verify_release(name, side, env.w.machine, env.steps)
                    if replay.steps > env.limit*env.steps:
                        raise Unreachable("delivery exceeds episode budget")
            for name in ("switch", "drawer"):
                replay = Replay(model, layout, subjects)
                replay.fixture(name, True)
                replay.fixture(name, False)
        except Unreachable as error:
            raise Unreachable(f"Layout {i}, {name}: {error}") from error
    return bank
