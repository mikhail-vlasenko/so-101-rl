"""Print joint limits and gripper positions for waypoints and joint sweeps."""

from pathlib import Path

import mujoco
import numpy as np

from src.control.robot_spec import EE_SITE_NAME, JOINT_NAMES


CANDIDATES = [
    [ 0.0, -1.4, 1.2,  0.0, 0.0, 0.5],
    [ 0.7, -1.4, 1.2,  0.0, 0.0, 0.5],
    [-0.7, -1.4, 1.2,  0.0, 0.0, 0.5],
    [ 0.0, -1.4, 1.0, -0.3, 0.0, 0.1],
]


def main():
    xml = Path(__file__).resolve().parents[1] / "so101/scene.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    joints = [model.joint(name) for name in JOINT_NAMES]
    for joint in joints:
        low, high = joint.range
        print(f"{joint.name}: [{low:.3f}, {high:.3f}] rad")
    addresses = [joint.qposadr[0] for joint in joints]
    poses = [("zeros", np.zeros(6))]
    poses.extend((f"waypoint {i}", q) for i, q in enumerate(CANDIDATES))
    for angle in np.linspace(-1.5, 1.5, 7):
        poses.append((f"lift={angle:+.2f}", [0, angle, -1, 1.5, 0, 0]))
        poses.append((f"elbow={angle:+.2f}", [0, 1, angle, 1.5, 0, 0]))
    for label, q in poses:
        data.qpos[addresses] = q
        mujoco.mj_forward(model, data)
        ee = data.site(EE_SITE_NAME).xpos
        print(f"{label:14s} q={np.round(q, 2).tolist()} -> ee={ee.round(3).tolist()}")


if __name__ == "__main__":
    main()
