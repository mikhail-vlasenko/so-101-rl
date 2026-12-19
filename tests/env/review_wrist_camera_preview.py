"""Opt-in wrist-camera framing probe; no policy training or production XML edits.

Run with MUJOCO_GL=egl conda run -n mujoco_env pytest
tests/env/review_wrist_camera_preview.py -v -s --basetemp=/tmp/wrist-camera-probe

Uses the upstream Menagerie camera pose and retained bracket mesh as an
uncalibrated candidate. The bracket is visual-only and massless: this probe
does not model the added physical payload. Poses are kinematic illustrations,
not validated collision-free trajectories. Artifacts go to pytest's tmp_path.
"""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
from PIL import Image, ImageDraw


@pytest.mark.parametrize("fovy", [61, 90, 110])
def test_wrist_camera_preview(tmp_path, fovy):
    root = Path(__file__).resolve().parents[2]
    scene = root / "so101/scene_lift.xml"
    baseline = mujoco.MjModel.from_xml_path(str(scene))
    spec = mujoco.MjSpec.from_file(str(scene))
    gripper = next(body for body in spec.bodies if body.name == "gripper")
    # Upstream robotstudio_so101/so101.xml camera_mount candidate geometry.
    gripper.add_camera(
        name="explore_wrist_cam", pos=[-0.00296, 0.05436, -0.05310],
        quat=[0.958280, -0.285792, -0.001556, 0.004547], fovy=fovy,
    )
    spec.add_mesh(
        name="explore_bracket",
        file=str(root / "so101/assets/wrist_roll_follower_so101_camera_mount.stl"),
    )
    gripper.add_geom(
        name="explore_bracket", type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="explore_bracket", pos=[0, -0.000218, 0.00095],
        quat=[0, 1, 0, 0], group=2, mass=0, contype=0, conaffinity=0,
        rgba=[1, 0.82, 0.12, 1],
    )
    model = spec.compile()
    assert model.nq == baseline.nq
    assert model.nv == baseline.nv
    assert model.nu == baseline.nu
    np.testing.assert_array_equal(model.body_mass, baseline.body_mass)
    np.testing.assert_array_equal(model.body_inertia, baseline.body_inertia)
    camera_id = model.camera("explore_wrist_cam").id
    assert model.cam_bodyid[camera_id] == model.body("gripper").id

    data = mujoco.MjData(model)
    options = mujoco.MjvOption()
    options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    # In particular, never render the eval-only cube_tag site into RGB input.
    options.sitegroup[:] = 0
    overview = mujoco.MjvCamera()
    overview.lookat[:] = [0.18, 0, 0.08]
    overview.distance = 0.65
    overview.azimuth = 135
    overview.elevation = -35
    names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
             "wrist_roll", "gripper")
    poses = {
        "raised": [0, -0.5, 0.5, 1.5, 0, 1.0],
        "approach": [0, 0, -1.0, 1.5, 0, 1.0],
        "low": [0, 1.0, -1.0, 1.5, 0, 1.0],
        "rolled": [0, 1.0, -1.0, 1.5, 0.5, 1.0],
    }
    cube_adr = model.joint("cube_joint").qposadr[0]
    data.qpos[cube_adr:cube_adr + 3] = [0.337, 0, 0.0125]
    data.qpos[cube_adr + 3:cube_adr + 7] = [1, 0, 0, 0]
    canvas = Image.new("RGB", (1280, 4 * 352), "white")
    draw = ImageDraw.Draw(canvas)
    metadata = []
    with mujoco.Renderer(model, height=320, width=320) as renderer:
        for row, (label, pose) in enumerate(poses.items()):
            for name, angle in zip(names, pose, strict=True):
                data.qpos[model.joint(name).qposadr[0]] = angle
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=overview, scene_option=options)
            external = Image.fromarray(renderer.render())
            renderer.update_scene(data, camera=camera_id, scene_option=options)
            wrist = Image.fromarray(renderer.render())
            renderer.enable_segmentation_rendering()
            segmentation = renderer.render()
            cube_pixels = np.count_nonzero(
                (segmentation[:, :, 0] == model.geom("cube_geom").id)
                & (segmentation[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM))
            renderer.disable_segmentation_rendering()
            assert wrist.size == (320, 320)
            # Area reduction matches the low-resolution visual RL hypothesis.
            views = [external, wrist]
            for size in (32, 16):
                reduced = wrist.resize((size, size), Image.Resampling.BOX)
                views.append(reduced.resize((320, 320), Image.Resampling.NEAREST))
            for col, (view, title) in enumerate(zip(
                views, ("overview", "wrist 320", "wrist 32", "wrist 16"), strict=True
            )):
                canvas.paste(view, (col * 320, row * 352 + 32))
                draw.text((col * 320 + 8, row * 352 + 8),
                          f"{label}: {title}, FOV {fovy}", fill="black")
            relative = ((data.geom("cube_geom").xpos - data.cam_xpos[camera_id])
                        @ data.cam_xmat[camera_id].reshape(3, 3))
            depth = -relative[2]
            half_view = depth * np.tan(np.deg2rad(model.cam_fovy[camera_id]) / 2)
            metadata.append({
                "pose": label, "joint_angles_rad": pose,
                "vertical_fov_deg": fovy,
                "cube_visible_pixels_at_320": int(cube_pixels),
                "camera_position_m": data.cam_xpos[camera_id].tolist(),
                "camera_rotation": data.cam_xmat[camera_id].reshape(3, 3).tolist(),
                "cube_center_in_fov_without_occlusion": bool(
                    depth > 0 and np.max(np.abs(relative[:2])) < half_view),
                "cube_center_depth_m": float(depth),
            })
    assert not np.allclose(metadata[0]["camera_position_m"],
                           metadata[2]["camera_position_m"])
    assert not np.allclose(metadata[2]["camera_rotation"],
                           metadata[3]["camera_rotation"])
    assert any(item["cube_center_in_fov_without_occlusion"] for item in metadata)
    canvas.save(tmp_path / "wrist_camera_preview.png")
    (tmp_path / "wrist_camera_preview.json").write_text(json.dumps(metadata, indent=2))
    print(f"Preview artifacts: {tmp_path}")
