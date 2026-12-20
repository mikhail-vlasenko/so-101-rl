"""Dense-stereo preprocessing, consistency filtering and cloud contracts."""

from dataclasses import replace

import numpy as np

from real.tracking.dense_stereo import (
    SGBMCandidate,
    disparity_range_from_depths,
    disparity_to_cloud,
    inpaint_sponge_tags,
    left_right_validity,
    voxel_downsample,
    load_config,
)


def test_deployment_uses_the_stage2_frozen_candidate_and_point_gate():
    config = load_config()

    assert config.frozen_sgbm_candidate == SGBMCandidate(7, 15, 150, 2, 2)
    assert config.min_deployment_valid_points == 128


def test_disparity_range_is_derived_and_rounded_for_sgbm(stereo_rectification):
    minimum, count = disparity_range_from_depths(
        np.array([0.25, 0.50]), stereo_rectification,
        replace(load_config(), disparity_margin_px=4))

    assert minimum == 6
    assert count == 32


def test_left_right_validity_uses_opposite_disparity_signs():
    left = np.full((2, 8), 2.0, dtype=np.float32)
    right = np.full((2, 8), -2.0, dtype=np.float32)
    right[:, 3] = -4.0

    valid, residual, right_x = left_right_validity(left, right, 0.5)

    assert not valid[:, :2].any()
    assert valid[:, 2:5].all()
    assert not valid[:, 5].any()
    assert right_x[0, 4] == 2
    assert residual[0, 4] == 0.0


def test_inpainting_removes_sponge_tag_but_not_table_tag():
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    image[:, :15] = 80
    tags = {
        "1": {"corners": [[3, 3], [8, 3], [8, 8], [3, 8]]},
        "10": {"corners": [[20, 3], [25, 3], [25, 8], [20, 8]]},
    }

    _, mask = inpaint_sponge_tags(image, tags, dilate_px=0, radius_px=2)

    assert mask[5, 5]
    assert not mask[5, 22]


def test_disparity_cloud_applies_masks_consistency_and_base_transform():
    disparity = np.full((3, 6), 2.0, dtype=np.float32)
    reverse = np.full((3, 6), -2.0, dtype=np.float32)
    left_mask = np.zeros((3, 6), dtype=bool)
    left_mask[1, 2:5] = True
    right_mask = np.zeros((3, 6), dtype=bool)
    right_mask[1, :3] = True
    Q = np.array([[1.0, 0.0, 0.0, -2.0],
                  [0.0, 1.0, 0.0, -1.0],
                  [0.0, 0.0, 0.0, 10.0],
                  [0.0, 0.0, 1.0, 0.0]])
    T = np.eye(4)
    T[:3, 3] = (0.2, 0.0, 0.0)

    result = disparity_to_cloud(
        disparity, reverse, left_mask, right_mask, Q, T,
        replace(load_config(), workspace_z_m=(-1.0, 10.0)),
        (np.array([-2.0, -2.0]), np.array([2.0, 2.0])))

    assert result.left_mask_pixels == 3
    assert result.correspondence_rejected == 0
    assert result.points_base.shape == (3, 3)
    np.testing.assert_allclose(result.points_base[:, 2], 5.0)
    np.testing.assert_allclose(result.points_base[0], (0.2, 0.0, 5.0))


def test_voxel_downsampling_keeps_first_point_and_its_confidence():
    points = np.array([[0.001, 0.0, 0.0], [0.002, 0.0, 0.0],
                       [0.020, 0.0, 0.0]])
    confidence = np.array([0.5, 0.6, 0.9])

    reduced, reduced_confidence = voxel_downsample(points, confidence, 0.01)

    np.testing.assert_array_equal(reduced, points[[0, 2]])
    np.testing.assert_allclose(reduced_confidence, confidence[[0, 2]])
