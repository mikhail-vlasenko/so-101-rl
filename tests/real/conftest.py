"""Synthetic stereo geometry for online and offline camera tests."""

import numpy as np
import pytest


@pytest.fixture
def stereo_rectification():
    from real.calib.calibrate_stereo import StereoRectification

    main = np.array([[100.0, 0.0, 4.0, 0.0],
                     [0.0, 100.0, 3.0, 0.0],
                     [0.0, 0.0, 1.0, 0.0]])
    aux = main.copy()
    aux[0, 3] = -10.0
    return StereoRectification(
        image_size=(8, 6),
        T_aux_main=np.eye(4),
        rotations={"main": np.eye(3), "aux": np.eye(3)},
        projections={"main": main, "aux": aux},
        Q=np.eye(4),
        valid_rois={"main": (0, 0, 8, 6), "aux": (0, 0, 8, 6)},
        anchor_reference_T_aux_main=None,
    )
