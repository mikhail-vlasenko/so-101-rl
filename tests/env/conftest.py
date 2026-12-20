"""Shared CPU reference scene for observation tests."""

import pytest
from hydra import compose, initialize


@pytest.fixture(scope="module")
def cpu_lift_cfg():
    with initialize(config_path="../../conf", version_base=None):
        cfg = compose(config_name="config")
    return cfg.lift_env
