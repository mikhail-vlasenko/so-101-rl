"""Keep app and camera tests independent of the desktop panel's history."""

import pytest

from panel import runner


@pytest.fixture(autouse=True)
def panel_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "PANEL_LOG_DIR", tmp_path / "panel_logs")
