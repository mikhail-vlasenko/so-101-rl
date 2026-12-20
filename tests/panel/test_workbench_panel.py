"""Exercise the local table without opening a display or physical controller."""
import errno
from types import SimpleNamespace

from evdev import ecodes
from fastapi.testclient import TestClient

from panel import workbench, workbench_pad
from panel.app import create_app
from src.workbench.teleop import Command


class PadDevice:
    def absinfo(self, code):
        return SimpleNamespace(value={
            ecodes.ABS_X: 255, ecodes.ABS_Y: 0, ecodes.ABS_RX: 128, ecodes.ABS_RY: 0,
            ecodes.ABS_Z: 0, ecodes.ABS_RZ: 255, ecodes.ABS_HAT0Y: -1,
        }[code])

    def active_keys(self):
        return [ecodes.BTN_TR, ecodes.BTN_SOUTH]

    def close(self):
        self.closed = True


def test_dualsense_axes_and_disconnect(monkeypatch):
    device = PadDevice()
    monkeypatch.setattr(workbench_pad, "find_dualsense", lambda: device)
    pad = workbench_pad.Pad()
    assert pad.sample() == Command(right=1, forward=1, up=1, roll=0, pitch=1, grip=-1,
                                   vertical=True, fine=True)

    def unplug():
        raise OSError(errno.ENODEV, "Disconnected")

    monkeypatch.setattr(device, "active_keys", unplug)
    assert pad.sample() == Command()
    assert device.closed and pad.device is None


class TestViews:
    __test__ = False

    def __init__(self, model):
        self.closed = False

    def images(self, data, overhead):
        assert not self.closed
        return ("top" if overhead else "angle"), "wrist"

    def close(self):
        self.closed = True


def test_panel_runs_one_tick_and_rejects_stale_control(monkeypatch):
    monkeypatch.setattr(workbench, "Views", TestViews)
    monkeypatch.setattr(workbench_pad, "find_dualsense", lambda: PadDevice())
    reset = dict(layout="sort", seed=29, goal=0)
    with TestClient(create_app()) as client:
        assert "/static/workbench.js" in client.get("/workbench").text
        url = "/api/workbench/"
        assert client.post(url+"reset", json=dict(reset, layout="bogus")).status_code == 422
        assert client.post(url+"reset", json=dict(reset, goal=90)).status_code == 422
        scene = client.post(url+"reset", json=reset).json()
        assert "INSIDE(sponge, teal_tray)" in scene["goals"]
        body = dict(session=scene["session"], frame=0, right=0, forward=0, up=0, roll=0, pitch=0,
                    grip=0, fine=False, vertical=False, overhead=True)
        for invalid in [dict(body, grip=-2), dict(body, hardware=True)]:
            assert client.post(url+"step", json=invalid).status_code == 422
        frame = client.post(url+"step", json=body).json()
        assert frame["connected"] and frame["fine"] and frame["overview"] == "top"
        assert frame["frame"] == 1
        assert client.post(url+"step", json=body).status_code == 409
        views = client.app.state.workbench.views
        second = client.post(url+"reset", json=dict(reset, goal=1)).json()
        assert views.closed and second["frame"] == 0
        assert client.post(url+"step", json=dict(body, frame=1)).status_code == 409
    assert client.app.state.workbench.views.closed
