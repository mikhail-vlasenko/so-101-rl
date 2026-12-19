"""One USB wrist preview or the calibrated stereo marker rig.

The wrist feed is a framing aid. It uses a single explicitly selected V4L2
device with no calibration or tag detector. The square view is a center crop
at the configured wrist resolution. Neither stream sends motor commands.
Both modes share the Runner camera claim with native tools.
"""

from __future__ import annotations

import threading
from contextlib import ExitStack

import cv2

from real.vision.camera import set_exposure, v4l2_set
from real.vision.detect import make_detector
from real.marker_spec import MARKER_EXPOSURE, MARKER_GAIN
from real.vision.overlay import annotate_detections
from real.vision.pose import PoseEstimator
from real.vision.stereo_rig import CAMERA_NAMES, open_rig_camera, rig_device_index

from panel.registry import Resource
from panel.runner import ResourceBusyError, Runner
from panel.streamer import FrameBox

HOLDER_NAME = "the panel's camera stream"
JPEG_QUALITY = 80
WRIST_VIEWS = ("wrist", "crop")


def publish(box: FrameBox, frame) -> None:
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    box.publish(jpeg.tobytes())


class CameraService:
    def __init__(self, runner: Runner) -> None:
        self._runner = runner
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._stop_flag = threading.Event()
        self._devices: list[int] = []
        self.boxes: dict[str, FrameBox] = {}
        self.mode: str | None = None
        self.error: str | None = None
        self.exposure: int | None = None
        self.gain: int | None = None
        self._session = ExitStack()

    def is_running(self) -> bool:
        return self.mode is not None and not self._stop_flag.is_set()

    def start(self, family: str, exposure: int, gain: int) -> None:
        with self._lock, ExitStack() as session:
            self._claim(session)
            threads = []
            devices = []
            for name in CAMERA_NAMES:
                detector = make_detector(family)
                session.callback(detector.close)
                cap, matrix, dist = open_rig_camera(name, exposure=exposure, gain=gain)
                session.callback(cap.release)
                devices.append(rig_device_index(name))
                threads.append(threading.Thread(
                    target=self._capture, args=(name, cap, detector, PoseEstimator(matrix, dist), None),
                    daemon=True))
            self._devices = devices
            self.exposure, self.gain = exposure, gain
            self._begin(session, threads, "stereo", CAMERA_NAMES)

    def start_wrist(self, device: int, size: int) -> None:
        with self._lock, ExitStack() as session:
            self._claim(session)
            cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
            session.callback(cap.release)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open /dev/video{device}. Check the USB camera and device index.")
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            thread = threading.Thread(target=self._capture,
                                      args=("wrist", cap, None, None, size), daemon=True)
            self._begin(session, [thread], "wrist", WRIST_VIEWS)

    def _claim(self, session: ExitStack) -> None:
        if self.is_running():
            raise ResourceBusyError("Stop the current preview before switching cameras")
        self._close()
        self._runner.claim_external(HOLDER_NAME, {Resource.CAMERA})
        session.callback(self._runner.release_external, HOLDER_NAME)

    def _begin(self, session, threads, mode, names) -> None:
        self.boxes = {name: FrameBox() for name in names}
        self.error = None
        self._stop_flag.clear()
        self._threads = threads
        self._session = session.pop_all()
        self.mode = mode
        for thread in threads:
            thread.start()

    def _capture(self, name, cap, detector, estimator, size) -> None:
        try:
            while not self._stop_flag.is_set():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Camera read failed ({name})")
                if name == "wrist":
                    height, width = frame.shape[:2]
                    side = min(height, width)
                    x, y = (width-side)//2, (height-side)//2
                    crop = cv2.resize(frame[y:y+side, x:x+side], (size, size),
                                      interpolation=cv2.INTER_AREA)
                    publish(self.boxes["crop"], crop)
                else:
                    dets = detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                    annotate_detections(frame, dets, estimator)
                    seen = sorted(d.id for d in dets)
                    cv2.putText(frame, f"{name}   IDs {seen}   exposure {self.exposure}   gain {self.gain}",
                                (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                publish(self.boxes[name], frame)
        except (RuntimeError, cv2.error, ValueError) as exc:
            self.error = str(exc)
            self._stop_flag.set()
            # Never join the current reader. Release even with no browser connected.
            threading.Thread(target=self._close_failed, args=(self._session,), daemon=True).start()

    def _close_failed(self, session: ExitStack) -> None:
        with self._lock:
            if self._session is session:
                self._close()

    def _close(self) -> None:
        self._stop_flag.set()
        for thread in self._threads:
            thread.join(timeout=10)
            if thread.is_alive():
                raise RuntimeError("Camera thread refused to stop")
        self._threads.clear()
        self._devices.clear()
        self._session.close()
        self.mode = None

    def stop(self) -> None:
        with self._lock:
            self._close()
            self.error = None

    def set_exposure(self, value: int) -> None:
        with self._lock:
            for device in self._devices:
                set_exposure(value, device)
            self.exposure = value

    def set_gain(self, value: int) -> None:
        with self._lock:
            for device in self._devices:
                v4l2_set("gain", value, device)
            self.gain = value


def default_settings() -> dict:
    return {"exposure": MARKER_EXPOSURE, "gain": MARKER_GAIN}
