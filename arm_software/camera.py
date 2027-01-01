"""Camera/video input abstraction shared by live capture and benchmarking.

[可修改] 换摄像头时通常不需要改这里：
    python -m arm_software camera-scan
    python -m arm_software camera-test --camera 1 ...
只有换采集后端（DirectShow/MSMF/厂商 SDK）时才需要扩展 VideoSource。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def backend_code(name: str) -> int:
    """Translate a CLI backend name to an OpenCV VideoCapture backend."""

    key = name.strip().lower()
    aliases = {
        "auto": cv2.CAP_ANY,
        "any": cv2.CAP_ANY,
        "dshow": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
        "msmf": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
    }
    if key not in aliases:
        raise ValueError(f"unsupported camera backend {name!r}; use auto, dshow or msmf")
    return int(aliases[key])


class VideoSource:
    """One camera index or one video file, exposed through a tiny read API.

    ``read()`` returns ``(ok, BGR frame)`` exactly like ``cv2.VideoCapture``.
    Keeping this adapter means camera tests, saved videos and future camera SDKs
    share the same evaluator.
    """

    def __init__(
        self,
        *,
        camera: int | None = None,
        path: str | Path | None = None,
        backend: str = "auto",
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
    ):
        if (camera is None) == (path is None):
            raise ValueError("provide exactly one of camera index or video path")
        self.camera = camera
        self.path = None if path is None else str(path)
        self.backend_name = backend
        self.requested = {"width": width, "height": height, "fps": fps}
        if camera is not None:
            self.source_label = f"camera:{camera}"
            self.capture = cv2.VideoCapture(int(camera), backend_code(backend))
        else:
            self.source_label = f"video:{self.path}"
            self.capture = cv2.VideoCapture(self.path)
        self.opened = bool(self.capture.isOpened())
        if self.opened and camera is not None:
            if width is not None:
                self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
            if height is not None:
                self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
            if fps is not None:
                self.capture.set(cv2.CAP_PROP_FPS, float(fps))

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.opened:
            return (False, None)
        ok, frame = self.capture.read()
        if not ok or frame is None:
            return (False, None)
        # Normalise rare one-channel frame returns from capture devices.
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        return (True, frame)

    def fourcc(self) -> str:
        code = int(self.capture.get(cv2.CAP_PROP_FOURCC))
        if code == 0:
            return ""
        return "".join(chr((code >> (8 * index)) & 0xFF) for index in range(4)).strip("\x00 ")

    def describe(self) -> dict[str, Any]:
        def prop(prop_id: int) -> float:
            try:
                return float(self.capture.get(prop_id))
            except cv2.error:
                return -1.0

        try:
            backend_actual = str(self.capture.getBackendName())
        except cv2.error:
            backend_actual = "unknown"
        width = prop(cv2.CAP_PROP_FRAME_WIDTH)
        height = prop(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = prop(cv2.CAP_PROP_FPS)
        return {
            "source": self.source_label,
            "requested_backend": self.backend_name,
            "actual_backend": backend_actual,
            "opened": self.opened,
            "requested": dict(self.requested),
            "negotiated": {
                "width_px": int(round(width)) if width > 0 else None,
                "height_px": int(round(height)) if height > 0 else None,
                "reported_fps": round(fps, 3) if fps > 0 else None,
                "fourcc": self.fourcc(),
            },
        }

    def release(self) -> None:
        if getattr(self, "capture", None) is not None:
            self.capture.release()
            self.capture = None  # type: ignore[assignment]

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.release()


@dataclass(frozen=True)
class CameraProbe:
    index: int
    opened: bool
    width_px: int | None
    height_px: int | None
    reported_fps: float | None
    backend: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "opened": self.opened,
            "width_px": self.width_px,
            "height_px": self.height_px,
            "reported_fps": self.reported_fps,
            "backend": self.backend,
            "error": self.error,
        }


def probe_cameras(max_index: int = 4, *, backend: str = "auto") -> list[CameraProbe]:
    """Try camera indices 0..max_index inclusive without changing any settings."""

    if max_index < 0:
        raise ValueError("max_index must be >= 0")
    results: list[CameraProbe] = []
    for index in range(max_index + 1):
        source: VideoSource | None = None
        try:
            source = VideoSource(camera=index, backend=backend)
            if not source.opened:
                results.append(CameraProbe(index, False, None, None, None, backend))
                continue
            ok, frame = source.read()
            description = source.describe()
            info = description["negotiated"]
            results.append(
                CameraProbe(
                    index=index,
                    opened=bool(ok),
                    width_px=int(frame.shape[1]) if ok and frame is not None else info["width_px"],
                    height_px=int(frame.shape[0]) if ok and frame is not None else info["height_px"],
                    reported_fps=info["reported_fps"],
                    backend=description["actual_backend"],
                    error=None if ok else "opened but first frame could not be read",
                )
            )
        except Exception as exc:  # camera drivers can raise platform-specific errors
            results.append(CameraProbe(index, False, None, None, None, backend, str(exc)))
        finally:
            if source is not None:
                source.release()
    return results
