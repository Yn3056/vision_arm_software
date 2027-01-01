"""Single entry point for the overall vision algorithm.

The rest of the program (demo, camera benchmark, future real controller) talks
to this facade instead of choosing HSV functions itself:

    frame ──► VisionPipeline.analyze() ──► VisionResult
                                      ├─ detections (pixel geometry, always)
                                      └─ targets    (contract, only if calibrated)

替换算法时保持 ``VisionResult``/``VisionTarget`` 不变，后续渲染、相机评测和
控制模拟器就可以继续使用。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import AppConfig, load_config
from .geometry import NominalCalibration
from .vision import VisionResult, analyze_nominal, label_sample


class VisionPipeline:
    """Two explicit modes, so mock mm coordinates never masquerade as real data.

    ``uncalibrated``
        Real camera/photos.  Detects 50 mm cubes in pixels only.  This is the
        mode used while choosing a camera and tuning HSV thresholds.

    ``nominal_mock``
        Fixed-size synthetic board only.  Also produces nine-field targets in
        millimetres using ``config.calibration``.  This is an interface drill,
        not a measurement of a real camera.

    [可修改] 后续接入真实标定时，新增一个例如 ``calibrated`` 模式：复用同一个
    pixel detector，只替换像素→毫米的 Conversion / calib_id，并保留九字段契约。
    """

    def __init__(
        self,
        config: AppConfig,
        mode: str = "uncalibrated",
        calibration: NominalCalibration | None = None,
    ):
        if mode not in {"uncalibrated", "nominal_mock"}:
            raise ValueError("mode must be 'uncalibrated' or 'nominal_mock'")
        self.config = config
        self.mode = mode
        self.calibration = calibration
        if mode == "nominal_mock":
            self.calibration = calibration or NominalCalibration(config.calibration)

    @classmethod
    def from_config_file(
        cls, path: str | Path, mode: str = "uncalibrated"
    ) -> "VisionPipeline":
        return cls(load_config(path), mode=mode)

    def analyze(
        self,
        frame_bgr: np.ndarray,
        frame_id: int,
        stamp_ms: int | None = None,
    ) -> VisionResult:
        """Detect cubes and return pixel geometry plus (mode-dependent) targets."""

        if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("VisionPipeline expects an HxWx3 BGR frame")
        if self.mode == "nominal_mock":
            assert self.calibration is not None
            return analyze_nominal(frame_bgr, self.config, self.calibration, frame_id, stamp_ms)
        return label_sample(frame_bgr, self.config, frame_id, stamp_ms)
