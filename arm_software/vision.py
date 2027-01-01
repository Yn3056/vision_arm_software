"""Three-colour vision pipeline for 50 mm yellow/green/blue cubes.

Algorithm overview (all tunables below live in config/demo.json):

    BGR frame
      -> optional Gaussian blur + BGR->HSV            (preprocess_frame)
      -> per-colour HSV masks + open/close             (color_mask)
      -> external contours                             (findContours)
      -> area, side, squareness, solidity, fill gates  (_shape_metrics)
      -> subpixel centroid + minAreaRect orientation   (_image_detections)
      -> pixel-only sample labels OR calibrated targets (label_sample/analyze_nominal)

Only the final millimetre mapping is still nominal/mock.  Pixel detection is real
and works on frames from a webcam, a photo or the synthetic test board.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .config import AppConfig, ColorSpec, DetectorSpec
from .contracts import VisionTarget
from .geometry import NominalCalibration, image_yaw_from_px_edge


def monotonic_ms() -> int:
    """Milliseconds from the same monotonic clock used by the live contract."""

    return time.monotonic_ns() // 1_000_000


@dataclass(frozen=True)
class Detection:
    """One colour-shaped candidate that passed the shape gates."""

    target_id: int
    class_id: str
    bin_id: str
    center_px: tuple[float, float]
    center_mm: tuple[float, float] | None
    yaw_deg: float
    axis_px: tuple[float, float]
    area_px: float
    edge_px: tuple[float, float]
    corners_px: tuple[tuple[float, float], ...]
    size_px: tuple[float, float]
    side_px: float
    squareness: float
    solidity: float
    fill_ratio: float
    confidence: float


@dataclass(frozen=True)
class VisionResult:
    frame_id: int
    stamp_ms: int
    calib_id: str
    mode: str  # "nominal_mock" or "sample_only"
    targets: tuple[VisionTarget, ...]
    detections: tuple[Detection, ...]


# ---------------------------------------------------------------------------
# Stage 1: preprocess
# ---------------------------------------------------------------------------


def preprocess_frame(image_bgr: np.ndarray, config: AppConfig) -> np.ndarray:
    """Return the blurred BGR frame used for colour segmentation.

    [可修改] 如果换镜头/光照后噪声很大或小目标被平滑掉：
    - 先调 config/demo.json -> detector.blur_kernel（1 表示不模糊，越大越平滑）；
    - 更复杂的白平衡、去噪、镜头畸变校正可加在这个函数里，后续阶段无需改接口。
    """

    kernel = config.detector.blur_kernel
    if kernel <= 1:
        return image_bgr
    return cv2.GaussianBlur(image_bgr, (kernel, kernel), 0)


# ---------------------------------------------------------------------------
# Stage 2: colour segmentation
# ---------------------------------------------------------------------------


def color_mask(hsv: np.ndarray, color: ColorSpec, detector: DetectorSpec) -> np.ndarray:
    """Build one binary mask for one configured colour.

    [可修改] 当前算法是 HSV 阈值 + 形态学开/闭。具体阈值都在
    config/demo.json -> colors[].hsv_ranges，不需要改这个函数。
    只有在需要换分割模型（例如 Lab、颜色分类器或深度学习）时才替换这里。
    """

    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in color.hsv_ranges:
        part = cv2.inRange(
            hsv,
            np.asarray(lower, dtype=np.uint8),
            np.asarray(upper, dtype=np.uint8),
        )
        mask = cv2.bitwise_or(mask, part)
    kernel = np.ones((detector.morph_kernel, detector.morph_kernel), dtype=np.uint8)
    # Open removes colour specks.  Close reconnects a cube split by a highlight
    # or one-pixel anti-aliased seam.
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


def _raw_contours(
    image_bgr: np.ndarray, config: AppConfig
) -> list[tuple[str, np.ndarray, float]]:
    """Return (class_id, contour, area_px) for every area-eligible contour."""

    hsv = cv2.cvtColor(preprocess_frame(image_bgr, config), cv2.COLOR_BGR2HSV)
    detector = config.detector
    found: list[tuple[str, np.ndarray, float]] = []
    for color in config.colors:
        mask = color_mask(hsv, color, detector)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < detector.min_area_px:
                continue
            if detector.max_area_px is not None and area > detector.max_area_px:
                continue
            # A contour needs at least three non-collinear points for minAreaRect.
            if len(contour) < 3:
                continue
            found.append((color.class_id, contour, area))
    return found


# ---------------------------------------------------------------------------
# Stage 3: geometry / shape gates
# ---------------------------------------------------------------------------


def _shape_metrics(
    contour: np.ndarray, area_px: float, width: float, height: float
) -> tuple[float, float, float, float, float]:
    """Return side_px, squareness, solidity, fill_ratio and a shape confidence.

    [可修改] 这三个形状门槛在 config/demo.json -> detector：
    - min_squareness:  min(w,h)/max(w,h)，滤掉细长反光条；
    - min_solidity:    轮廓面积/凸包面积，滤掉不规则/破碎区域；
    - min_fill_ratio:  轮廓面积/(w*h)，滤掉空心框和只沾到一点的区域。
    50 mm 立方体在画面中仍可能因距离/分辨率显得较小，先实测再收紧门槛。
    """

    if width <= 0.0 or height <= 0.0:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    side_px = math.sqrt(width * height)
    squareness = min(width, height) / max(width, height)
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = min(1.0, area_px / hull_area) if hull_area > 0.0 else 0.0
    fill_ratio = min(1.0, area_px / (width * height))
    confidence = (max(0.0, squareness) * solidity * fill_ratio) ** (1.0 / 3.0)
    return (side_px, squareness, solidity, fill_ratio, confidence)


def _image_detections(image_bgr: np.ndarray, config: AppConfig) -> list[Detection]:
    """Full pixel-space detection on one BGR frame (no mm calibration needed).

    The processing order is deterministic: configured colour order first, then
    vertical/horizontal position.  ``target_id`` is assigned by the caller.
    """

    detections: list[Detection] = []
    class_order = {class_id: index for index, class_id in enumerate(config.class_ids)}
    detector = config.detector
    for class_id, contour, area in _raw_contours(image_bgr, config):
        color = config.color(class_id)
        rect = cv2.minAreaRect(contour)
        (rect_cx, rect_cy), (width, height), _ = rect
        side_px, squareness, solidity, fill_ratio, confidence = _shape_metrics(
            contour, area, float(width), float(height)
        )
        # [可修改] 小目标形状门槛：全部来自 config/demo.json -> detector.*。
        if side_px < detector.min_side_px:
            continue
        if detector.max_side_px is not None and side_px > detector.max_side_px:
            continue
        if squareness < detector.min_squareness:
            continue
        if solidity < detector.min_solidity:
            continue
        if fill_ratio < detector.min_fill_ratio:
            continue
        corners_raw = cv2.boxPoints(rect)
        corners = tuple((float(point[0]), float(point[1])) for point in corners_raw)
        edge = (corners[1][0] - corners[0][0], corners[1][1] - corners[0][1])
        if abs(edge[0]) + abs(edge[1]) < 1e-9:
            continue
        yaw_image = image_yaw_from_px_edge(*edge)
        radians = np.deg2rad(yaw_image)
        axis_px = (float(np.cos(radians)), float(-np.sin(radians)))
        # Centroid is less sensitive to a single noisy corner than a box corner;
        # orientation still comes from the rotated bounding rectangle.
        moments = cv2.moments(contour)
        if abs(moments["m00"]) > 1e-9:
            cx = float(moments["m10"] / moments["m00"])
            cy = float(moments["m01"] / moments["m00"])
        else:
            cx, cy = float(rect_cx), float(rect_cy)
        detections.append(
            Detection(
                target_id=0,
                class_id=class_id,
                bin_id=color.bin_id,
                center_px=(cx, cy),
                center_mm=None,
                yaw_deg=yaw_image,
                axis_px=axis_px,
                area_px=area,
                edge_px=edge,
                corners_px=corners,
                size_px=(float(width), float(height)),
                side_px=side_px,
                squareness=squareness,
                solidity=solidity,
                fill_ratio=fill_ratio,
                confidence=confidence,
            )
        )
    # Keep configured class order, then deterministic vertical/horizontal order.
    detections.sort(key=lambda item: (class_order[item.class_id], item.center_px[1], item.center_px[0]))
    return detections


# ---------------------------------------------------------------------------
# Stage 4: output adapters
# ---------------------------------------------------------------------------


def label_sample(
    image_bgr: np.ndarray,
    config: AppConfig,
    frame_id: int,
    stamp_ms: int | None = None,
) -> VisionResult:
    """Label a raw sample/camera frame in pixel terms only.

    Works for any image size.  It deliberately returns no millimetre targets:
    ordinary camera frames have not been calibrated yet.  Use this for camera
    selection and for tuning HSV/shape thresholds on real 50 mm cubes.
    """

    captured_ms = monotonic_ms() if stamp_ms is None else stamp_ms
    raw = _image_detections(image_bgr, config)
    detections = tuple(replace(item, target_id=index) for index, item in enumerate(raw, start=1))
    return VisionResult(
        frame_id=frame_id,
        stamp_ms=captured_ms,
        calib_id="UN-CALIBRATED",
        mode="sample_only",
        targets=(),
        detections=detections,
    )


def analyze_nominal(
    image_bgr: np.ndarray,
    config: AppConfig,
    calibration: NominalCalibration,
    frame_id: int,
    stamp_ms: int | None = None,
) -> VisionResult:
    """Emit contract targets using the declared synthetic-only mock mapping.

    [可修改] 这是把像素检测接到控制接口的适配层。后续做完真实标定后，
    替换/新增的应是这里的坐标映射与 calib_id，不是上面的颜色检测。
    """

    height, width = image_bgr.shape[:2]
    if (width, height) != (calibration.width_px, calibration.height_px):
        raise ValueError(
            "nominal mock analysis expects "
            f"{calibration.width_px}x{calibration.height_px}, got {width}x{height}"
        )
    captured_ms = monotonic_ms() if stamp_ms is None else stamp_ms
    workspace = config.workspace
    kept: list[Detection] = []
    targets: list[VisionTarget] = []
    for raw in _image_detections(image_bgr, config):
        x_mm, y_mm = calibration.px_to_mm(*raw.center_px)
        if not (workspace.x_min_mm <= x_mm <= workspace.x_max_mm):
            continue
        if not (workspace.y_min_mm <= y_mm <= workspace.y_max_mm):
            continue
        yaw = calibration.yaw_from_px_edge(*raw.edge_px)
        axis_px = calibration.yaw_to_px_axis(yaw)
        target_id = len(targets) + 1
        kept.append(
            replace(
                raw,
                target_id=target_id,
                center_mm=(x_mm, y_mm),
                yaw_deg=yaw,
                axis_px=axis_px,
            )
        )
        targets.append(
            VisionTarget(
                frame_id=frame_id,
                target_id=target_id,
                class_id=raw.class_id,
                valid=True,
                x_mm=x_mm,
                y_mm=y_mm,
                yaw_deg=yaw,
                stamp_ms=captured_ms,
                calib_id=calibration.id,
            )
        )
    return VisionResult(
        frame_id=frame_id,
        stamp_ms=captured_ms,
        calib_id=calibration.id,
        mode="nominal_mock",
        targets=tuple(targets),
        detections=tuple(kept),
    )
