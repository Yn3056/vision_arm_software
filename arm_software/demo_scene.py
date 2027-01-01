"""Deterministic synthetic venue for offline rehearsal.

The default board is a top view of the **700 x 500 mm** field (X spans 700 mm
vertically in the image, Y spans 500 mm horizontally).  The three coloured
cubes are **50 x 50 x 50 mm** at a nominal 1.2 px/mm, i.e. about 60 x 60 px.
It is only a repeatable stand-in for real camera samples.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import AppConfig
from .geometry import NominalCalibration


SYNTHETIC_SEED = 20261229


def _int_points(points: list[tuple[float, float]]) -> np.ndarray:
    return np.round(np.asarray(points, dtype=np.float64)).astype(np.int32)


def make_synthetic_scene(config: AppConfig, calibration: NominalCalibration) -> np.ndarray:
    """Draw the venue floor grid, neutral bins, origin axes and three cubes.

    The camera is centred over the field centre at nominal height
    ``config.field.max_height_mm``.  The rendering is orthographic; this is a
    deterministic stand-in for the real perspective camera, not a calibration.
    """

    height, width = calibration.height_px, calibration.width_px
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx - (width - 1) / 2.0) / (width / 2.0)
    ny = (yy - (height - 1) / 2.0) / (height / 2.0)
    vignette = 1.0 - 0.035 * (nx * nx + ny * ny)
    base_bgr = np.asarray([214.0, 219.0, 222.0], dtype=np.float32)
    image = np.clip(base_bgr[None, None, :] * vignette[:, :, None], 0, 255).astype(np.uint8)

    field = config.field
    x_min, x_max = -field.x_span_mm / 2.0, field.x_span_mm / 2.0
    y_min, y_max = -field.y_span_mm / 2.0, field.y_span_mm / 2.0
    grid_color = (192, 197, 201)
    outline_color = (150, 159, 167)
    grid_step_mm = 50.0
    for x_mm in np.arange(x_min, x_max + 1e-6, grid_step_mm):
        start = calibration.mm_to_px(float(x_mm), y_min)
        end = calibration.mm_to_px(float(x_mm), y_max)
        cv2.line(image, _int_points([start])[0], _int_points([end])[0], grid_color, 1, cv2.LINE_AA)
    for y_mm in np.arange(y_min, y_max + 1e-6, grid_step_mm):
        start = calibration.mm_to_px(x_min, float(y_mm))
        end = calibration.mm_to_px(x_max, float(y_mm))
        cv2.line(image, _int_points([start])[0], _int_points([end])[0], grid_color, 1, cv2.LINE_AA)
    field_mm = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
    cv2.polylines(
        image,
        [_int_points(calibration.project_mm_polygon(field_mm))],
        True,
        outline_color,
        2,
        cv2.LINE_AA,
    )

    # Caption in the otherwise empty bottom band inside the field outline.
    caption = f"FIELD {int(field.x_span_mm)} x {int(field.y_span_mm)} mm (SIM)"
    caption_px = calibration.mm_to_px(x_min + 30.0, y_max - 20.0)
    cv2.putText(
        image,
        caption,
        (int(caption_px[0]), int(caption_px[1]) + 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.53,
        (105, 116, 126),
        1,
        cv2.LINE_AA,
    )

    for bin_spec in config.bins:
        corners = calibration.rotated_rect_corners_mm(bin_spec.center_mm, bin_spec.size_mm, 0.0)
        points = _int_points(calibration.project_mm_polygon(corners))
        cv2.fillPoly(image, [points], (65, 72, 80), cv2.LINE_AA)
        cv2.polylines(image, [points], True, (156, 164, 172), 2, cv2.LINE_AA)
        label = f"BIN {bin_spec.bin_id.upper()}"
        scale = 0.60
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        center = _int_points([calibration.mm_to_px(*bin_spec.center_mm)])[0]
        cv2.putText(
            image,
            label,
            (int(center[0] - tw / 2), int(center[1] + th / 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (235, 238, 240),
            1,
            cv2.LINE_AA,
        )

    origin = _int_points([calibration.origin])[0]
    axis_color = (76, 84, 92)
    axis_length_mm = 58.0 / calibration.scale
    x_tip = _int_points([calibration.mm_to_px(axis_length_mm, 0.0)])[0]
    y_tip = _int_points([calibration.mm_to_px(0.0, axis_length_mm)])[0]
    cv2.arrowedLine(image, tuple(origin), tuple(x_tip), axis_color, 2, cv2.LINE_AA, tipLength=0.16)
    cv2.arrowedLine(image, tuple(origin), tuple(y_tip), axis_color, 2, cv2.LINE_AA, tipLength=0.16)
    cv2.putText(image, "+X", (int(origin[0] + 9), int(x_tip[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.49, axis_color, 1, cv2.LINE_AA)
    cv2.putText(image, "+Y", (int(y_tip[0] - 4), int(origin[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.49, axis_color, 1, cv2.LINE_AA)
    cv2.circle(image, tuple(origin), 5, axis_color, -1, cv2.LINE_AA)
    cv2.circle(image, tuple(origin), 10, axis_color, 1, cv2.LINE_AA)
    cv2.putText(image, "ORIGIN (0,0)", (int(origin[0] + 15), int(origin[1] + 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, axis_color, 1, cv2.LINE_AA)

    for block in config.synthetic_blocks:
        corners_mm = calibration.rotated_rect_corners_mm(
            (block.x_mm, block.y_mm), (block.side_mm, block.side_mm), block.yaw_deg
        )
        points_float = np.asarray(calibration.project_mm_polygon(corners_mm), dtype=np.float64)
        shadow = _int_points([(float(u + 4.0), float(v + 5.5)) for u, v in points_float])
        # Neutral grey shadow cannot enter any saturated colour mask.
        cv2.fillPoly(image, [shadow], (177, 183, 185), cv2.LINE_AA)
        points = _int_points([tuple(point) for point in points_float])
        fill = config.color(block.class_id).bgr
        cv2.fillPoly(image, [points], fill, cv2.LINE_AA)
        cv2.polylines(image, [points], True, fill, 1, cv2.LINE_AA)

    rng = np.random.default_rng(SYNTHETIC_SEED)
    grain = rng.normal(0.0, 0.65, (height, width, 1)).astype(np.float32)
    image = np.clip(image.astype(np.float32) + grain, 0, 255).astype(np.uint8)
    return image
