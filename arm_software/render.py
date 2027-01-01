"""Display cards for labelled samples and animated/static mock execution."""

from __future__ import annotations

import cv2
import numpy as np

from .config import AppConfig
from .drawing import (
    FONT,
    PANEL_ACCENT,
    PANEL_BG,
    PANEL_DIM,
    PANEL_MUTED,
    PANEL_OK,
    PANEL_RULE,
    PANEL_TEXT,
    PANEL_WIDTH,
    attach_panel,
    blank_panel,
    color_dot,
    draw_tag,
    panel_rule,
    put_panel_text,
    readable,
    text_width,
)
from .geometry import NominalCalibration
from .simulation import PickPlacePlan, state_after
from .vision import Detection, VisionResult


PATH_DONE = (0, 145, 245)  # BGR deep orange
PATH_FUTURE = (132, 141, 149)
PATH_HALO = (252, 252, 252)
# Magenta stays readable on yellow, green and blue cubes alike.
YAW_COLOR = (232, 72, 232)


def _int_point(point: tuple[float, float]) -> tuple[int, int]:
    return (int(round(point[0])), int(round(point[1])))


def _draw_detection_shape(
    image: np.ndarray,
    detection: Detection,
    config: AppConfig,
    *,
    emphasized: bool = False,
) -> None:
    base = config.color(detection.class_id).bgr
    points = np.round(np.asarray(detection.corners_px, dtype=np.float64)).astype(np.int32)
    overlay = image.copy()
    cv2.fillPoly(overlay, [points], base, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.10, image, 0.90, 0, image)
    outline = readable(base, 0.32)
    cv2.polylines(
        image,
        [points],
        True,
        PANEL_BG,
        (4 if emphasized else 3),
        cv2.LINE_AA,
    )
    cv2.polylines(
        image,
        [points],
        True,
        outline,
        3 if emphasized else 2,
        cv2.LINE_AA,
    )

    center = _int_point(detection.center_px)
    half = max(23.0, min(detection.size_px) * 0.42)
    dx, dy = detection.axis_px
    for sign in (-1.0, 1.0):
        end = _int_point(
            (
                detection.center_px[0] + sign * dx * half,
                detection.center_px[1] + sign * dy * half,
            )
        )
        cv2.arrowedLine(image, center, end, PANEL_BG, 4, cv2.LINE_AA, tipLength=0.24)
        cv2.arrowedLine(image, center, end, YAW_COLOR, 2, cv2.LINE_AA, tipLength=0.24)
    cv2.circle(image, center, 5, PANEL_BG, -1, cv2.LINE_AA)
    cv2.circle(image, center, 3, YAW_COLOR, -1, cv2.LINE_AA)


def _tag_lines(
    detection: Detection,
    mode: str,
    *,
    compact: bool = False,
) -> list[str]:
    name = detection.class_id.upper()
    if compact:
        return [f"#{detection.target_id}  {name}"]
    first = f"#{detection.target_id}  {name}  ->  BIN {detection.bin_id.upper()}"
    if mode == "nominal_mock":
        assert detection.center_mm is not None
        lines = [
            first,
            f"XY=({detection.center_mm[0]:.1f}, {detection.center_mm[1]:.1f}) mm   YAW={detection.yaw_deg:.1f}",
            f"CENTER_PX=({detection.center_px[0]:.1f}, {detection.center_px[1]:.1f})",
        ]
    else:
        lines = [
            first,
            f"CENTER_PX=({detection.center_px[0]:.1f}, {detection.center_px[1]:.1f})",
            f"YAW_IMAGE={detection.yaw_deg:.1f} deg (pixels only)",
        ]
    return lines


def _draw_detection_tag(
    image: np.ndarray,
    detection: Detection,
    config: AppConfig,
    mode: str,
    *,
    compact: bool = False,
) -> None:
    lines = _tag_lines(detection, mode, compact=compact)
    us = [point[0] for point in detection.corners_px]
    vs = [point[1] for point in detection.corners_px]
    min_u, max_v, min_v = min(us), max(vs), min(vs)
    height_guess = len(lines) * 20 + 12
    if min_v - height_guess - 6 >= 4:
        origin_y = int(round(min_v - height_guess - 6))
    else:
        origin_y = int(round(max_v + 6))
    origin_x = int(round(min_u))
    accent = readable(config.color(detection.class_id).bgr, 0.20)
    draw_tag(image, lines, (origin_x, origin_y), accent)


def _pad_canvas_height(image: np.ndarray, minimum_height: int) -> np.ndarray:
    if image.shape[0] >= minimum_height:
        return image.copy()
    extra = minimum_height - image.shape[0]
    padding = np.full((extra, image.shape[1], 3), PANEL_BG, dtype=np.uint8)
    return np.vstack((image, padding))


def _draw_annotation_panel(panel: np.ndarray, result: VisionResult, config: AppConfig) -> None:
    nominal = result.mode == "nominal_mock"
    put_panel_text(panel, "50 MM CUBE VISION  /  SAMPLE LABELS", 45, color=PANEL_ACCENT, scale=0.48)
    put_panel_text(panel, "NOMINAL MOCK LABELS" if nominal else "RAW SAMPLE LABELS", 86, scale=0.69)
    put_panel_text(panel, f"frame {result.frame_id:04d}  |  detections {len(result.detections):02d}", 114, color=PANEL_MUTED, scale=0.45)
    put_panel_text(
        panel,
        f"calibration {result.calib_id}" if nominal else "calibration: none (pixel labels only)",
        137,
        color=PANEL_DIM,
        scale=0.43,
    )
    panel_rule(panel, 154)

    height = panel.shape[0]
    # Each row uses roughly 100 px; leave room for the footer card.
    max_rows = max(0, (height - 154 - 255) // 100)
    shown = result.detections[:max_rows]
    if shown:
        put_panel_text(panel, f"DETECTED CONTOURS  {len(result.detections):02d}", 181, color=PANEL_MUTED, scale=0.44)
    else:
        put_panel_text(panel, "NO MATCHING CONTOUR", 190, color=PANEL_MUTED, scale=0.54)
        put_panel_text(panel, "Check lighting and the HSV ranges.", 217, color=PANEL_DIM, scale=0.42)

    first_row = 222
    for index, detection in enumerate(shown):
        top = first_row + index * 100
        color_dot(panel, 33, top - 6, config.color(detection.class_id).bgr, 7)
        put_panel_text(
            panel,
            f"#{detection.target_id}  {detection.class_id.upper()}  ->  BIN {detection.bin_id.upper()}",
            top,
            x=50,
            scale=0.54,
        )
        if nominal and detection.center_mm is not None:
            put_panel_text(
                panel,
                f"X={detection.center_mm[0]:7.2f} mm   Y={detection.center_mm[1]:7.2f} mm",
                top + 25,
                x=50,
                color=PANEL_MUTED,
                scale=0.45,
            )
            put_panel_text(
                panel,
                f"YAW={detection.yaw_deg:6.2f} deg   CENTER_PX=({detection.center_px[0]:.1f}, {detection.center_px[1]:.1f})",
                top + 49,
                x=50,
                color=PANEL_MUTED,
                scale=0.42,
            )
        else:
            put_panel_text(
                panel,
                f"CENTER_PX  U={detection.center_px[0]:.1f}   V={detection.center_px[1]:.1f}",
                top + 25,
                x=50,
                color=PANEL_MUTED,
                scale=0.45,
            )
            put_panel_text(
                panel,
                f"YAW_IMAGE={detection.yaw_deg:5.1f} deg   AREA={detection.area_px:.0f} px2",
                top + 49,
                x=50,
                color=PANEL_MUTED,
                scale=0.42,
            )
    if len(shown) < len(result.detections):
        y_more = first_row + len(shown) * 100 + 4
        put_panel_text(panel, f"+ {len(result.detections) - len(shown)} more detection(s) not listed", y_more, color=PANEL_MUTED, scale=0.44)

    footer_y = max(first_row + len(shown) * 100 + 36, 500 if shown else 285)
    if footer_y + 190 > height:
        footer_y = height - 202
    panel_rule(panel, footer_y)
    put_panel_text(panel, "READ BEFORE USING THESE LABELS", footer_y + 29, color=PANEL_ACCENT, scale=0.44)
    if nominal:
        notes = [
            "SIMULATED geometry, not a camera calibration.",
            "Yaw is gripper closing axis from +X,",
            "CCW positive, square equivalent mod 90 deg.",
            "Only targets inside the configured field become records.",
            "HSV limits are starting points for real blocks.",
            "No servo I/O and no real grasp height here.",
        ]
    else:
        notes = [
            "Uncalibrated photo: pixel labels only, no mm.",
            "Yaw is visual CCW from image-right, mod 90.",
            "Center is the minAreaRect center in pixels.",
            "Only saturated, square-like contours pass the gates.",
            "Tune HSV ranges in config/demo.json on real blocks.",
            "No contract target is emitted from this photo.",
        ]
    for index, note in enumerate(notes):
        put_panel_text(panel, note, footer_y + 57 + index * 23, color=PANEL_MUTED, scale=0.405)
    put_panel_text(panel, "OFFLINE VISION TOOLKIT  /  NO HARDWARE I/O", height - 20, color=PANEL_DIM, scale=0.39)


def render_annotation(image_bgr: np.ndarray, result: VisionResult, config: AppConfig) -> np.ndarray:
    """Return the composite original image + labelled side card."""

    canvas = _pad_canvas_height(image_bgr, 760)
    for detection in result.detections:
        _draw_detection_shape(canvas, detection, config)
    for detection in result.detections:
        _draw_detection_tag(canvas, detection, config, result.mode)
    panel = blank_panel(canvas.shape[0])
    _draw_annotation_panel(panel, result, config)
    return attach_panel(canvas, panel)


def _draw_dashed_line(
    image: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash: float = 9.0,
    gap: float = 7.0,
) -> None:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = float(np.hypot(dx, dy))
    if length < 1.0:
        return
    ux, uy = dx / length, dy / length
    position = 0.0
    while position < length:
        finish = min(position + dash, length)
        p1 = (int(round(start[0] + ux * position)), int(round(start[1] + uy * position)))
        p2 = (int(round(start[0] + ux * finish)), int(round(start[1] + uy * finish)))
        cv2.line(image, p1, p2, color, thickness, cv2.LINE_AA)
        position += dash + gap


def _draw_done_arrow(
    image: np.ndarray, start: tuple[int, int], end: tuple[int, int]
) -> None:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = float(np.hypot(dx, dy))
    if length < 3.0:
        return
    # Plain lines keep shared start/end points (observation/bin) clean.  A
    # fixed-size chevron near the middle indicates direction without a huge
    # arrowhead relative to the segment length.
    cv2.line(image, start, end, PATH_HALO, 7, cv2.LINE_AA)
    cv2.line(image, start, end, PATH_DONE, 3, cv2.LINE_AA)
    ux, uy = dx / length, dy / length
    tip_distance = length * 0.54
    tip = (start[0] + ux * tip_distance, start[1] + uy * tip_distance)
    size = 10.0
    base_center = (tip[0] - ux * size, tip[1] - uy * size)
    perpendicular = (-uy, ux)
    left = (base_center[0] + perpendicular[0] * size * 0.58, base_center[1] + perpendicular[1] * size * 0.58)
    right = (base_center[0] - perpendicular[0] * size * 0.58, base_center[1] - perpendicular[1] * size * 0.58)
    triangle = np.round(np.asarray([tip, left, right], dtype=np.float64)).astype(np.int32)
    cv2.fillConvexPoly(image, triangle, PATH_HALO, cv2.LINE_AA)
    inner_tip = (tip[0] - ux * 1.5, tip[1] - uy * 1.5)
    inner_base = (base_center[0] + ux * 3.5, base_center[1] + uy * 3.5)
    inner_left = (
        inner_base[0] + perpendicular[0] * size * 0.40,
        inner_base[1] + perpendicular[1] * size * 0.40,
    )
    inner_right = (
        inner_base[0] - perpendicular[0] * size * 0.40,
        inner_base[1] - perpendicular[1] * size * 0.40,
    )
    inner = np.round(np.asarray([inner_tip, inner_left, inner_right], dtype=np.float64)).astype(np.int32)
    cv2.fillConvexPoly(image, inner, PATH_DONE, cv2.LINE_AA)


def _matching_detection(result: VisionResult | None, plan: PickPlacePlan) -> Detection | None:
    if result is None:
        return None
    for detection in result.detections:
        if (
            detection.target_id == plan.target.target_id
            and detection.class_id == plan.target.class_id
        ):
            return detection
    return None


def _draw_route_and_cursor(
    canvas: np.ndarray,
    config: AppConfig,
    calibration: NominalCalibration,
    plan: PickPlacePlan,
    completed: int,
    detection: Detection | None,
) -> None:
    count = len(plan.steps)
    completed = max(0, min(completed, count))
    poses = [state_after(plan, index)[0] for index in range(count + 1)]
    points = [_int_point(calibration.mm_to_px(pose[0], pose[1])) for pose in poses]

    # Planned remainder: light dashed projection of all remaining XY moves.
    for index in range(max(completed, 0) + 1, count + 1):
        _draw_dashed_line(canvas, points[index - 1], points[index], PATH_FUTURE, 2)
    # Executed moves: bright arrows with a white halo for contrast.
    for index in range(1, completed + 1):
        _draw_done_arrow(canvas, points[index - 1], points[index])

    # Observation pose marker.  It is a schematic anchor, not a hardware pose.
    start = points[0]
    cv2.circle(canvas, start, 8, PANEL_BG, -1, cv2.LINE_AA)
    cv2.circle(canvas, start, 8, (235, 238, 242), 2, cv2.LINE_AA)
    cv2.circle(canvas, start, 2, (235, 238, 242), -1, cv2.LINE_AA)
    obs_tag = (start[0] - 92, start[1] + 16)
    draw_tag(canvas, ["OBSERVE (mock)"], obs_tag, (150, 160, 172), scale=0.40, line_height=17, pad_x=6, pad_y=4)

    pose, gripper, holding = state_after(plan, completed)
    cursor = _int_point(calibration.mm_to_px(pose[0], pose[1]))
    if holding is not None:
        if detection is not None:
            side_px = float(np.mean(detection.size_px))
        else:
            side_px = calibration.scale * 30.0
        side_mm = side_px / calibration.scale
        held_corners_mm = calibration.rotated_rect_corners_mm(
            (pose[0], pose[1]), (side_mm, side_mm), plan.target.yaw_deg
        )
        held_pts = np.round(
            np.asarray(calibration.project_mm_polygon(held_corners_mm), dtype=np.float64)
        ).astype(np.int32)
        held_color = config.color(holding).bgr
        cv2.polylines(canvas, [held_pts], True, PATH_HALO, 5, cv2.LINE_AA)
        cv2.fillPoly(canvas, [held_pts], held_color, cv2.LINE_AA)
        cv2.polylines(canvas, [held_pts], True, readable(held_color, 0.25), 2, cv2.LINE_AA)
    else:
        cv2.circle(canvas, cursor, 11, PANEL_BG, -1, cv2.LINE_AA)
        cv2.circle(canvas, cursor, 9, (246, 248, 250), -1, cv2.LINE_AA)
        cv2.circle(canvas, cursor, 9, (86, 96, 106), 2, cv2.LINE_AA)
        cv2.circle(canvas, cursor, 2, (86, 96, 106), -1, cv2.LINE_AA)


def _draw_simulation_panel(
    panel: np.ndarray,
    config: AppConfig,
    plan: PickPlacePlan,
    completed: int,
    *,
    total_cycles: int,
) -> None:
    count = len(plan.steps)
    completed = max(0, min(completed, count))
    target = plan.target
    color = config.color(target.class_id)
    calibration = NominalCalibration(config.calibration)
    px = calibration.mm_to_px(target.x_mm, target.y_mm)

    put_panel_text(panel, "50 MM CUBE  /  OFFLINE SIMULATOR", 45, color=PANEL_ACCENT, scale=0.47)
    put_panel_text(panel, "PICK-AND-PLACE MOCK", 85, scale=0.68)
    put_panel_text(
        panel,
        f"cycle {plan.cycle:02d}/{total_cycles:02d}  |  frame {target.frame_id:04d}  |  target {target.target_id:02d}",
        114,
        color=PANEL_MUTED,
        scale=0.445,
    )
    panel_rule(panel, 130)

    color_dot(panel, 33, 158, color.bgr, 7)
    put_panel_text(
        panel,
        f"#{target.target_id:02d}  {target.class_id.upper()}  ->  BIN {plan.bin_id.upper()}",
        165,
        x=50,
        scale=0.58,
    )
    put_panel_text(panel, f"X={target.x_mm:7.2f} mm    Y={target.y_mm:7.2f} mm", 194, color=PANEL_MUTED, scale=0.46)
    put_panel_text(
        panel,
        f"YAW={target.yaw_deg:6.2f} deg    CENTER_PX=({px[0]:.1f}, {px[1]:.1f})",
        218,
        color=PANEL_MUTED,
        scale=0.435,
    )
    panel_rule(panel, 238)

    put_panel_text(panel, "SIMULATED SEQUENCE", 265, color=PANEL_MUTED, scale=0.44)
    first_baseline = 296
    row_step = 31
    for index, step in enumerate(plan.steps):
        baseline = first_baseline + index * row_step
        if step.index <= completed:
            status, status_color, text_color = "[OK]", PANEL_OK, PANEL_TEXT
        elif step.index == completed + 1:
            status, status_color, text_color = "[>>]", PANEL_ACCENT, PANEL_TEXT
            cv2.rectangle(panel, (14, baseline - 20), (PANEL_WIDTH - 14, baseline + 8), (39, 45, 52), -1)
        else:
            status, status_color, text_color = "[  ]", PANEL_DIM, PANEL_MUTED
        cv2.putText(panel, status, (24, baseline), FONT, 0.43, status_color, 1, cv2.LINE_AA)
        cv2.putText(panel, f"{step.index}  {step.title}", (76, baseline), FONT, 0.43, text_color, 1, cv2.LINE_AA)

    rule_y = first_baseline + count * row_step + 5
    panel_rule(panel, rule_y)
    pose, gripper, holding = state_after(plan, completed)
    put_panel_text(panel, "STATE AFTER THIS FRAME", rule_y + 27, color=PANEL_MUTED, scale=0.43)
    put_panel_text(panel, f"STEPS COMPLETED  {completed:02d} / {count:02d}", rule_y + 52, scale=0.50)
    put_panel_text(
        panel,
        f"POSE  X={pose[0]:.2f}  Y={pose[1]:.2f}  Z={pose[2]:.2f} mm",
        rule_y + 77,
        color=PANEL_MUTED,
        scale=0.445,
    )
    holding_label = holding.upper() if holding is not None else "-"
    put_panel_text(
        panel,
        f"GRIPPER={gripper.upper()}   HOLDING={holding_label}",
        rule_y + 101,
        color=PANEL_MUTED,
        scale=0.445,
    )
    footer_rule = rule_y + 119
    panel_rule(panel, footer_rule)
    put_panel_text(panel, "MOCK ONLY  /  NOT FOR SERVO OUTPUT", footer_rule + 26, color=PANEL_ACCENT, scale=0.43)
    put_panel_text(panel, "Z heights, speed and clock are placeholders.", footer_rule + 51, color=PANEL_MUTED, scale=0.405)
    put_panel_text(panel, "No IK, collision check or real timing here.", footer_rule + 75, color=PANEL_MUTED, scale=0.405)
    elapsed = sum(step.sim_ms for step in plan.steps[:completed])
    put_panel_text(
        panel,
        f"MOCK CLOCK {elapsed / 1000.0:6.2f} s / {plan.total_sim_ms / 1000.0:5.2f} s",
        min(panel.shape[0] - 18, footer_rule + 108),
        color=PANEL_DIM,
        scale=0.415,
    )


def render_simulation_frame(
    image_bgr: np.ndarray,
    config: AppConfig,
    calibration: NominalCalibration,
    plan: PickPlacePlan,
    completed_steps: int,
    *,
    vision_result: VisionResult | None = None,
    total_cycles: int = 1,
) -> np.ndarray:
    """Draw one completed-step snapshot: original image + simulated route + card."""

    canvas = image_bgr.copy()
    detection = _matching_detection(vision_result, plan)
    if vision_result is not None:
        for item in vision_result.detections:
            _draw_detection_shape(
                canvas, item, config, emphasized=item.target_id == plan.target.target_id
            )
    _draw_route_and_cursor(canvas, config, calibration, plan, completed_steps, detection)
    if vision_result is not None:
        for item in vision_result.detections:
            _draw_detection_tag(
                canvas,
                item,
                config,
                "nominal_mock",
                compact=item.target_id != plan.target.target_id,
            )
    panel = blank_panel(canvas.shape[0])
    _draw_simulation_panel(panel, config, plan, completed_steps, total_cycles=total_cycles)
    return attach_panel(canvas, panel)
