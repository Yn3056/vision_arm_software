"""Nominal top-view geometry for the 50 mm cube / 700×500×400 mm field demo.

Axes: +X is forward, +Y is left when facing forward, +Z is up.  The demo image
is a top view whose up direction is +X and whose left direction is +Y.  The
nominal origin is the field centre, matching the venue calculation; after real
calibration the controller coordinate origin must be tied to the physical
robot-base frame.  This is a mock mapping, not a camera calibration.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from .config import CalibrationSpec


def normalize_square_yaw(angle_deg: float) -> float:
    """Map an unoriented square axis to [0, 90)."""

    value = angle_deg % 90.0
    if value >= 90.0 - 1e-7 or value <= 1e-7:
        return 0.0
    return value


class NominalCalibration:
    """Invertible pixel <-> millimetre mapping described in the config."""

    def __init__(self, spec: CalibrationSpec):
        self.spec = spec
        self.id = spec.id
        self.width_px = spec.width_px
        self.height_px = spec.height_px
        self.scale = spec.pixels_per_mm
        self.origin = spec.origin_px
        self.x_axis = spec.x_axis_px
        self.y_axis = spec.y_axis_px

    def mm_to_px(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        u = self.origin[0] + self.scale * (x_mm * self.x_axis[0] + y_mm * self.y_axis[0])
        v = self.origin[1] + self.scale * (x_mm * self.x_axis[1] + y_mm * self.y_axis[1])
        return (u, v)

    def px_to_mm(self, u_px: float, v_px: float) -> tuple[float, float]:
        du = (u_px - self.origin[0]) / self.scale
        dv = (v_px - self.origin[1]) / self.scale
        x_mm = du * self.x_axis[0] + dv * self.x_axis[1]
        y_mm = du * self.y_axis[0] + dv * self.y_axis[1]
        return (x_mm, y_mm)

    def yaw_from_px_edge(self, du_px: float, dv_px: float) -> float:
        """Convert an unoriented rectangle edge from pixels to base yaw."""

        dx_mm = du_px * self.x_axis[0] + dv_px * self.x_axis[1]
        dy_mm = du_px * self.y_axis[0] + dv_px * self.y_axis[1]
        if math.hypot(dx_mm, dy_mm) <= 1e-12:
            raise ValueError("degenerate rectangle edge")
        return normalize_square_yaw(math.degrees(math.atan2(dy_mm, dx_mm)))

    def yaw_to_px_axis(self, yaw_deg: float) -> tuple[float, float]:
        """Unit pixel vector along a closing axis expressed in base coordinates."""

        radians = math.radians(yaw_deg)
        c = math.cos(radians)
        s = math.sin(radians)
        return (
            c * self.x_axis[0] + s * self.y_axis[0],
            c * self.x_axis[1] + s * self.y_axis[1],
        )

    def rotated_rect_corners_mm(
        self, center_mm: tuple[float, float], size_mm: tuple[float, float], yaw_deg: float = 0.0
    ) -> list[tuple[float, float]]:
        """Corners of a rectangle aligned with the physical X'/Y' axes rotated by yaw."""

        cx, cy = center_mm
        sx, sy = size_mm
        radians = math.radians(yaw_deg)
        c = math.cos(radians)
        s = math.sin(radians)
        corners: list[tuple[float, float]] = []
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            local_x = a * sx / 2.0
            local_y = b * sy / 2.0
            corners.append((cx + local_x * c - local_y * s, cy + local_x * s + local_y * c))
        return corners

    def project_mm_polygon(self, points_mm: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
        return [self.mm_to_px(x, y) for x, y in points_mm]


def image_yaw_from_px_edge(du_px: float, dv_px: float) -> float:
    """Visual CCW angle from image-right, in degrees, modulo 90.

    This is only used for labelling raw sample photos that do not yet have a
    camera-to-table calibration.
    """

    if math.hypot(du_px, dv_px) <= 1e-12:
        raise ValueError("degenerate rectangle edge")
    return normalize_square_yaw(math.degrees(math.atan2(-dv_px, du_px)))
