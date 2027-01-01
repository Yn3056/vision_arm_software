"""Small OpenCV drawing helpers shared by the sample and simulator views."""

from __future__ import annotations

import cv2
import numpy as np


FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_WIDTH = 440

PANEL_BG = (25, 28, 32)
PANEL_ACCENT = (0, 170, 255)  # BGR orange
PANEL_TEXT = (240, 243, 246)
PANEL_MUTED = (160, 170, 180)
PANEL_DIM = (106, 116, 126)
PANEL_RULE = (57, 65, 74)
PANEL_OK = (124, 215, 132)

TAG_BG = (24, 28, 33)
TAG_TEXT = (244, 246, 248)


def blank_panel(height: int) -> np.ndarray:
    panel = np.empty((height, PANEL_WIDTH, 3), dtype=np.uint8)
    panel[:] = PANEL_BG
    # A subtle vertical gradient keeps the side card from looking flat.
    rows = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    panel[:, :, 0] = np.clip(panel[:, :, 0].astype(np.float32) - 5.0 * rows, 0, 255).astype(np.uint8)
    panel[0:4, :] = PANEL_ACCENT
    return panel


def text_width(text: str, scale: float, thickness: int = 1) -> int:
    return int(cv2.getTextSize(text, FONT, scale, thickness)[0][0])


def fit_text(text: str, max_width: int, scale: float, thickness: int = 1) -> str:
    if text_width(text, scale, thickness) <= max_width:
        return text
    suffix = ".."
    shortened = text
    while shortened and text_width(shortened + suffix, scale, thickness) > max_width:
        shortened = shortened[:-1]
    return shortened.rstrip() + suffix


def put_panel_text(
    panel: np.ndarray,
    text: str,
    y: int,
    *,
    x: int = 24,
    color: tuple[int, int, int] = PANEL_TEXT,
    scale: float = 0.5,
    thickness: int = 1,
    right_margin: int = 24,
) -> None:
    fitted = fit_text(text, PANEL_WIDTH - x - right_margin, scale, thickness)
    cv2.putText(panel, fitted, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def panel_rule(panel: np.ndarray, y: int) -> None:
    cv2.line(panel, (24, y), (PANEL_WIDTH - 24, y), PANEL_RULE, 1, cv2.LINE_AA)


def color_dot(panel: np.ndarray, x: int, y: int, color: tuple[int, int, int], radius: int = 6) -> None:
    cv2.circle(panel, (x, y), radius, color, -1, cv2.LINE_AA)
    cv2.circle(panel, (x, y), radius, (230, 233, 236), 1, cv2.LINE_AA)


def attach_panel(image: np.ndarray, panel: np.ndarray) -> np.ndarray:
    if image.shape[0] != panel.shape[0]:
        raise ValueError("image and panel heights differ")
    return np.hstack((image, panel))


def readable(color: tuple[int, int, int], amount: float = 0.25) -> tuple[int, int, int]:
    """Lighten a BGR colour so its outline stays visible on a light board."""

    return tuple(int(round(channel * (1.0 - amount) + 255.0 * amount)) for channel in color)  # type: ignore[return-value]


def draw_tag(
    image: np.ndarray,
    lines: list[str],
    origin: tuple[int, int],
    accent: tuple[int, int, int],
    *,
    scale: float = 0.46,
    line_height: int = 20,
    pad_x: int = 9,
    pad_y: int = 6,
) -> tuple[int, int, int, int]:
    """Draw a compact dark label card and return its clipped rectangle."""

    height, width = image.shape[:2]
    widths = [text_width(line, scale, 1) for line in lines]
    box_width = max(widths) + 2 * pad_x + 4
    box_height = len(lines) * line_height + 2 * pad_y
    x = max(4, min(origin[0], width - box_width - 4))
    y = max(4, min(origin[1], height - box_height - 4))
    x2, y2 = min(width - 1, x + box_width), min(height - 1, y + box_height)
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y), (x2, y2), TAG_BG, -1)
    cv2.addWeighted(overlay, 0.88, image, 0.12, 0, image)
    cv2.rectangle(image, (x, y), (x2, y2), accent, 1, cv2.LINE_AA)
    cv2.rectangle(image, (x, y), (x + 4, y2), accent, -1)
    for index, line in enumerate(lines):
        baseline = y + pad_y + (index + 1) * line_height - 4
        cv2.putText(
            image,
            line,
            (x + pad_x + 4, baseline),
            FONT,
            scale,
            TAG_TEXT,
            1,
            cv2.LINE_AA,
        )
    return (x, y, x2, y2)
