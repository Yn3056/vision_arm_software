"""Unicode-safe image I/O (OpenCV's plain imread can fail on CJK paths on Windows)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def imread_color(path: str | Path) -> np.ndarray:
    file_path = Path(path)
    try:
        data = np.fromfile(str(file_path), dtype=np.uint8)
    except OSError as exc:
        raise ValueError(f"cannot read image: {file_path}") from exc
    if data.size == 0:
        raise ValueError(f"empty image file: {file_path}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not decode image: {file_path}")
    return image


def imwrite_any(path: str | Path, image: np.ndarray, *, jpeg_quality: int = 93) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = file_path.suffix.lower()
    if suffix not in IMAGE_SUFFIXES:
        raise ValueError(f"unsupported output image suffix: {suffix}")
    params: list[int] = []
    if suffix in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]
    elif suffix == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, encoded = cv2.imencode(suffix, image, params)
    if not ok:
        raise ValueError(f"OpenCV could not encode image: {file_path}")
    encoded.tofile(str(file_path))
