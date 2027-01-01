"""Desktop preview that does not depend on OpenCV's HighGUI module.

Some Windows environments have ``opencv-python-headless`` installed alongside
``opencv-python``.  The headless module shadows the GUI build, so
``cv2.imshow`` raises "The function is not implemented" even though cameras and
the vision pipeline work.  This small Tkinter + Pillow viewer is the preview
backend used by the command line tools.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np


class PreviewUnavailable(RuntimeError):
    """The desktop preview could not be created or shown."""


class DesktopPreview:
    """A single BGR image window with non-blocking key events.

    Keys returned by ``pump()`` / ``wait()`` use the same tiny vocabulary as
    the rest of the CLI: ``"q"``, ``"\\x1b"`` (Esc), ``" "`` (space) or a
    printable lowercase character.  No OpenCV HighGUI call is used.
    """

    def __init__(
        self,
        title: str,
        *,
        max_width: int = 1200,
        max_height: int = 800,
    ):
        try:
            import tkinter as tk
            from PIL import Image, ImageTk
        except Exception as exc:  # missing Pillow/Tk or Tk not built in Python
            raise PreviewUnavailable(f"Tkinter/Pillow preview unavailable: {exc}") from exc
        self._tk = tk
        self._image_module = Image
        self._image_tk = ImageTk
        self.max_width = max_width
        self.max_height = max_height
        self._last_key: str | None = None
        self._photo: Any = None
        self.closed = False
        try:
            self.root = tk.Tk()
            self.root.title(title)
            self.root.configure(bg="#191c20")
            self.root.resizable(False, False)
            self.root.protocol("WM_DELETE_WINDOW", self._on_window_close)
            self.root.bind("<KeyPress>", self._on_key)
            self.label = tk.Label(self.root, bg="#191c20", bd=0)
            self.label.pack()
            self.root.update_idletasks()
            try:
                self.root.lift()
                self.root.focus_force()
            except Exception:
                pass
        except Exception as exc:
            self.closed = True
            raise PreviewUnavailable(f"cannot create preview window: {exc}") from exc

    def _on_window_close(self) -> None:
        self.close()

    def _on_key(self, event: Any) -> None:
        if event.keysym == "Escape":
            self._last_key = "\x1b"
        elif event.keysym == "space":
            self._last_key = " "
        elif event.char:
            self._last_key = event.char.lower()

    def set_title(self, title: str) -> None:
        if not self.closed:
            try:
                self.root.title(title)
            except Exception:
                self.closed = True

    def show(self, frame_bgr: np.ndarray) -> None:
        """Display one BGR frame, preserving aspect ratio inside the max size."""

        if self.closed:
            return
        try:
            if frame_bgr.ndim == 2:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2RGB)
            else:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            image = self._image_module.fromarray(np.ascontiguousarray(rgb))
            width, height = image.size
            scale = min(1.0, self.max_width / max(1, width), self.max_height / max(1, height))
            if scale < 1.0:
                size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
                image = image.resize(size, self._image_module.Resampling.LANCZOS)
            self._photo = self._image_tk.PhotoImage(image=image)
            self.label.configure(image=self._photo)
            self.root.update_idletasks()
            self.root.update()
        except Exception as exc:
            self.close()
            raise PreviewUnavailable(f"preview window failed: {exc}") from exc

    def pump(self, delay_ms: int = 1) -> str:
        """Process the GUI for up to *delay_ms*, returning a pressed key or ''."""

        if self.closed:
            return "\x1b"
        deadline = time.monotonic() + max(0, delay_ms) / 1000.0
        while True:
            try:
                self.root.update()
            except Exception:
                self.closed = True
                return "\x1b"
            if self._last_key is not None:
                key = self._last_key
                self._last_key = None
                return key
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return ""
            time.sleep(min(0.004, remaining))

    def wait(self, delay_ms: int = 0) -> str:
        """Wait for a key; delay_ms=0 waits until a key or window close."""

        deadline = None if delay_ms == 0 else time.monotonic() + delay_ms / 1000.0
        while not self.closed:
            key = self.pump(10)
            if key:
                return key
            if deadline is not None and time.monotonic() >= deadline:
                return ""
        return "\x1b"

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.root.destroy()
        except Exception:
            pass

    def __enter__(self) -> "DesktopPreview":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
