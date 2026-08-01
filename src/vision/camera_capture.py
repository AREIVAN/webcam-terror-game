from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.config.settings import CameraSettings


@dataclass
class CameraCapture:
    settings: CameraSettings

    def __post_init__(self) -> None:
        self._capture = cv2.VideoCapture(self.settings.index)
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.height)
        self._capture.set(cv2.CAP_PROP_FPS, self.settings.fps)

        if not self._capture.isOpened():
            self._capture.release()
            raise RuntimeError(
                f"No se pudo abrir la webcam con índice {self.settings.index}. "
                "Probá con --camera-index 1 o revisá permisos del sistema."
            )

    def read(self) -> np.ndarray:
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise RuntimeError("No se pudo leer un frame de la webcam.")

        if self.settings.mirror:
            frame = cv2.flip(frame, 1)

        return frame

    def release(self) -> None:
        self._capture.release()

    def __enter__(self) -> CameraCapture:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
