from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CameraId(str, Enum):
    CAMERA_1 = "CAMERA_1"
    CAMERA_2 = "CAMERA_2"
    CAMERA_3 = "CAMERA_3"
    CAMERA_4 = "CAMERA_4"
    CAMERA_5 = "CAMERA_5"
    CAMERA_6 = "CAMERA_6"


@dataclass(frozen=True)
class CameraObservationState:
    candidate_camera: CameraId | None
    current_watched_camera: CameraId | None
    hold_elapsed_ms: int
    confirmation_ms: int
    observable: bool
    timestamp_ms: int | None

    @property
    def confirmed_camera(self) -> CameraId | None:
        return self.current_watched_camera

    @property
    def hold_progress(self) -> float:
        return min(1.0, self.hold_elapsed_ms / self.confirmation_ms)

    @property
    def confirmed(self) -> bool:
        return self.current_watched_camera is not None

    @property
    def is_watched(self) -> bool:
        return self.confirmed


class CameraWatchResolver:
    """Confirm a continuously observed abstract camera after a fixed hold."""

    def __init__(self, *, confirmation_ms: int = 250) -> None:
        if (
            not isinstance(confirmation_ms, int)
            or isinstance(confirmation_ms, bool)
            or confirmation_ms <= 0
        ):
            raise ValueError("confirmation_ms must be a positive integer")
        self._confirmation_ms = confirmation_ms
        self._candidate_camera: CameraId | None = None
        self._candidate_since_ms: int | None = None
        self._last_timestamp_ms: int | None = None

    def update(
        self,
        candidate_camera: CameraId | None,
        *,
        observable: bool,
        timestamp_ms: int,
    ) -> CameraObservationState:
        self._validate_timestamp(timestamp_ms)
        self._last_timestamp_ms = timestamp_ms

        if not observable or candidate_camera is None:
            self._clear_candidate()
            return self._state(timestamp_ms=timestamp_ms, observable=False)
        if not isinstance(candidate_camera, CameraId):
            self._clear_candidate()
            raise TypeError("candidate_camera must be CameraId or None")

        if candidate_camera is not self._candidate_camera:
            self._candidate_camera = candidate_camera
            self._candidate_since_ms = timestamp_ms

        assert self._candidate_since_ms is not None
        hold_elapsed_ms = timestamp_ms - self._candidate_since_ms
        current_watched_camera = (
            candidate_camera
            if hold_elapsed_ms >= self._confirmation_ms
            else None
        )
        return CameraObservationState(
            candidate_camera=candidate_camera,
            current_watched_camera=current_watched_camera,
            hold_elapsed_ms=hold_elapsed_ms,
            confirmation_ms=self._confirmation_ms,
            observable=True,
            timestamp_ms=timestamp_ms,
        )

    def reset(self) -> CameraObservationState:
        self._clear_candidate()
        self._last_timestamp_ms = None
        return self._state(timestamp_ms=None, observable=False)

    def _validate_timestamp(self, timestamp_ms: int) -> None:
        if (
            not isinstance(timestamp_ms, int)
            or isinstance(timestamp_ms, bool)
            or timestamp_ms < 0
        ):
            self.reset()
            raise ValueError("timestamp_ms must be a non-negative integer")
        if (
            self._last_timestamp_ms is not None
            and timestamp_ms < self._last_timestamp_ms
        ):
            self.reset()
            raise ValueError("timestamp_ms must be monotonic")

    def _clear_candidate(self) -> None:
        self._candidate_camera = None
        self._candidate_since_ms = None

    def _state(
        self,
        *,
        timestamp_ms: int | None,
        observable: bool,
    ) -> CameraObservationState:
        return CameraObservationState(
            candidate_camera=None,
            current_watched_camera=None,
            hold_elapsed_ms=0,
            confirmation_ms=self._confirmation_ms,
            observable=observable,
            timestamp_ms=timestamp_ms,
        )
