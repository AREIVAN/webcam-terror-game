from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.game.camera_observation import CameraId


@dataclass(frozen=True, slots=True)
class PlayerAttentionSnapshot:
    """Pickle-safe attention data crossing the vision/Pygame process boundary."""

    candidate_camera: CameraId | None
    current_watched_camera: CameraId | None
    hold_elapsed_ms: int
    hold_progress: float
    confirmation_ms: int
    observable: bool
    face_detected: bool
    eyes_open: bool
    gaze_direction: str
    gaze_x: float | None
    confidence: float
    vision_fps: float
    timestamp_ms: int
    calibration_status: str
    profile_version: int | None
    profile_mirror: bool | None
    left_threshold: float
    right_threshold: float
    gaze_y: float | None = None


class VisionWorkerStatus(str, Enum):
    LOADING = "LOADING"
    READY = "READY"
    STALE = "STALE"
    ERROR = "ERROR"
    STOPPED = "STOPPED"


@dataclass(frozen=True, slots=True)
class VisionWorkerMessage:
    status: VisionWorkerStatus
    snapshot: PlayerAttentionSnapshot | None = None
    error: str | None = None


def inactive_attention_snapshot(
    *,
    confirmation_ms: int,
    calibration_status: str,
    profile_version: int | None,
    profile_mirror: bool | None,
    left_threshold: float,
    right_threshold: float,
) -> PlayerAttentionSnapshot:
    return PlayerAttentionSnapshot(
        candidate_camera=None,
        current_watched_camera=None,
        hold_elapsed_ms=0,
        hold_progress=0.0,
        confirmation_ms=confirmation_ms,
        observable=False,
        face_detected=False,
        eyes_open=False,
        gaze_direction="UNKNOWN",
        gaze_x=None,
        confidence=0.0,
        vision_fps=0.0,
        timestamp_ms=0,
        calibration_status=calibration_status,
        profile_version=profile_version,
        profile_mirror=profile_mirror,
        left_threshold=left_threshold,
        right_threshold=right_threshold,
        gaze_y=None,
    )
