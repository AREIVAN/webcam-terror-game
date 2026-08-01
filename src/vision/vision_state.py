from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class FaceStatus(str, Enum):
    DETECTED = "DETECTED"
    NO_FACE = "NO_FACE"


class GazeDirection(str, Enum):
    LEFT = "LEFT"
    CENTER = "CENTER"
    RIGHT = "RIGHT"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Landmark:
    index: int
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class HeadPose:
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    solved: bool = False


@dataclass(frozen=True)
class GazeState:
    direction: GazeDirection = GazeDirection.UNKNOWN
    gaze_x: float | None = None
    gaze_y: float | None = None
    confidence: float = 0.0
    left_eye_ratio: float | None = None
    right_eye_ratio: float | None = None
    face_detected: bool = False
    eyes_open: bool = False
    left_eye_aspect_ratio: float | None = None
    right_eye_aspect_ratio: float | None = None


@dataclass(frozen=True)
class FaceTrackingState:
    status: FaceStatus
    frame_width: int
    frame_height: int
    landmarks: tuple[Landmark, ...] = field(default_factory=tuple)
    head_pose: HeadPose = field(default_factory=HeadPose)
    timestamp_ms: int = 0

    @property
    def face_detected(self) -> bool:
        return self.status == FaceStatus.DETECTED
