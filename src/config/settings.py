from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
USER_DATA_DIR = PROJECT_ROOT / "user_data"
DEFAULT_FACE_LANDMARKER_MODEL = MODELS_DIR / "face_landmarker.task"
DEFAULT_GAZE_CALIBRATION_FILE = USER_DATA_DIR / "gaze_calibration.json"


@dataclass(frozen=True)
class CameraSettings:
    index: int = 0
    width: int = 960
    height: int = 540
    fps: int = 30
    mirror: bool = True


@dataclass(frozen=True)
class FaceTrackerSettings:
    model_path: Path = DEFAULT_FACE_LANDMARKER_MODEL
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    input_mirrored: bool = True
    head_pose_smoothing_alpha: float = 0.25
    draw_landmark_stride: int = 2
    draw_landmark_radius: int = 1


@dataclass(frozen=True)
class GazeTrackerSettings:
    input_mirrored: bool = True
    smoothing_alpha: float = 0.25
    left_threshold: float = 0.42
    right_threshold: float = 0.58
    eye_aspect_ratio_threshold: float = 0.18
    eye_closed_confirmation_frames: int = 3
    eye_open_confirmation_frames: int = 2
    max_eye_ratio_disagreement: float = 0.30
    min_confidence: float = 0.50


@dataclass(frozen=True)
class CalibrationSettings:
    preparation_duration_ms: int = 750
    sampling_duration_ms: int = 1500
    min_samples_per_target: int = 20
    min_confidence: float = 0.50
    min_horizontal_separation: float = 0.05


@dataclass(frozen=True)
class CameraWatchSettings:
    confirmation_ms: int = 250

    def __post_init__(self) -> None:
        if (
            not isinstance(self.confirmation_ms, int)
            or isinstance(self.confirmation_ms, bool)
            or self.confirmation_ms <= 0
        ):
            raise ValueError("confirmation_ms must be a positive integer")
