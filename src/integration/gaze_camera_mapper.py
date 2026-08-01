from __future__ import annotations

import math
from dataclasses import dataclass

from src.game.camera_observation import CameraId
from src.vision.calibration import (
    CalibrationProfile,
    VerticalGazeThresholds,
    derive_vertical_gaze_thresholds,
)
from src.vision.vision_state import FaceTrackingState, GazeDirection, GazeState


@dataclass(frozen=True)
class CameraCandidate:
    candidate_camera: CameraId | None
    observable: bool


@dataclass(frozen=True)
class CameraGrid2DConfig:
    """Optional 2x3 mapping over interface-normalized gaze coordinates."""

    left_threshold: float
    right_threshold: float
    vertical_thresholds: VerticalGazeThresholds

    def __post_init__(self) -> None:
        if (
            not _is_normalized(self.left_threshold)
            or not _is_normalized(self.right_threshold)
            or self.left_threshold >= self.right_threshold
        ):
            raise ValueError(
                "horizontal thresholds must satisfy "
                "0 <= left < right <= 1"
            )
        if not isinstance(
            self.vertical_thresholds,
            VerticalGazeThresholds,
        ):
            raise TypeError(
                "vertical_thresholds must be VerticalGazeThresholds"
            )


_CAMERA_BY_GAZE = {
    GazeDirection.LEFT: CameraId.CAMERA_1,
    GazeDirection.CENTER: CameraId.CAMERA_2,
    GazeDirection.RIGHT: CameraId.CAMERA_3,
}

_GRID_CAMERAS = (
    (
        CameraId.CAMERA_1,
        CameraId.CAMERA_2,
        CameraId.CAMERA_3,
    ),
    (
        CameraId.CAMERA_4,
        CameraId.CAMERA_5,
        CameraId.CAMERA_6,
    ),
)


def build_camera_grid_2d_config(
    profile: CalibrationProfile,
    *,
    min_vertical_separation: float | None = None,
) -> CameraGrid2DConfig:
    return CameraGrid2DConfig(
        left_threshold=profile.left_threshold,
        right_threshold=profile.right_threshold,
        vertical_thresholds=derive_vertical_gaze_thresholds(
            profile,
            min_vertical_separation=min_vertical_separation,
        ),
    )


def map_gaze_to_camera(
    face_state: FaceTrackingState,
    gaze_state: GazeState,
    *,
    min_confidence: float,
    mapping_2d: CameraGrid2DConfig | None = None,
) -> CameraCandidate:
    if not _is_normalized(min_confidence):
        raise ValueError("min_confidence must be finite and in [0, 1]")
    if mapping_2d is not None and not isinstance(
        mapping_2d,
        CameraGrid2DConfig,
    ):
        raise TypeError("mapping_2d must be CameraGrid2DConfig or None")

    normalized_metrics = (
        gaze_state.gaze_x,
        gaze_state.left_eye_ratio,
        gaze_state.right_eye_ratio,
    )
    common_observable = (
        face_state.face_detected
        and gaze_state.face_detected
        and gaze_state.eyes_open
        and _is_normalized(gaze_state.confidence)
        and gaze_state.confidence >= min_confidence
        and all(_is_normalized(value) for value in normalized_metrics)
    )
    if not common_observable:
        return CameraCandidate(candidate_camera=None, observable=False)

    if mapping_2d is None:
        candidate_camera = _CAMERA_BY_GAZE.get(gaze_state.direction)
        if candidate_camera is None:
            return CameraCandidate(candidate_camera=None, observable=False)
        return CameraCandidate(
            candidate_camera=candidate_camera,
            observable=True,
        )

    vertical = mapping_2d.vertical_thresholds
    if not vertical.ready or not _is_normalized(gaze_state.gaze_y):
        return CameraCandidate(candidate_camera=None, observable=False)
    candidate_camera = _map_grid_coordinates(
        float(gaze_state.gaze_x),
        float(gaze_state.gaze_y),
        mapping_2d,
    )
    if candidate_camera is None:
        return CameraCandidate(candidate_camera=None, observable=False)
    return CameraCandidate(candidate_camera=candidate_camera, observable=True)


def _map_grid_coordinates(
    gaze_x: float,
    gaze_y: float,
    config: CameraGrid2DConfig,
) -> CameraId | None:
    if gaze_x < config.left_threshold:
        column = 0
    elif gaze_x > config.right_threshold:
        column = 2
    else:
        column = 1

    vertical = config.vertical_thresholds
    assert vertical.top_threshold is not None
    assert vertical.bottom_threshold is not None
    if gaze_y <= vertical.top_threshold:
        row = 0
    elif gaze_y >= vertical.bottom_threshold:
        row = 1
    else:
        return None
    return _GRID_CAMERAS[row][column]


def _is_normalized(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= float(value) <= 1.0
    )
