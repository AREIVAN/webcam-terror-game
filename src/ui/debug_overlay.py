from __future__ import annotations

import cv2
import numpy as np

from src.config.settings import FaceTrackerSettings
from src.game.camera_observation import CameraObservationState
from src.vision.calibration import VerticalQualityReport
from src.vision.gaze_tracker import EYE_CONTOURS, IRIS_CENTER_INDICES
from src.vision.head_pose import POSE_LANDMARK_INDICES
from src.vision.vision_state import FaceTrackingState, GazeState, Landmark

GREEN = (80, 220, 120)
YELLOW = (0, 220, 255)
RED = (80, 80, 255)
WHITE = (240, 240, 240)
BLACK = (0, 0, 0)
CYAN = (255, 220, 80)
MAGENTA = (220, 80, 220)


def draw_debug_overlay(
    frame: np.ndarray,
    state: FaceTrackingState,
    gaze_state: GazeState,
    *,
    fps: float,
    settings: FaceTrackerSettings,
    calibration_status: str = "DEFAULT",
    gaze_thresholds: tuple[float, float] | None = None,
    vertical_quality: VerticalQualityReport | None = None,
    camera_observation: CameraObservationState | None = None,
    title: str = "PHASE 4 - GAZE CAMERA WATCH DEBUG",
) -> np.ndarray:
    output = frame.copy()

    if state.face_detected:
        _draw_landmarks(output, state.landmarks, settings)
        _draw_pose_landmarks(output, state.landmarks, state.frame_width, state.frame_height)
        _draw_eye_debug(output, state.landmarks, gaze_state)

    _draw_status_panel(
        output,
        state,
        gaze_state,
        fps,
        calibration_status,
        gaze_thresholds,
        vertical_quality,
        camera_observation,
        title,
    )
    return output


def _draw_landmarks(
    frame: np.ndarray,
    landmarks: tuple[Landmark, ...],
    settings: FaceTrackerSettings,
) -> None:
    stride = max(1, settings.draw_landmark_stride)
    for landmark in landmarks[::stride]:
        x = int(landmark.x * frame.shape[1])
        y = int(landmark.y * frame.shape[0])
        if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
            cv2.circle(frame, (x, y), settings.draw_landmark_radius, GREEN, -1)


def _draw_pose_landmarks(
    frame: np.ndarray,
    landmarks: tuple[Landmark, ...],
    frame_width: int,
    frame_height: int,
) -> None:
    indexed = {landmark.index: landmark for landmark in landmarks}
    for index in POSE_LANDMARK_INDICES:
        landmark = indexed.get(index)
        if landmark is None:
            continue
        point = (int(landmark.x * frame_width), int(landmark.y * frame_height))
        cv2.circle(frame, point, 4, YELLOW, -1)
        cv2.putText(
            frame,
            str(index),
            (point[0] + 5, point[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            CYAN,
            1,
            cv2.LINE_AA,
        )


def _draw_eye_debug(
    frame: np.ndarray,
    landmarks: tuple[Landmark, ...],
    gaze_state: GazeState,
) -> None:
    indexed = {landmark.index: landmark for landmark in landmarks}

    for contour in EYE_CONTOURS:
        if not all(index in indexed for index in contour):
            continue
        points = np.array(
            [
                (
                    int(indexed[index].x * frame.shape[1]),
                    int(indexed[index].y * frame.shape[0]),
                )
                for index in contour
            ],
            dtype=np.int32,
        )
        cv2.polylines(frame, [points], True, CYAN, 1, cv2.LINE_AA)

    iris_points: list[tuple[int, int]] = []
    for index in IRIS_CENTER_INDICES:
        landmark = indexed.get(index)
        if landmark is None:
            continue
        point = (
            int(landmark.x * frame.shape[1]),
            int(landmark.y * frame.shape[0]),
        )
        iris_points.append(point)
        cv2.circle(frame, point, 4, MAGENTA, -1, cv2.LINE_AA)

    if (
        not gaze_state.eyes_open
        or gaze_state.gaze_x is None
        or len(iris_points) != 2
    ):
        return

    origin = (
        sum(point[0] for point in iris_points) // len(iris_points),
        sum(point[1] for point in iris_points) // len(iris_points),
    )
    horizontal_offset = int((gaze_state.gaze_x - 0.5) * 100.0)
    target = (origin[0] + horizontal_offset, origin[1])
    if abs(horizontal_offset) < 2:
        cv2.circle(frame, origin, 7, MAGENTA, 2, cv2.LINE_AA)
    else:
        cv2.arrowedLine(
            frame,
            origin,
            target,
            MAGENTA,
            2,
            cv2.LINE_AA,
            tipLength=0.25,
        )


def _draw_status_panel(
    frame: np.ndarray,
    state: FaceTrackingState,
    gaze_state: GazeState,
    fps: float,
    calibration_status: str,
    gaze_thresholds: tuple[float, float] | None,
    vertical_quality: VerticalQualityReport | None,
    camera_observation: CameraObservationState | None,
    title: str,
) -> None:
    pose = state.head_pose
    threshold_text = (
        f"{gaze_thresholds[0]:.3f} / {gaze_thresholds[1]:.3f}"
        if gaze_thresholds is not None
        else "-- / --"
    )
    vertical_status = (
        vertical_quality.status.value if vertical_quality is not None else "--"
    )
    vertical_means = (
        (
            f"{vertical_quality.up_mean:.3f} / "
            f"{vertical_quality.center_mean:.3f} / "
            f"{vertical_quality.down_mean:.3f}"
        )
        if vertical_quality is not None
        else "-- / -- / --"
    )
    candidate_camera = (
        camera_observation.candidate_camera.value
        if camera_observation is not None
        and camera_observation.candidate_camera is not None
        else "NONE"
    )
    current_watched_camera = (
        camera_observation.current_watched_camera.value
        if camera_observation is not None
        and camera_observation.current_watched_camera is not None
        else "NONE"
    )
    hold_status = (
        (
            f"{camera_observation.hold_elapsed_ms}/"
            f"{camera_observation.confirmation_ms} ms "
            f"({camera_observation.hold_progress * 100:.1f}%)"
        )
        if camera_observation is not None
        else "--/-- ms"
    )
    lines = [
        title,
        f"FPS: {fps:5.1f}",
        f"Calibration: {calibration_status}",
        f"Thresholds L/R: {threshold_text}",
        f"Vertical quality: {vertical_status}",
        f"Vertical U/C/D: {vertical_means}",
        f"Face: {state.status.value}",
        f"Landmarks: {len(state.landmarks)}",
        f"Yaw:   {pose.yaw:7.2f}",
        f"Pitch: {pose.pitch:7.2f}",
        f"Roll:  {pose.roll:7.2f}",
        f"Left eye ratio:  {_format_optional(gaze_state.left_eye_ratio)}",
        f"Right eye ratio: {_format_optional(gaze_state.right_eye_ratio)}",
        f"Gaze X:          {_format_optional(gaze_state.gaze_x)}",
        f"Gaze direction:  {gaze_state.direction.value}",
        f"Confidence:      {gaze_state.confidence:5.2f}",
        f"Eyes: {'OPEN' if gaze_state.eyes_open else 'CLOSED'}",
        f"Candidate camera: {candidate_camera}",
        f"Hold: {hold_status}",
        f"Currently watching: {current_watched_camera}",
        (
            "EAR L/R: "
            f"{_format_optional(gaze_state.left_eye_aspect_ratio)} / "
            f"{_format_optional(gaze_state.right_eye_aspect_ratio)}"
        ),
        "Exit: q / Esc",
    ]

    x = 14
    y = 24
    line_height = 22
    panel_width = 430
    panel_height = line_height * len(lines) + 16

    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_width, 8 + panel_height), BLACK, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    for i, line in enumerate(lines):
        color = WHITE
        if line.startswith("Face:"):
            color = GREEN if state.face_detected else RED
        elif line.startswith("Gaze direction"):
            color = CYAN if gaze_state.direction.value != "UNKNOWN" else YELLOW
        elif line.startswith("Vertical quality"):
            color = (
                GREEN
                if vertical_quality is not None and vertical_quality.ready
                else YELLOW
            )
        elif line.startswith("Eyes:"):
            color = GREEN if gaze_state.eyes_open else RED
        elif line.startswith("Candidate camera"):
            color = CYAN if candidate_camera != "NONE" else YELLOW
        elif line.startswith("Currently watching"):
            color = GREEN if current_watched_camera != "NONE" else YELLOW

        cv2.putText(
            frame,
            line,
            (x, y + i * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            color,
            1,
            cv2.LINE_AA,
        )


def _format_optional(value: float | None) -> str:
    return "  -- " if value is None else f"{value:5.2f}"
