from __future__ import annotations

import math

import cv2
import numpy as np

from src.vision.vision_state import HeadPose, Landmark

# MediaPipe Face Mesh landmark indices used for a coarse solvePnP head pose.
NOSE_TIP = 1
CHIN = 152
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263
LEFT_MOUTH_CORNER = 61
RIGHT_MOUTH_CORNER = 291

POSE_LANDMARK_INDICES = (
    NOSE_TIP,
    CHIN,
    LEFT_EYE_OUTER,
    RIGHT_EYE_OUTER,
    LEFT_MOUTH_CORNER,
    RIGHT_MOUTH_CORNER,
)

# Approximate generic 3D face model in arbitrary units.
# The exact scale is not important for Euler angles; proportions are.
MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),  # nose tip
        (0.0, -330.0, -65.0),  # chin
        (-225.0, 170.0, -135.0),  # left eye outer corner
        (225.0, 170.0, -135.0),  # right eye outer corner
        (-150.0, -150.0, -125.0),  # left mouth corner
        (150.0, -150.0, -125.0),  # right mouth corner
    ],
    dtype=np.float64,
)

# The generic face model uses x=right, y=up and z=toward the viewer.
# OpenCV camera coordinates use x=right, y=down and z=away from the camera.
# This proper rotation changes basis between both right-handed systems.
OPENCV_CAMERA_TO_HEAD_COORDINATES = np.diag([1.0, -1.0, -1.0])


def estimate_head_pose(
    landmarks: tuple[Landmark, ...],
    frame_width: int,
    frame_height: int,
    *,
    image_mirrored: bool = False,
) -> HeadPose:
    indexed = {landmark.index: landmark for landmark in landmarks}
    if not all(index in indexed for index in POSE_LANDMARK_INDICES):
        return HeadPose(solved=False)

    image_points = np.array(
        [
            _to_pixel(indexed[NOSE_TIP], frame_width, frame_height),
            _to_pixel(indexed[CHIN], frame_width, frame_height),
            _to_pixel(indexed[LEFT_EYE_OUTER], frame_width, frame_height),
            _to_pixel(indexed[RIGHT_EYE_OUTER], frame_width, frame_height),
            _to_pixel(indexed[LEFT_MOUTH_CORNER], frame_width, frame_height),
            _to_pixel(indexed[RIGHT_MOUTH_CORNER], frame_width, frame_height),
        ],
        dtype=np.float64,
    )

    focal_length = float(frame_width)
    center = (frame_width / 2.0, frame_height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    distortion = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vector, _translation_vector = cv2.solvePnP(
        MODEL_POINTS,
        image_points,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    if not success:
        return HeadPose(solved=False)

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    return solvepnp_rotation_to_head_pose(
        rotation_matrix,
        image_mirrored=image_mirrored,
    )


def _to_pixel(landmark: Landmark, frame_width: int, frame_height: int) -> tuple[float, float]:
    return (landmark.x * frame_width, landmark.y * frame_height)


def solvepnp_rotation_to_head_pose(
    rotation_matrix: np.ndarray,
    *,
    image_mirrored: bool = False,
) -> HeadPose:
    """Convert solvePnP object-to-camera rotation into intuitive head angles.

    The basis conversion makes the generic frontal face rotation the identity,
    instead of treating its OpenCV representation as an approximately 180°
    rotation around X.
    """

    if rotation_matrix.shape != (3, 3):
        raise ValueError("rotation_matrix must have shape (3, 3)")
    if not np.isfinite(rotation_matrix).all():
        raise ValueError("rotation_matrix must contain only finite values")

    head_rotation = OPENCV_CAMERA_TO_HEAD_COORDINATES @ rotation_matrix
    pitch, yaw, roll = _rotation_matrix_to_euler_degrees(head_rotation)

    if image_mirrored:
        # Horizontal reflection reverses yaw and roll, but not pitch.
        yaw = -yaw
        roll = -roll

    return HeadPose(
        yaw=wrap_degrees(yaw),
        pitch=wrap_degrees(pitch),
        roll=wrap_degrees(roll),
        solved=True,
    )


def wrap_degrees(angle: float) -> float:
    """Wrap an angle to the half-open interval [-180, 180)."""

    return (angle + 180.0) % 360.0 - 180.0


class HeadPoseSmoother:
    """Exponential smoothing that follows the shortest path across angle wrap."""

    def __init__(self, alpha: float) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in the interval (0, 1]")
        self._alpha = alpha
        self._previous: HeadPose | None = None

    def update(self, pose: HeadPose) -> HeadPose:
        if not pose.solved:
            self.reset()
            return pose

        if self._previous is None:
            self._previous = pose
            return pose

        smoothed = HeadPose(
            yaw=self._smooth_angle(self._previous.yaw, pose.yaw),
            pitch=self._smooth_angle(self._previous.pitch, pose.pitch),
            roll=self._smooth_angle(self._previous.roll, pose.roll),
            solved=True,
        )
        self._previous = smoothed
        return smoothed

    def reset(self) -> None:
        self._previous = None

    def _smooth_angle(self, previous: float, current: float) -> float:
        delta = wrap_degrees(current - previous)
        return wrap_degrees(previous + self._alpha * delta)


def _rotation_matrix_to_euler_degrees(rotation_matrix: np.ndarray) -> tuple[float, float, float]:
    """Extract X/Y/Z angles as pitch/yaw/roll from a head-space rotation."""

    sy = math.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = math.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        yaw = math.atan2(-rotation_matrix[2, 0], sy)
        roll = math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    else:
        pitch = math.atan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
        yaw = math.atan2(-rotation_matrix[2, 0], sy)
        roll = 0.0

    return (math.degrees(pitch), math.degrees(yaw), math.degrees(roll))
