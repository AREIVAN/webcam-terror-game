from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from src.config.settings import GazeTrackerSettings
from src.vision.vision_state import (
    FaceTrackingState,
    GazeDirection,
    GazeState,
    Landmark,
)

# MediaPipe Face Landmarker refined eye/iris landmarks.
RIGHT_IRIS_CENTER = 468
LEFT_IRIS_CENTER = 473

RIGHT_EYE_CONTOUR = (33, 160, 158, 133, 153, 144)
LEFT_EYE_CONTOUR = (362, 385, 387, 263, 373, 380)
EYE_CONTOURS = (LEFT_EYE_CONTOUR, RIGHT_EYE_CONTOUR)
IRIS_CENTER_INDICES = (LEFT_IRIS_CENTER, RIGHT_IRIS_CENTER)


@dataclass(frozen=True)
class _EyeDefinition:
    corners: tuple[int, int]
    upper: tuple[int, int]
    lower: tuple[int, int]
    iris_center: int


@dataclass(frozen=True)
class _EyeMetrics:
    horizontal_ratio: float
    vertical_ratio: float
    aspect_ratio: float


LEFT_EYE = _EyeDefinition(
    corners=(362, 263),
    upper=(385, 387),
    lower=(380, 373),
    iris_center=LEFT_IRIS_CENTER,
)
RIGHT_EYE = _EyeDefinition(
    corners=(33, 133),
    upper=(160, 158),
    lower=(144, 153),
    iris_center=RIGHT_IRIS_CENTER,
)


class GazeTracker:
    """Derive player/interface-space gaze and stable eye state from landmarks."""

    def __init__(self, settings: GazeTrackerSettings) -> None:
        _validate_settings(settings)
        self._settings = settings
        self._eyes_open_debouncer = _BooleanDebouncer(
            false_confirmation_frames=settings.eye_closed_confirmation_frames,
            true_confirmation_frames=settings.eye_open_confirmation_frames,
        )
        self._smoothed_gaze_x: float | None = None
        self._smoothed_gaze_y: float | None = None
        self._last_confident_state: GazeState | None = None

    def process(self, face_state: FaceTrackingState) -> GazeState:
        if not face_state.face_detected:
            self.reset()
            return GazeState(face_detected=False)

        indexed = {landmark.index: landmark for landmark in face_state.landmarks}
        left = _extract_eye_metrics(
            indexed,
            LEFT_EYE,
            face_state.frame_width,
            face_state.frame_height,
        )
        right = _extract_eye_metrics(
            indexed,
            RIGHT_EYE,
            face_state.frame_width,
            face_state.frame_height,
        )
        if left is None or right is None:
            self.reset()
            return GazeState(face_detected=True)

        left_horizontal_ratio = _normalize_horizontal_ratio(
            left.horizontal_ratio,
            input_mirrored=self._settings.input_mirrored,
        )
        right_horizontal_ratio = _normalize_horizontal_ratio(
            right.horizontal_ratio,
            input_mirrored=self._settings.input_mirrored,
        )
        raw_eyes_open = (
            left.aspect_ratio >= self._settings.eye_aspect_ratio_threshold
            and right.aspect_ratio >= self._settings.eye_aspect_ratio_threshold
        )
        eyes_open = self._eyes_open_debouncer.update(raw_eyes_open)

        if not raw_eyes_open and eyes_open:
            if self._last_confident_state is not None:
                return GazeState(
                    direction=self._last_confident_state.direction,
                    gaze_x=self._last_confident_state.gaze_x,
                    gaze_y=self._last_confident_state.gaze_y,
                    confidence=self._last_confident_state.confidence,
                    left_eye_ratio=left_horizontal_ratio,
                    right_eye_ratio=right_horizontal_ratio,
                    face_detected=True,
                    eyes_open=True,
                    left_eye_aspect_ratio=left.aspect_ratio,
                    right_eye_aspect_ratio=right.aspect_ratio,
                )
            return GazeState(
                left_eye_ratio=left_horizontal_ratio,
                right_eye_ratio=right_horizontal_ratio,
                face_detected=True,
                eyes_open=True,
                left_eye_aspect_ratio=left.aspect_ratio,
                right_eye_aspect_ratio=right.aspect_ratio,
            )

        raw_gaze_x = _clamp_unit(
            (left_horizontal_ratio + right_horizontal_ratio) / 2.0
        )
        raw_gaze_y = _clamp_unit((left.vertical_ratio + right.vertical_ratio) / 2.0)
        confidence = _eye_agreement_confidence(
            left_horizontal_ratio,
            right_horizontal_ratio,
            self._settings.max_eye_ratio_disagreement,
        )
        has_confident_gaze = confidence >= self._settings.min_confidence

        if eyes_open and has_confident_gaze:
            gaze_x = self._smooth_x(raw_gaze_x)
            gaze_y = self._smooth_y(raw_gaze_y)
            direction = self._classify(gaze_x, confidence)
        elif eyes_open:
            gaze_x = raw_gaze_x
            gaze_y = raw_gaze_y
            direction = GazeDirection.UNKNOWN
        else:
            self._reset_gaze_filter()
            gaze_x = raw_gaze_x
            gaze_y = raw_gaze_y
            direction = GazeDirection.UNKNOWN
            confidence = 0.0

        state = GazeState(
            direction=direction,
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            confidence=confidence,
            left_eye_ratio=left_horizontal_ratio,
            right_eye_ratio=right_horizontal_ratio,
            face_detected=True,
            eyes_open=eyes_open,
            left_eye_aspect_ratio=left.aspect_ratio,
            right_eye_aspect_ratio=right.aspect_ratio,
        )
        if direction is not GazeDirection.UNKNOWN:
            self._last_confident_state = state
        else:
            self._last_confident_state = None
        return state

    def reset(self) -> None:
        """Clear EMA, eye debounce and cached gaze without changing settings."""

        self._eyes_open_debouncer.reset()
        self._reset_gaze_filter()
        self._last_confident_state = None

    def _classify(self, gaze_x: float, confidence: float) -> GazeDirection:
        if confidence < self._settings.min_confidence:
            return GazeDirection.UNKNOWN
        if gaze_x < self._settings.left_threshold:
            return GazeDirection.LEFT
        if gaze_x > self._settings.right_threshold:
            return GazeDirection.RIGHT
        return GazeDirection.CENTER

    def _smooth_x(self, value: float) -> float:
        self._smoothed_gaze_x = _ema(
            self._smoothed_gaze_x,
            value,
            self._settings.smoothing_alpha,
        )
        return self._smoothed_gaze_x

    def _smooth_y(self, value: float) -> float:
        self._smoothed_gaze_y = _ema(
            self._smoothed_gaze_y,
            value,
            self._settings.smoothing_alpha,
        )
        return self._smoothed_gaze_y

    def _reset_gaze_filter(self) -> None:
        self._smoothed_gaze_x = None
        self._smoothed_gaze_y = None


class _BooleanDebouncer:
    def __init__(
        self,
        *,
        false_confirmation_frames: int,
        true_confirmation_frames: int,
    ) -> None:
        self._false_confirmation_frames = false_confirmation_frames
        self._true_confirmation_frames = true_confirmation_frames
        self._stable_value = False
        self._candidate: bool | None = None
        self._candidate_frames = 0

    def update(self, value: bool) -> bool:
        if value == self._stable_value:
            self._candidate = None
            self._candidate_frames = 0
            return self._stable_value

        if value == self._candidate:
            self._candidate_frames += 1
        else:
            self._candidate = value
            self._candidate_frames = 1

        required_frames = (
            self._true_confirmation_frames
            if value
            else self._false_confirmation_frames
        )
        if self._candidate_frames >= required_frames:
            self._stable_value = value
            self._candidate = None
            self._candidate_frames = 0
        return self._stable_value

    def reset(self) -> None:
        self._stable_value = False
        self._candidate = None
        self._candidate_frames = 0


def _extract_eye_metrics(
    landmarks: dict[int, Landmark],
    definition: _EyeDefinition,
    frame_width: int,
    frame_height: int,
) -> _EyeMetrics | None:
    required = (
        *definition.corners,
        *definition.upper,
        *definition.lower,
        definition.iris_center,
    )
    if not all(index in landmarks for index in required):
        return None

    corner_a = _to_pixel(landmarks[definition.corners[0]], frame_width, frame_height)
    corner_b = _to_pixel(landmarks[definition.corners[1]], frame_width, frame_height)
    display_left, display_right = sorted((corner_a, corner_b), key=lambda point: point[0])

    upper_points = [
        _to_pixel(landmarks[index], frame_width, frame_height)
        for index in definition.upper
    ]
    lower_points = [
        _to_pixel(landmarks[index], frame_width, frame_height)
        for index in definition.lower
    ]
    upper_center = _mean_point(upper_points)
    lower_center = _mean_point(lower_points)
    display_top, display_bottom = sorted(
        (upper_center, lower_center),
        key=lambda point: point[1],
    )
    iris = _to_pixel(landmarks[definition.iris_center], frame_width, frame_height)

    horizontal_ratio = _projected_ratio(iris, display_left, display_right)
    vertical_ratio = _projected_ratio(iris, display_top, display_bottom)
    eye_width = _distance(corner_a, corner_b)
    if horizontal_ratio is None or vertical_ratio is None or eye_width < 1e-6:
        return None

    vertical_distance = sum(
        _distance(upper, lower)
        for upper, lower in zip(upper_points, lower_points, strict=True)
    )
    aspect_ratio = vertical_distance / (2.0 * eye_width)

    if not -0.25 <= horizontal_ratio <= 1.25:
        return None
    if not -0.50 <= vertical_ratio <= 1.50:
        return None
    return _EyeMetrics(
        horizontal_ratio=_clamp_unit(horizontal_ratio),
        vertical_ratio=_clamp_unit(vertical_ratio),
        aspect_ratio=aspect_ratio,
    )


def _projected_ratio(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float | None:
    axis_x = end[0] - start[0]
    axis_y = end[1] - start[1]
    denominator = axis_x * axis_x + axis_y * axis_y
    if denominator < 1e-6:
        return None
    offset_x = point[0] - start[0]
    offset_y = point[1] - start[1]
    return (offset_x * axis_x + offset_y * axis_y) / denominator


def _eye_agreement_confidence(
    left_ratio: float,
    right_ratio: float,
    max_disagreement: float,
) -> float:
    disagreement = abs(left_ratio - right_ratio)
    return _clamp_unit(1.0 - disagreement / max_disagreement)


def _ema(previous: float | None, current: float, alpha: float) -> float:
    if previous is None:
        return current
    return previous + alpha * (current - previous)


def _to_pixel(
    landmark: Landmark,
    frame_width: int,
    frame_height: int,
) -> tuple[float, float]:
    return (landmark.x * frame_width, landmark.y * frame_height)


def _mean_point(points: list[tuple[float, float]]) -> tuple[float, float]:
    return (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, value))


def _normalize_horizontal_ratio(
    image_ratio: float,
    *,
    input_mirrored: bool,
) -> float:
    """Convert image-x eye geometry to the player/interface left-right axis."""

    if input_mirrored:
        return image_ratio
    return 1.0 - image_ratio


def _validate_settings(settings: GazeTrackerSettings) -> None:
    if not isinstance(settings.input_mirrored, bool):
        raise ValueError("input_mirrored must be a boolean")
    if not 0.0 < settings.smoothing_alpha <= 1.0:
        raise ValueError("smoothing_alpha must be in the interval (0, 1]")
    if not 0.0 <= settings.left_threshold < settings.right_threshold <= 1.0:
        raise ValueError("gaze thresholds must satisfy 0 <= left < right <= 1")
    if settings.eye_aspect_ratio_threshold <= 0.0:
        raise ValueError("eye_aspect_ratio_threshold must be positive")
    if settings.eye_closed_confirmation_frames < 1:
        raise ValueError("eye_closed_confirmation_frames must be at least 1")
    if settings.eye_open_confirmation_frames < 1:
        raise ValueError("eye_open_confirmation_frames must be at least 1")
    if settings.max_eye_ratio_disagreement <= 0.0:
        raise ValueError("max_eye_ratio_disagreement must be positive")
    if not 0.0 <= settings.min_confidence <= 1.0:
        raise ValueError("min_confidence must be in the interval [0, 1]")
