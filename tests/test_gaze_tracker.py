from __future__ import annotations

import math
import unittest
from dataclasses import replace

from src.config.settings import GazeTrackerSettings
from src.vision.gaze_tracker import GazeTracker
from src.vision.vision_state import (
    FaceStatus,
    FaceTrackingState,
    GazeDirection,
    Landmark,
)


def _face_state(
    *,
    left_ratio: float = 0.5,
    right_ratio: float = 0.5,
    vertical_ratio: float = 0.5,
    eyes_open: bool = True,
    rotation_degrees: float = 0.0,
) -> FaceTrackingState:
    points: dict[int, tuple[float, float]] = {}
    _add_eye(
        points,
        corners=(362, 263),
        upper=(385, 387),
        lower=(380, 373),
        iris=473,
        x_start=0.60,
        ratio=left_ratio,
        vertical_ratio=vertical_ratio,
        eyes_open=eyes_open,
        rotation_degrees=rotation_degrees,
    )
    _add_eye(
        points,
        corners=(33, 133),
        upper=(160, 158),
        lower=(144, 153),
        iris=468,
        x_start=0.20,
        ratio=right_ratio,
        vertical_ratio=vertical_ratio,
        eyes_open=eyes_open,
        rotation_degrees=rotation_degrees,
    )
    landmarks = tuple(
        Landmark(index=index, x=x, y=y, z=0.0)
        for index, (x, y) in points.items()
    )
    return FaceTrackingState(
        status=FaceStatus.DETECTED,
        frame_width=1000,
        frame_height=1000,
        landmarks=landmarks,
    )


def _add_eye(
    points: dict[int, tuple[float, float]],
    *,
    corners: tuple[int, int],
    upper: tuple[int, int],
    lower: tuple[int, int],
    iris: int,
    x_start: float,
    ratio: float,
    vertical_ratio: float,
    eyes_open: bool,
    rotation_degrees: float,
) -> None:
    width = 0.20
    upper_y = 0.47 if eyes_open else 0.499
    lower_y = 0.53 if eyes_open else 0.501
    center = (x_start + width / 2.0, 0.50)
    eye_points = {
        corners[0]: (x_start, 0.50),
        corners[1]: (x_start + width, 0.50),
        upper[0]: (x_start + 0.05, upper_y),
        upper[1]: (x_start + 0.15, upper_y),
        lower[0]: (x_start + 0.05, lower_y),
        lower[1]: (x_start + 0.15, lower_y),
        iris: (
            x_start + ratio * width,
            upper_y + vertical_ratio * (lower_y - upper_y),
        ),
    }
    points.update(
        {
            index: _rotate(point, center, rotation_degrees)
            for index, point in eye_points.items()
        }
    )


def _rotate(
    point: tuple[float, float],
    center: tuple[float, float],
    degrees: float,
) -> tuple[float, float]:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    x = point[0] - center[0]
    y = point[1] - center[1]
    return (
        center[0] + x * cosine - y * sine,
        center[1] + x * sine + y * cosine,
    )


def _mirror_state(state: FaceTrackingState) -> FaceTrackingState:
    return replace(
        state,
        landmarks=tuple(
            replace(landmark, x=1.0 - landmark.x)
            for landmark in state.landmarks
        ),
    )


def _settings(**overrides: object) -> GazeTrackerSettings:
    values: dict[str, object] = {
        "smoothing_alpha": 1.0,
        "eye_open_confirmation_frames": 1,
        "eye_closed_confirmation_frames": 3,
    }
    values.update(overrides)
    return GazeTrackerSettings(**values)  # type: ignore[arg-type]


class GazeGeometryTests(unittest.TestCase):
    def test_default_input_convention_remains_mirrored(self) -> None:
        self.assertTrue(GazeTrackerSettings().input_mirrored)

    def test_centered_iris_produces_normalized_center_metrics(self) -> None:
        gaze = GazeTracker(_settings()).process(_face_state())

        self.assertAlmostEqual(gaze.left_eye_ratio or 0.0, 0.5, places=6)
        self.assertAlmostEqual(gaze.right_eye_ratio or 0.0, 0.5, places=6)
        self.assertAlmostEqual(gaze.gaze_x or 0.0, 0.5, places=6)
        self.assertAlmostEqual(gaze.gaze_y or 0.0, 0.5, places=6)
        self.assertGreater(gaze.left_eye_aspect_ratio or 0.0, 0.18)
        self.assertTrue(gaze.eyes_open)

    def test_eye_axis_projection_is_stable_under_roll(self) -> None:
        gaze = GazeTracker(_settings()).process(
            _face_state(left_ratio=0.30, right_ratio=0.30, rotation_degrees=25.0)
        )

        self.assertAlmostEqual(gaze.left_eye_ratio or 0.0, 0.30, places=6)
        self.assertAlmostEqual(gaze.right_eye_ratio or 0.0, 0.30, places=6)
        self.assertEqual(gaze.direction, GazeDirection.LEFT)

    def test_vertical_ratio_uses_top_to_bottom_coordinates(self) -> None:
        upward = GazeTracker(_settings()).process(
            _face_state(vertical_ratio=0.25)
        )
        downward = GazeTracker(_settings()).process(
            _face_state(vertical_ratio=0.75)
        )

        self.assertAlmostEqual(upward.gaze_y or 0.0, 0.25, places=6)
        self.assertAlmostEqual(downward.gaze_y or 0.0, 0.75, places=6)
        self.assertLess(upward.gaze_y or 1.0, downward.gaze_y or 0.0)

    def test_eye_ratios_are_clamped_after_tolerance_validation(self) -> None:
        left_edge = GazeTracker(_settings()).process(
            _face_state(left_ratio=-0.10, right_ratio=-0.10)
        )
        right_edge = GazeTracker(_settings()).process(
            _face_state(left_ratio=1.10, right_ratio=1.10)
        )

        self.assertEqual(left_edge.left_eye_ratio, 0.0)
        self.assertEqual(left_edge.right_eye_ratio, 0.0)
        self.assertEqual(left_edge.gaze_x, 0.0)
        self.assertEqual(right_edge.left_eye_ratio, 1.0)
        self.assertEqual(right_edge.right_eye_ratio, 1.0)
        self.assertEqual(right_edge.gaze_x, 1.0)

    def test_default_mirrored_mode_preserves_existing_image_geometry(self) -> None:
        original_state = _face_state(left_ratio=0.25, right_ratio=0.25)
        original = GazeTracker(_settings()).process(original_state)
        mirrored = GazeTracker(_settings()).process(_mirror_state(original_state))

        self.assertAlmostEqual(original.gaze_x or 0.0, 0.25)
        self.assertEqual(original.direction, GazeDirection.LEFT)
        self.assertAlmostEqual(mirrored.gaze_x or 0.0, 0.75)
        self.assertEqual(mirrored.direction, GazeDirection.RIGHT)

    def test_unmirrored_input_is_normalized_without_changing_vertical_ratio(
        self,
    ) -> None:
        mirrored_state = _face_state(
            left_ratio=0.25,
            right_ratio=0.25,
            vertical_ratio=0.30,
        )
        mirrored = GazeTracker(_settings(input_mirrored=True)).process(
            mirrored_state
        )
        unmirrored = GazeTracker(_settings(input_mirrored=False)).process(
            _mirror_state(mirrored_state)
        )

        self.assertAlmostEqual(unmirrored.left_eye_ratio or 0.0, 0.25)
        self.assertAlmostEqual(unmirrored.right_eye_ratio or 0.0, 0.25)
        self.assertAlmostEqual(unmirrored.gaze_x or 0.0, mirrored.gaze_x or 0.0)
        self.assertAlmostEqual(unmirrored.gaze_y or 0.0, mirrored.gaze_y or 0.0)
        self.assertEqual(unmirrored.direction, GazeDirection.LEFT)

    def test_unmirrored_ratios_remain_clamped_to_public_contract(self) -> None:
        left_edge = GazeTracker(_settings(input_mirrored=False)).process(
            _mirror_state(_face_state(left_ratio=-0.10, right_ratio=-0.10))
        )
        right_edge = GazeTracker(_settings(input_mirrored=False)).process(
            _mirror_state(_face_state(left_ratio=1.10, right_ratio=1.10))
        )

        self.assertEqual(left_edge.left_eye_ratio, 0.0)
        self.assertEqual(left_edge.right_eye_ratio, 0.0)
        self.assertEqual(left_edge.gaze_x, 0.0)
        self.assertEqual(right_edge.left_eye_ratio, 1.0)
        self.assertEqual(right_edge.right_eye_ratio, 1.0)
        self.assertEqual(right_edge.gaze_x, 1.0)


class GazeClassificationTests(unittest.TestCase):
    def test_left_center_and_right_thresholds(self) -> None:
        cases = (
            (0.30, GazeDirection.LEFT),
            (0.50, GazeDirection.CENTER),
            (0.70, GazeDirection.RIGHT),
        )

        for ratio, expected in cases:
            with self.subTest(ratio=ratio):
                tracker = GazeTracker(_settings())
                gaze = tracker.process(
                    _face_state(left_ratio=ratio, right_ratio=ratio)
                )
                self.assertEqual(gaze.direction, expected)

    def test_disagreeing_eyes_produce_unknown(self) -> None:
        tracker = GazeTracker(_settings())
        gaze = tracker.process(
            _face_state(left_ratio=0.20, right_ratio=0.80)
        )
        transient_closed = tracker.process(_face_state(eyes_open=False))

        self.assertEqual(gaze.direction, GazeDirection.UNKNOWN)
        self.assertEqual(gaze.confidence, 0.0)
        self.assertTrue(transient_closed.eyes_open)
        self.assertEqual(transient_closed.direction, GazeDirection.UNKNOWN)

    def test_ema_smooths_gaze_before_classification(self) -> None:
        tracker = GazeTracker(_settings(smoothing_alpha=0.5))
        first = tracker.process(_face_state(left_ratio=0.20, right_ratio=0.20))
        second = tracker.process(_face_state(left_ratio=0.80, right_ratio=0.80))

        self.assertEqual(first.direction, GazeDirection.LEFT)
        self.assertAlmostEqual(second.gaze_x or 0.0, 0.5)
        self.assertEqual(second.direction, GazeDirection.CENTER)

    def test_low_confidence_sample_does_not_contaminate_ema(self) -> None:
        tracker = GazeTracker(_settings(smoothing_alpha=0.5))
        first_center = tracker.process(_face_state())
        invalid = tracker.process(
            _face_state(left_ratio=0.70, right_ratio=1.20)
        )
        second_center = tracker.process(_face_state())

        self.assertEqual(first_center.direction, GazeDirection.CENTER)
        self.assertEqual(invalid.direction, GazeDirection.UNKNOWN)
        self.assertEqual(second_center.direction, GazeDirection.CENTER)
        self.assertAlmostEqual(second_center.gaze_x or 0.0, 0.5)

    def test_unknown_invalidates_last_confident_transient_gaze(self) -> None:
        tracker = GazeTracker(_settings())
        valid_left = tracker.process(
            _face_state(left_ratio=0.20, right_ratio=0.20)
        )
        unknown = tracker.process(
            _face_state(left_ratio=0.20, right_ratio=0.80)
        )
        transient_closed = tracker.process(_face_state(eyes_open=False))

        self.assertEqual(valid_left.direction, GazeDirection.LEFT)
        self.assertEqual(unknown.direction, GazeDirection.UNKNOWN)
        self.assertTrue(transient_closed.eyes_open)
        self.assertEqual(transient_closed.direction, GazeDirection.UNKNOWN)


class EyeStateTests(unittest.TestCase):
    def test_public_reset_clears_ema_debounce_and_cached_gaze(self) -> None:
        tracker = GazeTracker(
            _settings(
                smoothing_alpha=0.5,
                eye_open_confirmation_frames=2,
            )
        )
        tracker.process(_face_state(left_ratio=0.20, right_ratio=0.20))
        tracker.process(_face_state(left_ratio=0.20, right_ratio=0.20))
        smoothed = tracker.process(
            _face_state(left_ratio=0.80, right_ratio=0.80)
        )

        tracker.reset()
        warming = tracker.process(
            _face_state(left_ratio=0.80, right_ratio=0.80)
        )
        fresh = tracker.process(
            _face_state(left_ratio=0.80, right_ratio=0.80)
        )

        self.assertAlmostEqual(smoothed.gaze_x or 0.0, 0.50)
        self.assertFalse(warming.eyes_open)
        self.assertEqual(warming.direction, GazeDirection.UNKNOWN)
        self.assertTrue(fresh.eyes_open)
        self.assertAlmostEqual(fresh.gaze_x or 0.0, 0.80)
        self.assertEqual(fresh.direction, GazeDirection.RIGHT)

    def test_unmirrored_reset_clears_normalized_ema_state(self) -> None:
        tracker = GazeTracker(
            _settings(
                input_mirrored=False,
                smoothing_alpha=0.5,
            )
        )
        first = tracker.process(
            _mirror_state(_face_state(left_ratio=0.20, right_ratio=0.20))
        )
        smoothed = tracker.process(
            _mirror_state(_face_state(left_ratio=0.80, right_ratio=0.80))
        )

        tracker.reset()
        fresh = tracker.process(
            _mirror_state(_face_state(left_ratio=0.80, right_ratio=0.80))
        )

        self.assertAlmostEqual(first.gaze_x or 0.0, 0.20)
        self.assertAlmostEqual(smoothed.gaze_x or 0.0, 0.50)
        self.assertAlmostEqual(fresh.gaze_x or 0.0, 0.80)

    def test_single_closed_frame_is_debounced(self) -> None:
        tracker = GazeTracker(
            _settings(
                eye_open_confirmation_frames=2,
                eye_closed_confirmation_frames=3,
            )
        )
        tracker.process(_face_state())
        opened = tracker.process(_face_state())
        blink = tracker.process(_face_state(eyes_open=False))

        self.assertTrue(opened.eyes_open)
        self.assertTrue(blink.eyes_open)
        self.assertEqual(blink.direction, opened.direction)

    def test_sustained_closure_and_reopening_are_confirmed(self) -> None:
        tracker = GazeTracker(
            _settings(
                eye_open_confirmation_frames=2,
                eye_closed_confirmation_frames=3,
            )
        )
        tracker.process(_face_state())
        tracker.process(_face_state())

        tracker.process(_face_state(eyes_open=False))
        tracker.process(_face_state(eyes_open=False))
        closed = tracker.process(_face_state(eyes_open=False))
        reopening = tracker.process(_face_state())
        reopened = tracker.process(_face_state())

        self.assertFalse(closed.eyes_open)
        self.assertEqual(closed.direction, GazeDirection.UNKNOWN)
        self.assertFalse(reopening.eyes_open)
        self.assertTrue(reopened.eyes_open)

    def test_no_face_returns_unknown_and_resets_filters(self) -> None:
        tracker = GazeTracker(_settings(smoothing_alpha=0.5))
        tracker.process(_face_state(left_ratio=0.20, right_ratio=0.20))
        no_face = tracker.process(
            FaceTrackingState(
                status=FaceStatus.NO_FACE,
                frame_width=1000,
                frame_height=1000,
            )
        )
        after_reset = tracker.process(
            _face_state(left_ratio=0.80, right_ratio=0.80)
        )

        self.assertFalse(no_face.face_detected)
        self.assertFalse(no_face.eyes_open)
        self.assertEqual(no_face.direction, GazeDirection.UNKNOWN)
        self.assertAlmostEqual(after_reset.gaze_x or 0.0, 0.80)

    def test_missing_iris_landmark_returns_unknown(self) -> None:
        complete = _face_state()
        incomplete = replace(
            complete,
            landmarks=tuple(
                landmark for landmark in complete.landmarks if landmark.index != 473
            ),
        )

        gaze = GazeTracker(_settings()).process(incomplete)

        self.assertTrue(gaze.face_detected)
        self.assertFalse(gaze.eyes_open)
        self.assertEqual(gaze.direction, GazeDirection.UNKNOWN)
        self.assertIsNone(gaze.gaze_x)


if __name__ == "__main__":
    unittest.main()
