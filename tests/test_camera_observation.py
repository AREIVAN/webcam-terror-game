from __future__ import annotations

import ast
import math
import unittest
from contextlib import redirect_stderr
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.config.settings import CameraWatchSettings, FaceTrackerSettings
from src.game.camera_observation import (
    CameraId,
    CameraWatchResolver,
)
from src.integration.gaze_camera_mapper import (
    CameraGrid2DConfig,
    build_camera_grid_2d_config,
    map_gaze_to_camera,
)
from src.main import _parse_args
from src.ui.debug_overlay import draw_debug_overlay
from src.vision.calibration import build_calibration_profile
from src.vision.vision_state import (
    FaceStatus,
    FaceTrackingState,
    GazeDirection,
    GazeState,
)
from tests.test_calibration import _target_results


def _face(*, detected: bool = True) -> FaceTrackingState:
    return FaceTrackingState(
        status=FaceStatus.DETECTED if detected else FaceStatus.NO_FACE,
        frame_width=960,
        frame_height=540,
    )


def _gaze(
    direction: GazeDirection = GazeDirection.CENTER,
    *,
    confidence: float = 0.9,
    face_detected: bool = True,
    eyes_open: bool = True,
    gaze_y: float | None = 0.5,
) -> GazeState:
    gaze_x_by_direction = {
        GazeDirection.LEFT: 0.3,
        GazeDirection.CENTER: 0.5,
        GazeDirection.RIGHT: 0.7,
        GazeDirection.UNKNOWN: 0.5,
    }
    gaze_x = gaze_x_by_direction[direction]
    return GazeState(
        direction=direction,
        gaze_x=gaze_x,
        gaze_y=gaze_y,
        confidence=confidence,
        left_eye_ratio=gaze_x,
        right_eye_ratio=gaze_x,
        face_detected=face_detected,
        eyes_open=eyes_open,
    )


def _invalid_vision_states() -> tuple[
    tuple[FaceTrackingState, GazeState],
    ...,
]:
    return (
        (_face(detected=False), _gaze()),
        (_face(), _gaze(face_detected=False)),
        (_face(), _gaze(eyes_open=False)),
        (_face(), _gaze(GazeDirection.UNKNOWN)),
        (_face(), _gaze(confidence=0.49)),
        (_face(), _gaze(confidence=1.2)),
        (_face(), replace(_gaze(), confidence=math.nan)),
        (_face(), replace(_gaze(), gaze_x=None)),
        (_face(), replace(_gaze(), gaze_x=1.2)),
        (_face(), replace(_gaze(), left_eye_ratio=-0.1)),
        (_face(), replace(_gaze(), right_eye_ratio=1.1)),
    )


def _ready_grid_mapping() -> CameraGrid2DConfig:
    profile = build_calibration_profile(
        _target_results(
            left=0.30,
            center=0.50,
            right=0.70,
            up_y=0.30,
            center_y=0.50,
            down_y=0.70,
        ),
        min_horizontal_separation=0.05,
    )
    return build_camera_grid_2d_config(profile)


class CameraWatchResolverTests(unittest.TestCase):
    def test_confirms_at_250_ms_but_not_at_249_ms(self) -> None:
        resolver = CameraWatchResolver(confirmation_ms=250)

        initial = resolver.update(
            CameraId.CAMERA_1,
            observable=True,
            timestamp_ms=1000,
        )
        before = resolver.update(
            CameraId.CAMERA_1,
            observable=True,
            timestamp_ms=1249,
        )
        confirmed = resolver.update(
            CameraId.CAMERA_1,
            observable=True,
            timestamp_ms=1250,
        )

        self.assertIsNone(initial.current_watched_camera)
        self.assertEqual(before.hold_elapsed_ms, 249)
        self.assertAlmostEqual(before.hold_progress, 249 / 250)
        self.assertIsNone(before.current_watched_camera)
        self.assertEqual(confirmed.current_watched_camera, CameraId.CAMERA_1)
        self.assertEqual(confirmed.confirmed_camera, CameraId.CAMERA_1)
        self.assertTrue(confirmed.confirmed)
        self.assertTrue(confirmed.is_watched)

    def test_changing_camera_restarts_confirmation(self) -> None:
        resolver = CameraWatchResolver(confirmation_ms=250)
        resolver.update(CameraId.CAMERA_1, observable=True, timestamp_ms=0)
        resolver.update(CameraId.CAMERA_1, observable=True, timestamp_ms=250)

        changed = resolver.update(
            CameraId.CAMERA_2,
            observable=True,
            timestamp_ms=300,
        )
        confirmed = resolver.update(
            CameraId.CAMERA_2,
            observable=True,
            timestamp_ms=550,
        )

        self.assertEqual(changed.candidate_camera, CameraId.CAMERA_2)
        self.assertEqual(changed.hold_elapsed_ms, 0)
        self.assertIsNone(changed.current_watched_camera)
        self.assertEqual(confirmed.current_watched_camera, CameraId.CAMERA_2)

    def test_invalid_sample_immediately_clears_confirmed_camera(self) -> None:
        resolver = CameraWatchResolver(confirmation_ms=250)
        resolver.update(CameraId.CAMERA_3, observable=True, timestamp_ms=0)
        resolver.update(CameraId.CAMERA_3, observable=True, timestamp_ms=250)

        invalidated = resolver.update(
            CameraId.CAMERA_3,
            observable=False,
            timestamp_ms=251,
        )

        self.assertFalse(invalidated.observable)
        self.assertIsNone(invalidated.candidate_camera)
        self.assertIsNone(invalidated.current_watched_camera)
        self.assertEqual(invalidated.hold_elapsed_ms, 0)

    def test_confirmation_persists_while_same_candidate_remains_valid(self) -> None:
        resolver = CameraWatchResolver(confirmation_ms=250)
        resolver.update(CameraId.CAMERA_2, observable=True, timestamp_ms=100)
        resolver.update(CameraId.CAMERA_2, observable=True, timestamp_ms=350)

        persistent = resolver.update(
            CameraId.CAMERA_2,
            observable=True,
            timestamp_ms=800,
        )

        self.assertEqual(persistent.current_watched_camera, CameraId.CAMERA_2)
        self.assertEqual(persistent.hold_elapsed_ms, 700)
        self.assertEqual(persistent.hold_progress, 1.0)

    def test_regressive_timestamp_resets_then_raises(self) -> None:
        resolver = CameraWatchResolver(confirmation_ms=250)
        resolver.update(CameraId.CAMERA_1, observable=True, timestamp_ms=100)
        resolver.update(CameraId.CAMERA_1, observable=True, timestamp_ms=350)

        with self.assertRaisesRegex(ValueError, "monotonic"):
            resolver.update(
                CameraId.CAMERA_1,
                observable=True,
                timestamp_ms=349,
            )

        restarted = resolver.update(
            CameraId.CAMERA_1,
            observable=True,
            timestamp_ms=400,
        )
        self.assertEqual(restarted.hold_elapsed_ms, 0)
        self.assertIsNone(restarted.current_watched_camera)

    def test_reset_clears_candidate_and_confirmation(self) -> None:
        resolver = CameraWatchResolver(confirmation_ms=250)
        resolver.update(CameraId.CAMERA_1, observable=True, timestamp_ms=0)
        resolver.update(CameraId.CAMERA_1, observable=True, timestamp_ms=250)

        reset_state = resolver.reset()

        self.assertIsNone(reset_state.candidate_camera)
        self.assertIsNone(reset_state.current_watched_camera)
        self.assertEqual(reset_state.hold_elapsed_ms, 0)
        self.assertIsNone(reset_state.timestamp_ms)


class GazeCameraMapperTests(unittest.TestCase):
    def test_camera_ids_cover_two_by_three_grid(self) -> None:
        self.assertEqual(
            tuple(CameraId),
            (
                CameraId.CAMERA_1,
                CameraId.CAMERA_2,
                CameraId.CAMERA_3,
                CameraId.CAMERA_4,
                CameraId.CAMERA_5,
                CameraId.CAMERA_6,
            ),
        )

    def test_maps_each_horizontal_direction(self) -> None:
        expected = {
            GazeDirection.LEFT: CameraId.CAMERA_1,
            GazeDirection.CENTER: CameraId.CAMERA_2,
            GazeDirection.RIGHT: CameraId.CAMERA_3,
        }

        for direction, camera in expected.items():
            with self.subTest(direction=direction):
                mapped = map_gaze_to_camera(
                    _face(),
                    _gaze(direction),
                    min_confidence=0.5,
                )
                self.assertTrue(mapped.observable)
                self.assertEqual(mapped.candidate_camera, camera)

    def test_grid_2d_maps_all_six_normalized_cells(self) -> None:
        mapping = _ready_grid_mapping()
        cases = (
            (GazeDirection.LEFT, 0.30, CameraId.CAMERA_1),
            (GazeDirection.CENTER, 0.30, CameraId.CAMERA_2),
            (GazeDirection.RIGHT, 0.30, CameraId.CAMERA_3),
            (GazeDirection.LEFT, 0.70, CameraId.CAMERA_4),
            (GazeDirection.CENTER, 0.70, CameraId.CAMERA_5),
            (GazeDirection.RIGHT, 0.70, CameraId.CAMERA_6),
        )

        for direction, gaze_y, expected in cases:
            with self.subTest(direction=direction, gaze_y=gaze_y):
                mapped = map_gaze_to_camera(
                    _face(),
                    _gaze(direction, gaze_y=gaze_y),
                    min_confidence=0.5,
                    mapping_2d=mapping,
                )

                self.assertTrue(mapped.observable)
                self.assertEqual(mapped.candidate_camera, expected)

    def test_grid_threshold_boundaries_and_center_band_are_explicit(
        self,
    ) -> None:
        mapping = _ready_grid_mapping()
        cases = (
            (0.000, 0.00, CameraId.CAMERA_1),
            (0.399, 0.40, CameraId.CAMERA_1),
            (0.400, 0.40, CameraId.CAMERA_2),
            (0.600, 0.60, CameraId.CAMERA_5),
            (0.601, 0.60, CameraId.CAMERA_6),
            (1.000, 1.00, CameraId.CAMERA_6),
            (0.50, 0.401, None),
            (0.50, 0.500, None),
            (0.50, 0.599, None),
        )

        for gaze_x, gaze_y, expected in cases:
            with self.subTest(gaze_x=gaze_x, gaze_y=gaze_y):
                gaze = replace(
                    _gaze(gaze_y=gaze_y),
                    gaze_x=gaze_x,
                )
                mapped = map_gaze_to_camera(
                    _face(),
                    gaze,
                    min_confidence=0.5,
                    mapping_2d=mapping,
                )

                self.assertEqual(mapped.candidate_camera, expected)
                self.assertEqual(mapped.observable, expected is not None)

    def test_grid_uses_coordinates_even_when_direction_is_unknown(self) -> None:
        mapped = map_gaze_to_camera(
            _face(),
            replace(
                _gaze(GazeDirection.UNKNOWN, gaze_y=0.30),
                gaze_x=0.30,
            ),
            min_confidence=0.5,
            mapping_2d=_ready_grid_mapping(),
        )

        self.assertTrue(mapped.observable)
        self.assertEqual(mapped.candidate_camera, CameraId.CAMERA_1)

    def test_grid_is_not_observable_when_vertical_quality_is_not_ready(
        self,
    ) -> None:
        profile = build_calibration_profile(
            _target_results(
                up_y=0.3834512858,
                center_y=0.3858863249,
                down_y=0.3688980739,
            ),
            min_horizontal_separation=0.05,
        )
        mapping = build_camera_grid_2d_config(profile)

        mapped = map_gaze_to_camera(
            _face(),
            _gaze(GazeDirection.LEFT, gaze_y=0.30),
            min_confidence=0.5,
            mapping_2d=mapping,
        )

        self.assertFalse(mapping.vertical_thresholds.ready)
        self.assertFalse(mapped.observable)
        self.assertIsNone(mapped.candidate_camera)

    def test_grid_rejects_invalid_vertical_data_and_closed_eyes(self) -> None:
        mapping = _ready_grid_mapping()
        invalid_gazes = (
            _gaze(gaze_y=None),
            _gaze(gaze_y=-0.1),
            _gaze(gaze_y=1.1),
            _gaze(gaze_y=math.nan),
            _gaze(gaze_y=0.30, eyes_open=False),
        )

        for gaze in invalid_gazes:
            with self.subTest(gaze=gaze):
                mapped = map_gaze_to_camera(
                    _face(),
                    gaze,
                    min_confidence=0.5,
                    mapping_2d=mapping,
                )

                self.assertFalse(mapped.observable)
                self.assertIsNone(mapped.candidate_camera)

    def test_default_three_camera_mapping_does_not_require_gaze_y(self) -> None:
        for gaze_y in (None, math.nan, -1.0, 2.0):
            with self.subTest(gaze_y=gaze_y):
                mapped = map_gaze_to_camera(
                    _face(),
                    _gaze(GazeDirection.RIGHT, gaze_y=gaze_y),
                    min_confidence=0.5,
                )

                self.assertTrue(mapped.observable)
                self.assertEqual(
                    mapped.candidate_camera,
                    CameraId.CAMERA_3,
                )

    def test_grid_configuration_validates_horizontal_thresholds(self) -> None:
        vertical = _ready_grid_mapping().vertical_thresholds
        for left, right in (
            (-0.1, 0.6),
            (0.4, 1.1),
            (0.6, 0.4),
            (math.nan, 0.6),
        ):
            with self.subTest(left=left, right=right):
                with self.assertRaises(ValueError):
                    CameraGrid2DConfig(left, right, vertical)

    def test_invalid_vision_states_are_not_observable(self) -> None:
        for face_state, gaze_state in _invalid_vision_states():
            with self.subTest(face=face_state.status, gaze=gaze_state):
                mapped = map_gaze_to_camera(
                    face_state,
                    gaze_state,
                    min_confidence=0.5,
                )
                self.assertFalse(mapped.observable)
                self.assertIsNone(mapped.candidate_camera)

    def test_each_invalid_vision_state_clears_a_confirmation(self) -> None:
        for face_state, gaze_state in _invalid_vision_states():
            with self.subTest(face=face_state.status, gaze=gaze_state):
                resolver = CameraWatchResolver(confirmation_ms=250)
                resolver.update(
                    CameraId.CAMERA_2,
                    observable=True,
                    timestamp_ms=0,
                )
                resolver.update(
                    CameraId.CAMERA_2,
                    observable=True,
                    timestamp_ms=250,
                )
                mapped = map_gaze_to_camera(
                    face_state,
                    gaze_state,
                    min_confidence=0.5,
                )

                invalidated = resolver.update(
                    mapped.candidate_camera,
                    observable=mapped.observable,
                    timestamp_ms=251,
                )

                self.assertIsNone(invalidated.current_watched_camera)
                self.assertIsNone(invalidated.candidate_camera)


class CameraWatchBoundaryTests(unittest.TestCase):
    def test_config_and_cli_default_to_250_ms(self) -> None:
        self.assertEqual(CameraWatchSettings().confirmation_ms, 250)
        self.assertEqual(_parse_args([]).watch_confirmation_ms, 250)

    def test_non_positive_confirmation_is_rejected(self) -> None:
        for value in (0, -1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    CameraWatchSettings(confirmation_ms=value)
                with self.assertRaises(ValueError):
                    CameraWatchResolver(confirmation_ms=value)
                with redirect_stderr(StringIO()):
                    with self.assertRaises(SystemExit):
                        _parse_args(
                            ["--watch-confirmation-ms", str(value)]
                        )

    def test_debug_overlay_keeps_watched_camera_none_before_confirmation(
        self,
    ) -> None:
        resolver = CameraWatchResolver(confirmation_ms=250)
        resolver.update(CameraId.CAMERA_1, observable=True, timestamp_ms=1000)
        before = resolver.update(
            CameraId.CAMERA_1,
            observable=True,
            timestamp_ms=1249,
        )
        frame = np.zeros((540, 960, 3), dtype=np.uint8)

        with patch("src.ui.debug_overlay.cv2.putText") as put_text:
            draw_debug_overlay(
                frame,
                _face(),
                _gaze(GazeDirection.LEFT),
                fps=30.0,
                settings=FaceTrackerSettings(),
                camera_observation=before,
            )

        rendered_lines = [call.args[1] for call in put_text.call_args_list]
        self.assertIn("Candidate camera: CAMERA_1", rendered_lines)
        self.assertIn("Hold: 249/250 ms (99.6%)", rendered_lines)
        self.assertIn("Currently watching: NONE", rendered_lines)

    def test_game_modules_do_not_import_vision_or_cv_dependencies(self) -> None:
        forbidden_roots = {"cv2", "mediapipe"}
        game_dir = Path(__file__).resolve().parents[1] / "src" / "game"

        for path in game_dir.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            imported_modules = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported_modules.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_modules.append(node.module)

            with self.subTest(path=path.name):
                self.assertFalse(
                    any(
                        module.split(".", 1)[0] in forbidden_roots
                        or module.startswith("src.vision")
                        or module.startswith("src.integration")
                        for module in imported_modules
                    ),
                    imported_modules,
                )


if __name__ == "__main__":
    unittest.main()
