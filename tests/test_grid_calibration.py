from __future__ import annotations

import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import call, patch

import cv2
import numpy as np

from src.main import (
    DEFAULT_GRID_CALIBRATION_FILE,
    GridCalibrationRunResult,
    _calibration_window_mode,
    _parse_args,
    _run_grid_calibration,
    run_phase_4_debug,
)
from src.config.settings import (
    CalibrationSettings,
    CameraSettings,
    CameraWatchSettings,
    FaceTrackerSettings,
    GazeTrackerSettings,
)
from src.ui.calibration_screen import (
    GREEN,
    YELLOW,
    _draw_grid_3x3,
    _draw_target,
    draw_calibration_screen,
)
from src.vision.calibration import (
    CALIBRATION_PROFILE_VERSION,
    GRID_CALIBRATION_PROFILE_SCHEMA,
    GRID_CALIBRATION_PROFILE_VERSION,
    GRID_CALIBRATION_SEQUENCE,
    CalibrationError,
    CalibrationPhase,
    GridCalibrationPoint,
    GridCalibrationProgress,
    GridCalibrationSample,
    GridCalibrationSession,
    build_grid_calibration_profile,
    deserialize_grid_calibration_profile,
    grid_sample_from_states,
    map_grid_gaze_to_normalized,
    serialize_grid_calibration_profile,
    summarize_grid_samples,
)
from src.vision.calibration_store import (
    load_grid_calibration_profile,
    save_grid_calibration_profile,
)
from src.vision.vision_state import (
    FaceStatus,
    FaceTrackingState,
    GazeDirection,
    GazeState,
    HeadPose,
)


def _face(*, detected: bool = True) -> FaceTrackingState:
    return FaceTrackingState(
        status=FaceStatus.DETECTED if detected else FaceStatus.NO_FACE,
        frame_width=1280,
        frame_height=720,
        head_pose=HeadPose(yaw=2.0, pitch=-3.0, solved=True),
    )


def _gaze(
    gaze_x: float | None = 0.5,
    gaze_y: float | None = 0.5,
    *,
    confidence: float = 0.9,
    eyes_open: bool = True,
) -> GazeState:
    return GazeState(
        direction=GazeDirection.CENTER,
        gaze_x=gaze_x,
        gaze_y=gaze_y,
        confidence=confidence,
        left_eye_ratio=0.5,
        right_eye_ratio=0.5,
        face_detected=True,
        eyes_open=eyes_open,
    )


def _samples(x: float, y: float) -> list[GridCalibrationSample]:
    offsets = (-0.004, -0.002, 0.0, 0.002, 0.004)
    return [
        GridCalibrationSample(
            gaze_x=x + offset,
            gaze_y=y - offset,
            confidence=0.9,
            head_yaw=offset * 100.0,
            head_pitch=-offset * 100.0,
        )
        for offset in offsets
    ]


def _grid_samples() -> dict[GridCalibrationPoint, list[GridCalibrationSample]]:
    return {
        point: _samples(
            0.25 + point.normalized_x * 0.50,
            0.30 + point.normalized_y * 0.40,
        )
        for point in GRID_CALIBRATION_SEQUENCE
    }


class GridCalibrationContractsTests(unittest.TestCase):
    def test_grid_points_cover_three_by_three_normalized_positions(self) -> None:
        positions = {
            (point.normalized_x, point.normalized_y)
            for point in GridCalibrationPoint
        }

        self.assertEqual(len(GridCalibrationPoint), 9)
        self.assertEqual(
            positions,
            {
                (0.0, 0.0),
                (0.5, 0.0),
                (1.0, 0.0),
                (0.0, 0.5),
                (0.5, 0.5),
                (1.0, 0.5),
                (0.0, 1.0),
                (0.5, 1.0),
                (1.0, 1.0),
            },
        )
        self.assertIs(GRID_CALIBRATION_SEQUENCE[0], GridCalibrationPoint.CENTER)

    def test_sample_from_current_vision_states_preserves_pose(self) -> None:
        sample = grid_sample_from_states(
            _face(),
            _gaze(0.42, 0.61),
            min_confidence=0.5,
        )

        assert sample is not None
        self.assertEqual(sample.gaze_x, 0.42)
        self.assertEqual(sample.gaze_y, 0.61)
        self.assertEqual(sample.confidence, 0.9)
        self.assertEqual(sample.head_yaw, 2.0)
        self.assertEqual(sample.head_pitch, -3.0)

    def test_sample_from_states_rejects_invalid_current_contracts(self) -> None:
        cases = (
            (_face(detected=False), _gaze()),
            (_face(), _gaze(eyes_open=False)),
            (_face(), _gaze(gaze_x=math.nan)),
            (_face(), _gaze(gaze_y=1.1)),
            (_face(), _gaze(confidence=0.49)),
        )

        for face_state, gaze_state in cases:
            with self.subTest(face=face_state.status, gaze=gaze_state):
                self.assertIsNone(
                    grid_sample_from_states(
                        face_state,
                        gaze_state,
                        min_confidence=0.5,
                    )
                )
        with self.assertRaisesRegex(CalibrationError, "min_confidence"):
            grid_sample_from_states(
                _face(),
                _gaze(),
                min_confidence=math.nan,
            )

    def test_robust_summary_rejects_joint_gaze_outlier(self) -> None:
        samples = _samples(0.25, 0.30)
        samples.append(
            GridCalibrationSample(
                gaze_x=0.95,
                gaze_y=0.95,
                confidence=1.0,
                head_yaw=40.0,
                head_pitch=40.0,
            )
        )

        summary = summarize_grid_samples(
            GridCalibrationPoint.TOP_LEFT,
            samples,
            outlier_mad_multiplier=3.5,
        )

        self.assertEqual(summary.raw_sample_count, 6)
        self.assertEqual(summary.retained_sample_count, 5)
        self.assertEqual(summary.outlier_count, 1)
        self.assertAlmostEqual(summary.gaze_x_center, 0.25)
        self.assertAlmostEqual(summary.gaze_y_center, 0.30)
        self.assertAlmostEqual(summary.head_yaw_center or 0.0, 0.0)


class GridCalibrationSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = CalibrationSettings(
            preparation_duration_ms=10,
            sampling_duration_ms=20,
            min_samples_per_target=3,
            min_confidence=0.5,
            min_horizontal_separation=0.05,
        )

    def test_session_runs_all_nine_points_and_builds_profile(self) -> None:
        session = GridCalibrationSession(
            self.settings,
            mirror=False,
        )
        timestamp_ms = 0

        for expected_target in GRID_CALIBRATION_SEQUENCE:
            self.assertIs(session.current_target, expected_target)
            gaze_x = 0.25 + expected_target.normalized_x * 0.50
            gaze_y = 0.30 + expected_target.normalized_y * 0.40
            progress, timestamp_ms = self._finish_current_target(
                session,
                timestamp_ms,
                gaze_x,
                gaze_y,
            )

        self.assertTrue(progress.complete)
        self.assertEqual(progress.phase, CalibrationPhase.COMPLETE)
        self.assertEqual(progress.total_targets, 9)
        assert session.profile is not None
        self.assertFalse(session.profile.mirror)
        self.assertEqual(session.profile.x_anchors, (0.25, 0.50, 0.75))
        self.assertEqual(session.profile.y_anchors, (0.30, 0.50, 0.70))

    def test_invalid_sample_pauses_preparation_and_sampling_time(self) -> None:
        session = GridCalibrationSession(self.settings)

        session.update(_face(), _gaze(), 0)
        paused = session.update(_face(), _gaze(eyes_open=False), 10)
        preparing = session.update(_face(), _gaze(), 20)
        sampling = session.update(_face(), _gaze(), 30)

        self.assertFalse(paused.sample_valid)
        self.assertEqual(paused.phase_progress, 0.0)
        self.assertEqual(preparing.phase, CalibrationPhase.PREPARING)
        self.assertEqual(sampling.phase, CalibrationPhase.SAMPLING)

    def test_sampling_accumulates_only_after_ready_to_sample_gate(self) -> None:
        session = GridCalibrationSession(self.settings)
        gaze = _gaze()

        session.update(_face(), gaze, 0)
        entered_sampling = session.update(_face(), gaze, 10)
        stabilizing = session.update(_face(), gaze, 11)
        ready = session.update(_face(), gaze, 21)
        paused = session.update(_face(), _gaze(eyes_open=False), 22)
        reacquiring = session.update(_face(), gaze, 23)
        ready_again = session.update(_face(), gaze, 24)

        self.assertEqual(entered_sampling.phase, CalibrationPhase.SAMPLING)
        self.assertFalse(entered_sampling.ready_to_sample)
        self.assertEqual(entered_sampling.accepted_samples, 0)
        self.assertFalse(stabilizing.ready_to_sample)
        self.assertFalse(stabilizing.paused)
        self.assertEqual(stabilizing.accepted_samples, 0)
        self.assertTrue(ready.ready_to_sample)
        self.assertEqual(ready.accepted_samples, 1)
        self.assertTrue(paused.paused)
        self.assertFalse(paused.ready_to_sample)
        self.assertEqual(paused.accepted_samples, 1)
        self.assertFalse(reacquiring.ready_to_sample)
        self.assertEqual(reacquiring.accepted_samples, 1)
        self.assertTrue(ready_again.ready_to_sample)
        self.assertEqual(ready_again.accepted_samples, 2)

    def test_failed_axis_order_retains_results_and_restart_clears_them(self) -> None:
        session = GridCalibrationSession(self.settings)
        timestamp_ms = 0

        for target in GRID_CALIBRATION_SEQUENCE:
            progress, timestamp_ms = self._finish_current_target(
                session,
                timestamp_ms,
                0.25 + target.normalized_x * 0.50,
                0.50,
            )

        self.assertTrue(progress.failed)
        self.assertIn("vertical anchors", progress.error or "")
        self.assertEqual(len(progress.point_results or {}), 9)

        session.restart()

        self.assertIs(session.current_target, GridCalibrationPoint.CENTER)
        self.assertEqual(session.point_results, {})
        self.assertIsNone(session.profile)

    def test_timestamp_contract_is_strict(self) -> None:
        session = GridCalibrationSession(self.settings)
        session.update(_face(), _gaze(), 10)

        with self.assertRaisesRegex(ValueError, "monotonic"):
            session.update(_face(), _gaze(), 9)
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            GridCalibrationSession(self.settings).update(
                _face(),
                _gaze(),
                -1,
            )

    def _finish_current_target(
        self,
        session: GridCalibrationSession,
        timestamp_ms: int,
        gaze_x: float,
        gaze_y: float,
    ) -> tuple[GridCalibrationProgress, int]:
        gaze = _gaze(gaze_x, gaze_y)
        session.update(_face(), gaze, timestamp_ms)
        timestamp_ms += 10
        session.update(_face(), gaze, timestamp_ms)
        timestamp_ms += 1
        session.update(_face(), gaze, timestamp_ms)
        timestamp_ms += 10
        session.update(_face(), gaze, timestamp_ms)
        timestamp_ms += 10
        progress = session.update(_face(), gaze, timestamp_ms)
        timestamp_ms += 1
        if not progress.complete and not progress.failed:
            progress = session.update(_face(), gaze, timestamp_ms)
            timestamp_ms += 1
        return progress, timestamp_ms


class GridCalibrationIntegrationTests(unittest.TestCase):
    def test_cli_runs_grid_mode_with_separate_default_file(self) -> None:
        args = _parse_args(["--calibrate-grid-3x3", "--fullscreen"])

        self.assertTrue(args.calibrate_grid_3x3)
        self.assertTrue(args.fullscreen)
        self.assertEqual(
            args.grid_calibration_file,
            DEFAULT_GRID_CALIBRATION_FILE,
        )
        self.assertEqual(
            args.grid_calibration_file.name,
            "gaze_calibration_3x3.json",
        )
        self.assertNotEqual(args.grid_calibration_file, args.calibration_file)
        self.assertFalse(_parse_args([]).fullscreen)

    def test_fullscreen_window_mode_sets_and_restores_property(self) -> None:
        with (
            patch("src.main.cv2.namedWindow") as named_window,
            patch("src.main.cv2.setWindowProperty") as set_property,
        ):
            with self.assertRaisesRegex(RuntimeError, "primary"):
                with _calibration_window_mode("calibration", fullscreen=True):
                    raise RuntimeError("primary")

        named_window.assert_called_once_with(
            "calibration",
            cv2.WINDOW_NORMAL,
        )
        self.assertEqual(
            set_property.call_args_list,
            [
                call(
                    "calibration",
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN,
                ),
                call(
                    "calibration",
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_NORMAL,
                ),
            ],
        )

    def test_normal_window_mode_does_not_touch_window_properties(self) -> None:
        with (
            patch("src.main.cv2.namedWindow") as named_window,
            patch("src.main.cv2.setWindowProperty") as set_property,
        ):
            with _calibration_window_mode("calibration", fullscreen=False):
                pass

        named_window.assert_not_called()
        set_property.assert_not_called()

    def test_existing_grid_ui_accepts_every_real_session_target(self) -> None:
        frame = np.zeros((500, 800, 3), dtype=np.uint8)

        for index, point in enumerate(GRID_CALIBRATION_SEQUENCE):
            progress = GridCalibrationProgress(
                phase=CalibrationPhase.PREPARING,
                target=point,
                target_index=index,
                total_targets=9,
                phase_progress=0.5,
                accepted_samples=0,
                minimum_samples=3,
                sample_valid=True,
                confidence=0.9,
                message="Hold",
            )
            rendered = draw_calibration_screen(
                frame,
                progress,
                _gaze(),
                show_grid_3x3=True,
            )
            self.assertEqual(rendered.shape, frame.shape)

    def test_grid_target_is_green_only_when_backend_gate_is_ready(self) -> None:
        frame = np.zeros((500, 800, 3), dtype=np.uint8)
        grid_points = (
            ((100, 100), (400, 100), (700, 100)),
            ((100, 250), (400, 250), (700, 250)),
            ((100, 400), (400, 400), (700, 400)),
        )

        def progress(ready_to_sample: bool) -> GridCalibrationProgress:
            return GridCalibrationProgress(
                phase=CalibrationPhase.SAMPLING,
                target=GridCalibrationPoint.CENTER,
                target_index=0,
                total_targets=9,
                phase_progress=0.2,
                accepted_samples=0,
                minimum_samples=3,
                sample_valid=True,
                confidence=0.9,
                message="gate",
                ready_to_sample=ready_to_sample,
            )

        with patch("src.ui.calibration_screen.cv2.circle") as circle:
            _draw_target(
                frame,
                progress(False),
                grid_points=grid_points,
            )
        self.assertEqual(circle.call_args_list[0].args[3], YELLOW)

        with patch("src.ui.calibration_screen.cv2.circle") as circle:
            _draw_target(
                frame,
                progress(True),
                grid_points=grid_points,
            )
        self.assertEqual(circle.call_args_list[0].args[3], GREEN)

    def test_grid_is_centered_on_preview_coordinates(self) -> None:
        frame = np.zeros((500, 800, 3), dtype=np.uint8)

        points = _draw_grid_3x3(frame)

        self.assertEqual(points[1][1], (400, 250))
        self.assertEqual(points[0][0][0] + points[0][2][0], 800)
        self.assertEqual(points[0][0][1] + points[2][0][1], 500)
        self.assertEqual(points[0][0][1], 40)
        self.assertEqual(points[2][0][1], 460)
        self.assertGreater(
            points[2][0][1] - points[0][0][1],
            int(frame.shape[0] * 0.80),
        )

    def test_grid_vertical_targets_stay_inside_short_and_tall_frames(
        self,
    ) -> None:
        for height in (80, 240, 500, 1080):
            with self.subTest(height=height):
                frame = np.zeros((height, 800, 3), dtype=np.uint8)

                points = _draw_grid_3x3(frame)
                ys = [point[1] for row in points for point in row]

                self.assertGreaterEqual(min(ys), 0)
                self.assertLess(max(ys), height)
                self.assertLess(ys[0], ys[-1])

    def test_main_grid_loop_returns_profile_from_real_session_contract(
        self,
    ) -> None:
        profile = build_grid_calibration_profile(
            _grid_samples(),
            min_axis_separation=0.05,
            min_retained_samples=5,
        )

        class _Session:
            current_target = GridCalibrationPoint.CENTER

            def __init__(self, *_: object, **__: object) -> None:
                self.profile = profile

            def update(
                self,
                *_: object,
            ) -> GridCalibrationProgress:
                return GridCalibrationProgress(
                    phase=CalibrationPhase.COMPLETE,
                    target=None,
                    target_index=8,
                    total_targets=9,
                    phase_progress=1.0,
                    accepted_samples=5,
                    minimum_samples=5,
                    sample_valid=True,
                    confidence=0.9,
                    message="complete",
                )

        class _Camera:
            def read(self) -> np.ndarray:
                return np.zeros((500, 800, 3), dtype=np.uint8)

        class _FaceTracker:
            def process(self, *_: object) -> FaceTrackingState:
                return _face()

        class _GazeTracker:
            def __init__(self, *_: object) -> None:
                pass

            def process(self, *_: object) -> GazeState:
                return _gaze()

            def reset(self) -> None:
                pass

        with (
            patch("src.main.GridCalibrationSession", _Session),
            patch("src.main.GazeTracker", _GazeTracker),
            patch(
                "src.main.draw_calibration_screen",
                return_value=np.zeros((500, 800, 3), dtype=np.uint8),
            ),
            patch("src.main.cv2.imshow"),
            patch("src.main.cv2.waitKey", return_value=-1),
        ):
            result = _run_grid_calibration(
                _Camera(),  # type: ignore[arg-type]
                _FaceTracker(),  # type: ignore[arg-type]
                object(),  # type: ignore[arg-type]
                CalibrationSettings(),
                mirror=True,
                window_name="test",
            )

        self.assertEqual(
            result,
            GridCalibrationRunResult(profile=profile),
        )

    def test_grid_cli_orchestration_runs_and_saves_separate_profile(
        self,
    ) -> None:
        profile = build_grid_calibration_profile(
            _grid_samples(),
            min_axis_separation=0.05,
            min_retained_samples=5,
        )

        class _Resource:
            def __init__(self, *_: object, **__: object) -> None:
                pass

            def __enter__(self) -> _Resource:
                return self

            def __exit__(self, *_: object) -> None:
                pass

        grid_path = Path("/tmp/gaze_calibration_3x3.json")
        with (
            patch("src.main.CameraCapture", _Resource),
            patch("src.main.MediaPipeFaceTracker", _Resource),
            patch("src.main._load_existing_profile", return_value=None),
            patch(
                "src.main._run_grid_calibration",
                return_value=GridCalibrationRunResult(profile=profile),
            ) as run_grid,
            patch("src.main.save_grid_calibration_profile") as save_grid,
            patch("src.main._run_calibration") as run_legacy,
            patch("src.main._run_debug"),
            patch("builtins.print"),
        ):
            run_phase_4_debug(
                CameraSettings(),
                FaceTrackerSettings(),
                GazeTrackerSettings(),
                CalibrationSettings(),
                CameraWatchSettings(),
                calibration_file=Path("/tmp/gaze_calibration.json"),
                grid_calibration_file=grid_path,
                recalibrate=False,
                skip_calibration=False,
                auto_download_model=False,
                calibration_grid_3x3=True,
                calibration_fullscreen=True,
            )

        run_grid.assert_called_once()
        self.assertTrue(run_grid.call_args.kwargs["fullscreen"])
        save_grid.assert_called_once_with(profile, grid_path)
        run_legacy.assert_not_called()


class GridCalibrationProfileTests(unittest.TestCase):
    def test_profile_builds_robust_axis_anchors(self) -> None:
        profile = build_grid_calibration_profile(
            _grid_samples(),
            min_axis_separation=0.05,
            min_retained_samples=5,
            created_at_utc="2026-07-28T00:00:00+00:00",
        )

        self.assertEqual(profile.schema, GRID_CALIBRATION_PROFILE_SCHEMA)
        self.assertEqual(profile.version, GRID_CALIBRATION_PROFILE_VERSION)
        self.assertEqual(profile.x_anchors, (0.25, 0.50, 0.75))
        self.assertEqual(profile.y_anchors, (0.30, 0.50, 0.70))
        self.assertEqual(len(profile.points), 9)

    def test_profile_requires_complete_separated_grid(self) -> None:
        incomplete = _grid_samples()
        del incomplete[GridCalibrationPoint.BOTTOM_RIGHT]
        with self.assertRaisesRegex(CalibrationError, "missing grid points"):
            build_grid_calibration_profile(
                incomplete,
                min_axis_separation=0.05,
                min_retained_samples=5,
            )

        vertically_flat = _grid_samples()
        for point in GridCalibrationPoint:
            vertically_flat[point] = _samples(
                0.25 + point.normalized_x * 0.50,
                0.50,
            )
        with self.assertRaisesRegex(CalibrationError, "vertical anchors"):
            build_grid_calibration_profile(
                vertically_flat,
                min_axis_separation=0.05,
                min_retained_samples=5,
            )

    def test_profile_json_round_trip_is_strict_and_does_not_change_v2(self) -> None:
        profile = build_grid_calibration_profile(
            _grid_samples(),
            min_axis_separation=0.05,
            min_retained_samples=5,
            mirror=False,
            created_at_utc="2026-07-28T00:00:00+00:00",
        )

        payload = serialize_grid_calibration_profile(profile)
        restored = deserialize_grid_calibration_profile(payload)

        self.assertEqual(restored, profile)
        self.assertFalse(restored.mirror)
        self.assertEqual(json.loads(payload)["schema"], "gaze_calibration_3x3")
        self.assertEqual(CALIBRATION_PROFILE_VERSION, 2)

    def test_profile_json_rejects_wrong_schema_version_and_non_finite_data(
        self,
    ) -> None:
        profile = build_grid_calibration_profile(
            _grid_samples(),
            min_axis_separation=0.05,
            min_retained_samples=5,
        )
        data = json.loads(serialize_grid_calibration_profile(profile))

        mutations = (
            ("schema", "other"),
            ("version", 2),
            ("version", 1.0),
        )
        for key, value in mutations:
            with self.subTest(key=key):
                invalid = dict(data)
                invalid[key] = value
                with self.assertRaises(CalibrationError):
                    deserialize_grid_calibration_profile(json.dumps(invalid))

        invalid = json.loads(serialize_grid_calibration_profile(profile))
        invalid["points"]["CENTER"]["gaze_x_center"] = float("nan")
        with self.assertRaises(CalibrationError):
            deserialize_grid_calibration_profile(
                json.dumps(invalid, allow_nan=True)
            )

        invalid = json.loads(serialize_grid_calibration_profile(profile))
        invalid["points"]["EXTRA"] = invalid["points"]["CENTER"]
        with self.assertRaisesRegex(CalibrationError, "exactly the nine"):
            deserialize_grid_calibration_profile(json.dumps(invalid))

    def test_profile_validation_detects_tampered_derived_anchors(self) -> None:
        profile = build_grid_calibration_profile(
            _grid_samples(),
            min_axis_separation=0.05,
            min_retained_samples=5,
        )

        with self.assertRaisesRegex(CalibrationError, "stored x_anchors"):
            serialize_grid_calibration_profile(
                replace(profile, x_anchors=(0.20, 0.50, 0.75))
            )

    def test_separate_profile_file_round_trip_is_atomic(self) -> None:
        profile = build_grid_calibration_profile(
            _grid_samples(),
            min_axis_separation=0.05,
            min_retained_samples=5,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "user_data" / "gaze_calibration_3x3.json"

            save_grid_calibration_profile(profile, path)
            restored = load_grid_calibration_profile(path)

            self.assertEqual(restored, profile)
            self.assertEqual(list(path.parent.glob("*.tmp")), [])

    def test_invalid_grid_profile_does_not_replace_existing_file(self) -> None:
        profile = build_grid_calibration_profile(
            _grid_samples(),
            min_axis_separation=0.05,
            min_retained_samples=5,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gaze_calibration_3x3.json"
            save_grid_calibration_profile(profile, path)
            original = path.read_bytes()

            with self.assertRaises(CalibrationError):
                save_grid_calibration_profile(
                    replace(profile, x_anchors=(0.10, 0.50, 0.75)),
                    path,
                )

            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(
                list(path.parent.glob(f".{path.name}.*.tmp")),
                [],
            )


class GridCalibrationMappingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = build_grid_calibration_profile(
            _grid_samples(),
            min_axis_separation=0.05,
            min_retained_samples=5,
            mirror=True,
        )

    def test_maps_raw_anchors_to_normalized_grid_coordinates(self) -> None:
        cases = (
            ((0.25, 0.30), (0.0, 0.0)),
            ((0.50, 0.50), (0.5, 0.5)),
            ((0.75, 0.70), (1.0, 1.0)),
            ((0.375, 0.40), (0.25, 0.25)),
            ((0.625, 0.60), (0.75, 0.75)),
        )

        for raw, expected in cases:
            with self.subTest(raw=raw):
                mapped = map_grid_gaze_to_normalized(
                    self.profile,
                    raw[0],
                    raw[1],
                    input_mirrored=True,
                )
                self.assertAlmostEqual(mapped.x, expected[0])
                self.assertAlmostEqual(mapped.y, expected[1])

    def test_mapping_clamps_valid_raw_values_outside_calibrated_range(self) -> None:
        mapped = map_grid_gaze_to_normalized(
            self.profile,
            0.0,
            1.0,
        )

        self.assertEqual(mapped.x, 0.0)
        self.assertEqual(mapped.y, 1.0)

    def test_mapping_rejects_invalid_values_and_mirror_mismatch(self) -> None:
        for gaze_x, gaze_y in (
            (-0.1, 0.5),
            (0.5, 1.1),
            (math.nan, 0.5),
        ):
            with self.subTest(gaze_x=gaze_x, gaze_y=gaze_y):
                with self.assertRaises(CalibrationError):
                    map_grid_gaze_to_normalized(
                        self.profile,
                        gaze_x,
                        gaze_y,
                    )

        with self.assertRaisesRegex(CalibrationError, "mirror"):
            map_grid_gaze_to_normalized(
                self.profile,
                0.5,
                0.5,
                input_mirrored=False,
            )


class GridCalibrationCompatibilityTests(unittest.TestCase):
    def test_existing_settings_contract_remains_usable(self) -> None:
        settings = CalibrationSettings()

        self.assertEqual(settings.min_samples_per_target, 20)
        self.assertEqual(settings.min_horizontal_separation, 0.05)
        self.assertEqual(CALIBRATION_PROFILE_VERSION, 2)


if __name__ == "__main__":
    unittest.main()
