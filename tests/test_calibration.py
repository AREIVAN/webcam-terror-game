from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.main import (
    _load_existing_profile,
    _parse_args,
    _reset_gaze_on_target_change,
    _restart_calibration,
)
from src.config.settings import (
    DEFAULT_GAZE_CALIBRATION_FILE,
    CalibrationSettings,
    GazeTrackerSettings,
)
from src.ui.calibration_screen import draw_calibration_screen
from src.vision.calibration import (
    CALIBRATION_PROFILE_VERSION,
    CALIBRATION_SEQUENCE,
    HORIZONTAL_CALIBRATION_SEQUENCE,
    LEGACY_CALIBRATION_PROFILE_VERSION,
    CalibrationError,
    CalibrationPhase,
    CalibrationProfile,
    CalibrationSession,
    CalibrationTarget,
    TargetCalibration,
    VerticalQualityStatus,
    apply_profile_to_gaze_settings,
    build_calibration_profile,
    derive_vertical_gaze_thresholds,
    evaluate_vertical_quality,
)
from src.vision.calibration_store import (
    load_calibration_profile,
    save_calibration_profile,
)
from src.vision.gaze_tracker import GazeTracker
from src.vision.vision_state import (
    FaceStatus,
    FaceTrackingState,
    GazeDirection,
    GazeState,
    HeadPose,
)
from tests.test_gaze_tracker import _face_state


def _face(*, detected: bool = True) -> FaceTrackingState:
    return FaceTrackingState(
        status=FaceStatus.DETECTED if detected else FaceStatus.NO_FACE,
        frame_width=1000,
        frame_height=1000,
        head_pose=HeadPose(yaw=2.0, pitch=-3.0, solved=True),
    )


def _gaze(
    gaze_x: float = 0.5,
    gaze_y: float = 0.5,
    *,
    face_detected: bool = True,
    eyes_open: bool = True,
    confidence: float = 0.9,
) -> GazeState:
    return GazeState(
        gaze_x=gaze_x,
        gaze_y=gaze_y,
        confidence=confidence,
        left_eye_ratio=gaze_x,
        right_eye_ratio=gaze_x,
        face_detected=face_detected,
        eyes_open=eyes_open,
    )


def _session_settings() -> CalibrationSettings:
    return CalibrationSettings(
        preparation_duration_ms=100,
        sampling_duration_ms=200,
        min_samples_per_target=2,
        min_confidence=0.5,
        min_horizontal_separation=0.05,
    )


def _target_calibration(
    target: CalibrationTarget,
    gaze_x: float,
    gaze_y: float = 0.5,
) -> TargetCalibration:
    return TargetCalibration(
        target=target,
        sample_count=10,
        gaze_x_mean=gaze_x,
        gaze_x_stddev=0.01,
        gaze_y_mean=gaze_y,
        gaze_y_stddev=0.02,
        head_yaw_mean=1.0,
        head_pitch_mean=-2.0,
    )


def _target_results(
    *,
    left: float = 0.30,
    center: float = 0.50,
    right: float = 0.70,
    up_y: float = 0.30,
    center_y: float = 0.50,
    down_y: float = 0.70,
) -> dict[CalibrationTarget, TargetCalibration]:
    return {
        CalibrationTarget.CENTER: _target_calibration(
            CalibrationTarget.CENTER, center, center_y
        ),
        CalibrationTarget.LEFT: _target_calibration(CalibrationTarget.LEFT, left),
        CalibrationTarget.RIGHT: _target_calibration(
            CalibrationTarget.RIGHT, right
        ),
        CalibrationTarget.UP: _target_calibration(
            CalibrationTarget.UP, center, up_y
        ),
        CalibrationTarget.DOWN: _target_calibration(
            CalibrationTarget.DOWN, center, down_y
        ),
    }


def _complete_session(
    values: dict[CalibrationTarget, tuple[float, float]] | None = None,
    *,
    mirror: bool = True,
) -> CalibrationSession:
    target_values = values or {
        CalibrationTarget.CENTER: (0.50, 0.50),
        CalibrationTarget.LEFT: (0.30, 0.50),
        CalibrationTarget.RIGHT: (0.70, 0.50),
        CalibrationTarget.UP: (0.50, 0.30),
        CalibrationTarget.DOWN: (0.50, 0.70),
    }
    session = CalibrationSession(_session_settings(), mirror=mirror)
    timestamp_ms = 0

    for target in CALIBRATION_SEQUENCE:
        gaze_x, gaze_y = target_values[target]
        state = _gaze(gaze_x, gaze_y)
        session.update(_face(), state, timestamp_ms)
        timestamp_ms += 100
        session.update(_face(), state, timestamp_ms)
        timestamp_ms += 100
        session.update(_face(), state, timestamp_ms)
        timestamp_ms += 100
        session.update(_face(), state, timestamp_ms)
        timestamp_ms += 100
        session.update(_face(), state, timestamp_ms)
        timestamp_ms += 100

    return session


class CalibrationSessionTests(unittest.TestCase):
    def test_horizontal_sequence_is_three_points_and_has_strict_gate(self) -> None:
        session = CalibrationSession(
            _session_settings(),
            sequence=HORIZONTAL_CALIBRATION_SEQUENCE,
        )
        timestamp_ms = 0
        for target, gaze_x in (
            (CalibrationTarget.CENTER, 0.50),
            (CalibrationTarget.LEFT, 0.30),
            (CalibrationTarget.RIGHT, 0.70),
        ):
            self.assertIs(session.current_target, target)
            for _ in range(5):
                progress = session.update(
                    _face(),
                    _gaze(gaze_x),
                    timestamp_ms,
                )
                timestamp_ms += 100
            self.assertIn(progress.phase, (CalibrationPhase.PREPARING, CalibrationPhase.SAMPLING, CalibrationPhase.COMPLETE))

        self.assertTrue(progress.complete)
        self.assertEqual(progress.total_targets, 3)
        self.assertIsNotNone(session.profile)
        assert session.profile is not None
        self.assertEqual(
            set(session.profile.targets),
            set(HORIZONTAL_CALIBRATION_SEQUENCE),
        )

    def test_horizontal_failure_can_retry_only_the_conflicting_point(self) -> None:
        session = CalibrationSession(
            _session_settings(),
            sequence=HORIZONTAL_CALIBRATION_SEQUENCE,
        )
        timestamp_ms = 0
        values = {
            CalibrationTarget.CENTER: 0.50,
            CalibrationTarget.LEFT: 0.48,
            CalibrationTarget.RIGHT: 0.70,
        }
        for target in HORIZONTAL_CALIBRATION_SEQUENCE:
            for _ in range(5):
                progress = session.update(
                    _face(),
                    _gaze(values[target]),
                    timestamp_ms,
                )
                timestamp_ms += 100

        self.assertTrue(progress.failed)
        self.assertTrue(session.can_retry_failed_target)
        self.assertEqual(
            session.retry_failed_target(),
            CalibrationTarget.LEFT,
        )
        self.assertEqual(session.current_target, CalibrationTarget.LEFT)
        self.assertIsNone(session.diagnostics.horizontal_means)

    def test_state_machine_uses_injected_timestamps(self) -> None:
        session = CalibrationSession(_session_settings())
        gaze = _gaze()

        initial = session.update(_face(), gaze, 0)
        sampling = session.update(_face(), gaze, 100)
        session.update(_face(), gaze, 200)
        session.update(_face(), gaze, 300)
        next_target = session.update(_face(), gaze, 400)

        self.assertEqual(initial.phase, CalibrationPhase.PREPARING)
        self.assertEqual(sampling.phase, CalibrationPhase.SAMPLING)
        self.assertEqual(next_target.phase, CalibrationPhase.PREPARING)
        self.assertEqual(next_target.target, CalibrationTarget.LEFT)

    def test_invalid_samples_pause_time_and_are_not_counted(self) -> None:
        session = CalibrationSession(_session_settings())
        valid = _gaze()

        session.update(_face(), valid, 0)
        session.update(_face(), valid, 100)
        paused = session.update(_face(detected=False), _gaze(), 200)
        resumed = session.update(_face(), valid, 1200)

        self.assertFalse(paused.sample_valid)
        self.assertEqual(paused.phase_progress, 0.0)
        self.assertEqual(paused.accepted_samples, 0)
        self.assertTrue(resumed.sample_valid)
        self.assertEqual(resumed.phase_progress, 0.0)
        self.assertEqual(resumed.accepted_samples, 1)

    def test_calibration_screen_renders_abstract_progress(self) -> None:
        session = CalibrationSession(_session_settings())
        gaze = _gaze()
        progress = session.update(_face(), gaze, 0)
        frame = np.zeros((540, 960, 3), dtype=np.uint8)

        rendered = draw_calibration_screen(frame, progress, gaze)

        self.assertEqual(rendered.shape, frame.shape)
        self.assertGreater(np.count_nonzero(rendered), 0)

    def test_rejects_closed_low_confidence_and_missing_gaze(self) -> None:
        invalid_states = (
            _gaze(eyes_open=False),
            _gaze(confidence=0.49),
            GazeState(face_detected=True, eyes_open=True, confidence=0.9),
        )

        for gaze in invalid_states:
            with self.subTest(gaze=gaze):
                progress = CalibrationSession(_session_settings()).update(
                    _face(), gaze, 0
                )
                self.assertFalse(progress.sample_valid)
                self.assertIn("Paused", progress.message)

    def test_rejects_out_of_contract_values_without_advancing_sampling(
        self,
    ) -> None:
        invalid_states = (
            replace(_gaze(), gaze_x=1.2),
            replace(_gaze(), gaze_y=-0.1),
            replace(_gaze(), confidence=float("nan")),
            replace(_gaze(), confidence=1.2),
            replace(_gaze(), left_eye_ratio=1.1),
            replace(_gaze(), right_eye_ratio=-0.1),
        )

        for gaze in invalid_states:
            with self.subTest(gaze=gaze):
                session = CalibrationSession(_session_settings())
                session.update(_face(), _gaze(), 0)
                session.update(_face(), _gaze(), 100)

                progress = session.update(_face(), gaze, 200)

                self.assertFalse(progress.sample_valid)
                self.assertEqual(progress.phase, CalibrationPhase.SAMPLING)
                self.assertEqual(progress.phase_progress, 0.0)
                self.assertEqual(progress.accepted_samples, 0)

    def test_complete_profile_contains_stats_thresholds_and_vertical_targets(
        self,
    ) -> None:
        session = _complete_session()

        self.assertIsNotNone(session.profile)
        profile = session.profile
        assert profile is not None
        self.assertAlmostEqual(profile.left_threshold, 0.40)
        self.assertAlmostEqual(profile.right_threshold, 0.60)
        self.assertAlmostEqual(
            profile.targets[CalibrationTarget.UP].gaze_y_mean, 0.30
        )
        self.assertAlmostEqual(
            profile.targets[CalibrationTarget.DOWN].gaze_y_mean, 0.70
        )
        self.assertEqual(
            profile.targets[CalibrationTarget.CENTER].sample_count, 3
        )
        self.assertAlmostEqual(
            profile.targets[CalibrationTarget.CENTER].head_yaw_mean or 0.0,
            2.0,
        )
        self.assertTrue(profile.mirror)

    def test_session_records_unmirrored_calibration(self) -> None:
        session = _complete_session(mirror=False)

        assert session.profile is not None
        self.assertFalse(session.profile.mirror)

    def test_invalid_final_order_enters_failed_state_and_can_restart(self) -> None:
        session = _complete_session(
            {
                CalibrationTarget.CENTER: (0.50, 0.50),
                CalibrationTarget.LEFT: (0.70, 0.50),
                CalibrationTarget.RIGHT: (0.30, 0.50),
                CalibrationTarget.UP: (0.50, 0.30),
                CalibrationTarget.DOWN: (0.50, 0.70),
            }
        )
        failed = session.update(_face(), _gaze(), 3000)

        self.assertTrue(failed.failed)
        self.assertIn("LEFT < CENTER < RIGHT", failed.error or "")
        assert failed.diagnostics is not None
        target_results = failed.diagnostics.target_results
        self.assertEqual(
            failed.diagnostics.horizontal_means,
            (
                target_results[CalibrationTarget.LEFT].gaze_x_mean,
                target_results[CalibrationTarget.CENTER].gaze_x_mean,
                target_results[CalibrationTarget.RIGHT].gaze_x_mean,
            ),
        )
        assert failed.diagnostics.horizontal_separations is not None
        self.assertAlmostEqual(failed.diagnostics.horizontal_means[0], 0.70)
        self.assertAlmostEqual(
            failed.diagnostics.horizontal_separations[0],
            -0.20,
        )
        self.assertAlmostEqual(
            failed.diagnostics.horizontal_separations[1],
            -0.20,
        )
        session.restart()
        restarted = session.update(_face(), _gaze(), 0)
        self.assertEqual(restarted.phase, CalibrationPhase.PREPARING)

    def test_failed_screen_includes_means_and_separations(self) -> None:
        session = _complete_session(
            {
                CalibrationTarget.CENTER: (0.50, 0.50),
                CalibrationTarget.LEFT: (0.70, 0.50),
                CalibrationTarget.RIGHT: (0.30, 0.50),
                CalibrationTarget.UP: (0.50, 0.30),
                CalibrationTarget.DOWN: (0.50, 0.70),
            }
        )
        failed = session.update(_face(), _gaze(), 3000)
        frame = np.zeros((540, 960, 3), dtype=np.uint8)

        with patch("src.ui.calibration_screen.cv2.putText") as put_text:
            draw_calibration_screen(frame, failed, _gaze())

        rendered_lines = [call.args[1] for call in put_text.call_args_list]
        self.assertIn(
            "Horizontal means L/C/R: 0.700000 / 0.500000 / 0.300000",
            rendered_lines,
        )
        self.assertIn(
            "Horizontal gaps L-C/C-R: -0.200000 / -0.200000",
            rendered_lines,
        )


class CalibrationProfileTests(unittest.TestCase):
    def test_thresholds_are_horizontal_midpoints(self) -> None:
        profile = build_calibration_profile(
            _target_results(),
            min_horizontal_separation=0.05,
            created_at_utc="2026-01-01T00:00:00+00:00",
        )

        self.assertAlmostEqual(profile.left_threshold, 0.40)
        self.assertAlmostEqual(profile.right_threshold, 0.60)

    def test_invalid_order_and_minimum_separation_are_rejected(self) -> None:
        cases = (
            _target_results(left=0.60, center=0.50, right=0.70),
            _target_results(left=0.47, center=0.50, right=0.70),
        )

        for targets in cases:
            with self.subTest(targets=targets):
                with self.assertRaises(CalibrationError):
                    build_calibration_profile(
                        targets,
                        min_horizontal_separation=0.05,
                    )

    def test_vertical_quality_reports_usable_top_to_bottom_signal(self) -> None:
        report = evaluate_vertical_quality(
            _target_results(up_y=0.30, center_y=0.50, down_y=0.70),
            min_separation=0.05,
        )

        self.assertEqual(report.status, VerticalQualityStatus.READY)
        self.assertAlmostEqual(report.up_center_separation, 0.20)
        self.assertAlmostEqual(report.center_down_separation, 0.20)

    def test_vertical_quality_marks_real_incoherent_signal_not_ready(self) -> None:
        report = evaluate_vertical_quality(
            _target_results(
                up_y=0.3834512858,
                center_y=0.3858863249,
                down_y=0.3688980739,
            ),
            min_separation=0.05,
        )

        self.assertEqual(report.status, VerticalQualityStatus.NOT_READY)
        self.assertAlmostEqual(
            report.up_center_separation,
            0.0024350391,
            places=9,
        )
        self.assertAlmostEqual(
            report.center_down_separation,
            -0.0169882510,
            places=9,
        )
        self.assertIn("UP < CENTER < DOWN", report.message)

    def test_vertical_thresholds_are_midpoints_for_ready_profile(self) -> None:
        profile = build_calibration_profile(
            _target_results(up_y=0.30, center_y=0.50, down_y=0.70),
            min_horizontal_separation=0.05,
        )

        thresholds = derive_vertical_gaze_thresholds(profile)

        self.assertTrue(thresholds.ready)
        self.assertEqual(
            thresholds.quality.status,
            VerticalQualityStatus.READY,
        )
        self.assertAlmostEqual(thresholds.top_threshold or 0.0, 0.40)
        self.assertAlmostEqual(thresholds.bottom_threshold or 0.0, 0.60)

    def test_vertical_thresholds_are_absent_when_quality_is_not_ready(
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

        thresholds = derive_vertical_gaze_thresholds(profile)

        self.assertFalse(thresholds.ready)
        self.assertEqual(
            thresholds.quality.status,
            VerticalQualityStatus.NOT_READY,
        )
        self.assertIsNone(thresholds.top_threshold)
        self.assertIsNone(thresholds.bottom_threshold)

    def test_profile_round_trip_is_versioned_and_atomic(self) -> None:
        profile = build_calibration_profile(
            _target_results(),
            min_horizontal_separation=0.05,
            created_at_utc="2026-01-01T00:00:00+00:00",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "user_data" / "gaze_calibration.json"

            save_calibration_profile(profile, path)
            loaded = load_calibration_profile(path)

            self.assertEqual(loaded, profile)
            stored = json.loads(path.read_text())
            self.assertEqual(stored["version"], 2)
            self.assertTrue(stored["mirror"])
            self.assertEqual(list(path.parent.glob("*.tmp")), [])

    def test_horizontal_profile_round_trip_does_not_require_vertical_targets(self) -> None:
        targets = _target_results()
        targets.pop(CalibrationTarget.UP)
        targets.pop(CalibrationTarget.DOWN)
        profile = build_calibration_profile(
            targets,
            min_horizontal_separation=0.05,
            created_at_utc="2026-01-01T00:00:00+00:00",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "horizontal.json"
            save_calibration_profile(profile, path)
            loaded = load_calibration_profile(path)

        self.assertEqual(loaded, profile)

    def test_mirror_true_and_false_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for mirror in (True, False):
                with self.subTest(mirror=mirror):
                    profile = build_calibration_profile(
                        _target_results(),
                        min_horizontal_separation=0.05,
                        mirror=mirror,
                    )
                    path = Path(directory) / f"profile-{mirror}.json"

                    save_calibration_profile(profile, path)
                    loaded = load_calibration_profile(path)

                    assert loaded is not None
                    self.assertEqual(loaded.version, CALIBRATION_PROFILE_VERSION)
                    self.assertIs(loaded.mirror, mirror)
                    self.assertIs(json.loads(path.read_text())["mirror"], mirror)

    def test_legacy_v1_is_read_only_migrated_as_mirror_true(self) -> None:
        profile = build_calibration_profile(
            _target_results(),
            min_horizontal_separation=0.05,
            mirror=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.json"
            save_calibration_profile(profile, path)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["version"] = LEGACY_CALIBRATION_PROFILE_VERSION
            del data["mirror"]
            path.write_text(
                json.dumps(data, sort_keys=True),
                encoding="utf-8",
            )
            original = path.read_bytes()

            loaded = load_calibration_profile(path)

            assert loaded is not None
            self.assertEqual(loaded.version, CALIBRATION_PROFILE_VERSION)
            self.assertTrue(loaded.mirror)
            self.assertEqual(path.read_bytes(), original)

    def test_v2_requires_boolean_mirror(self) -> None:
        profile = build_calibration_profile(
            _target_results(),
            min_horizontal_separation=0.05,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            save_calibration_profile(profile, path)
            data = json.loads(path.read_text(encoding="utf-8"))

            for mirror in (None, "true", 1):
                with self.subTest(mirror=mirror):
                    invalid = dict(data)
                    if mirror is None:
                        invalid.pop("mirror")
                    else:
                        invalid["mirror"] = mirror
                    path.write_text(json.dumps(invalid), encoding="utf-8")
                    with self.assertRaisesRegex(
                        CalibrationError,
                        "mirror must be a boolean",
                    ):
                        load_calibration_profile(path)

    def test_invalid_profile_never_replaces_existing_file(self) -> None:
        profile = build_calibration_profile(
            _target_results(),
            min_horizontal_separation=0.05,
        )
        invalid_profile = replace(profile, left_threshold=float("nan"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gaze_calibration.json"
            save_calibration_profile(profile, path)
            original_content = path.read_bytes()

            with self.assertRaisesRegex(
                CalibrationError,
                "thresholds must satisfy",
            ):
                save_calibration_profile(invalid_profile, path)

            self.assertEqual(path.read_bytes(), original_content)
            self.assertEqual(
                list(path.parent.glob(f".{path.name}.*.tmp")),
                [],
            )

    def test_corrupt_and_unsupported_profiles_raise_clear_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gaze_calibration.json"
            path.write_text("{broken", encoding="utf-8")
            with self.assertRaisesRegex(CalibrationError, "could not read"):
                load_calibration_profile(path)

            path.write_text(
                json.dumps({"version": CALIBRATION_PROFILE_VERSION + 1}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(CalibrationError, "unsupported"):
                load_calibration_profile(path)

    def test_semantically_inconsistent_profile_is_rejected(self) -> None:
        profile = build_calibration_profile(
            _target_results(),
            min_horizontal_separation=0.05,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gaze_calibration.json"
            save_calibration_profile(profile, path)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["targets"]["LEFT"]["gaze_x_mean"] = 0.80
            path.write_text(json.dumps(data), encoding="utf-8")

            with self.assertRaisesRegex(
                CalibrationError,
                "LEFT < CENTER < RIGHT",
            ):
                load_calibration_profile(path)

    def test_profile_thresholds_are_applied_to_gaze_tracker(self) -> None:
        profile = build_calibration_profile(
            _target_results(left=0.30, center=0.50, right=0.70),
            min_horizontal_separation=0.05,
        )
        base_settings = GazeTrackerSettings(
            smoothing_alpha=1.0,
            eye_open_confirmation_frames=1,
        )
        calibrated_settings = apply_profile_to_gaze_settings(
            base_settings,
            profile,
        )
        state = _face_state(left_ratio=0.59, right_ratio=0.59)

        default_gaze = GazeTracker(base_settings).process(state)
        calibrated_gaze = GazeTracker(calibrated_settings).process(state)

        self.assertEqual(default_gaze.direction, GazeDirection.RIGHT)
        self.assertEqual(calibrated_gaze.direction, GazeDirection.CENTER)
        self.assertAlmostEqual(calibrated_settings.left_threshold, 0.40)
        self.assertAlmostEqual(calibrated_settings.right_threshold, 0.60)


class CalibrationCliTests(unittest.TestCase):
    def test_cli_uses_expected_calibration_defaults(self) -> None:
        args = _parse_args([])

        self.assertEqual(args.calibration_file, DEFAULT_GAZE_CALIBRATION_FILE)
        self.assertEqual(args.calibration_prep_seconds, 0.75)
        self.assertEqual(args.calibration_sample_seconds, 1.5)
        self.assertEqual(args.calibration_min_samples, 20)
        self.assertEqual(args.calibration_min_separation, 0.05)
        self.assertFalse(args.calibrate_full_profile)

    def test_cli_can_opt_into_legacy_full_profile(self) -> None:
        self.assertTrue(_parse_args(["--calibrate-full-profile"]).calibrate_full_profile)

    def test_cli_exposes_calibration_modes_and_file(self) -> None:
        args = _parse_args(
            [
                "--skip-calibration",
                "--calibration-file",
                "/tmp/custom-calibration.json",
                "--calibration-prep-seconds",
                "1.0",
                "--calibration-sample-seconds",
                "2.0",
            ]
        )

        self.assertTrue(args.skip_calibration)
        self.assertFalse(args.recalibrate)
        self.assertEqual(
            args.calibration_file,
            Path("/tmp/custom-calibration.json"),
        )
        self.assertEqual(args.calibration_prep_seconds, 1.0)
        self.assertEqual(args.calibration_sample_seconds, 2.0)

    def test_recalibrate_and_skip_are_mutually_exclusive(self) -> None:
        with redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                _parse_args(["--recalibrate", "--skip-calibration"])

    def test_corrupt_profile_is_reported_and_falls_back_to_recalibration(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gaze_calibration.json"
            path.write_text("{broken", encoding="utf-8")
            output = StringIO()

            with redirect_stdout(output):
                profile = _load_existing_profile(
                    path,
                    recalibrate=False,
                    skip_calibration=False,
                )

            self.assertIsNone(profile)
            self.assertIn("ignored; recalibration required", output.getvalue())

    def test_main_rejects_profile_mirror_mismatch(self) -> None:
        profile = build_calibration_profile(
            _target_results(),
            min_horizontal_separation=0.05,
            mirror=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gaze_calibration.json"
            save_calibration_profile(profile, path)
            output = StringIO()

            with redirect_stdout(output):
                loaded = _load_existing_profile(
                    path,
                    recalibrate=False,
                    skip_calibration=False,
                    expected_mirror=True,
                )

            self.assertIsNone(loaded)
            self.assertIn("profile mirror=False", output.getvalue())

    def test_main_passes_camera_mirror_into_new_calibration(self) -> None:
        source = (
            Path(__file__).resolve().parents[1] / "src" / "main.py"
        ).read_text(encoding="utf-8")

        self.assertIn("expected_mirror=camera_settings.mirror", source)
        self.assertIn("mirror=camera_settings.mirror", source)
        self.assertIn("input_mirrored=camera_settings.mirror", source)


class _ResetSpy:
    def __init__(self) -> None:
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1


class CalibrationOrchestrationTests(unittest.TestCase):
    def test_tracker_resets_only_when_calibration_target_changes(self) -> None:
        tracker = _ResetSpy()

        unchanged = _reset_gaze_on_target_change(
            tracker,  # type: ignore[arg-type]
            CalibrationTarget.CENTER,
            CalibrationTarget.CENTER,
        )
        changed = _reset_gaze_on_target_change(
            tracker,  # type: ignore[arg-type]
            CalibrationTarget.CENTER,
            CalibrationTarget.LEFT,
        )
        terminal = _reset_gaze_on_target_change(
            tracker,  # type: ignore[arg-type]
            CalibrationTarget.DOWN,
            None,
        )

        self.assertFalse(unchanged)
        self.assertTrue(changed)
        self.assertFalse(terminal)
        self.assertEqual(tracker.reset_count, 1)

    def test_retry_restarts_session_and_resets_tracker(self) -> None:
        session = CalibrationSession(_session_settings())
        tracker = _ResetSpy()
        session.update(_face(), _gaze(), 0)

        _restart_calibration(
            session,
            tracker,  # type: ignore[arg-type]
        )

        self.assertEqual(session.current_target, CalibrationTarget.CENTER)
        self.assertEqual(tracker.reset_count, 1)


if __name__ == "__main__":
    unittest.main()
