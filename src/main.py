from __future__ import annotations

import argparse
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import cv2

from src.application.player_attention import PlayerAttentionService
from src.config.settings import (
    DEFAULT_GAZE_CALIBRATION_FILE,
    CalibrationSettings,
    CameraWatchSettings,
    CameraSettings,
    FaceTrackerSettings,
    GazeTrackerSettings,
)
from src.game.camera_observation import CameraWatchResolver
from src.ui.calibration_screen import draw_calibration_screen
from src.ui.debug_overlay import draw_debug_overlay
from src.vision.camera_capture import CameraCapture
from src.vision.calibration import (
    CALIBRATION_SEQUENCE,
    HORIZONTAL_CALIBRATION_SEQUENCE,
    CalibrationError,
    CalibrationProfile,
    CalibrationSession,
    CalibrationTarget,
    GridCalibrationPoint,
    GridCalibrationProfile,
    GridCalibrationSession,
    VerticalQualityReport,
    apply_profile_to_gaze_settings,
    evaluate_vertical_quality,
)
from src.vision.calibration_store import (
    load_calibration_profile,
    save_calibration_profile,
    save_grid_calibration_profile,
)
from src.vision.face_tracker import MediaPipeFaceTracker
from src.vision.gaze_tracker import GazeTracker


@dataclass(frozen=True)
class CalibrationRunResult:
    profile: CalibrationProfile | None
    cancelled: bool = False


@dataclass(frozen=True)
class GridCalibrationRunResult:
    profile: GridCalibrationProfile | None
    cancelled: bool = False


DEFAULT_GRID_CALIBRATION_FILE = DEFAULT_GAZE_CALIBRATION_FILE.with_name(
    "gaze_calibration_3x3.json"
)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    camera_settings = CameraSettings(
        index=args.camera_index,
        width=args.width,
        height=args.height,
        fps=args.fps,
        mirror=not args.no_mirror,
    )
    face_settings = FaceTrackerSettings(
        model_path=args.model_path,
        min_face_detection_confidence=args.min_face_detection_confidence,
        min_face_presence_confidence=args.min_face_presence_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
        input_mirrored=camera_settings.mirror,
        head_pose_smoothing_alpha=args.head_pose_smoothing_alpha,
        draw_landmark_stride=args.draw_landmark_stride,
    )
    gaze_settings = GazeTrackerSettings(
        input_mirrored=camera_settings.mirror,
        smoothing_alpha=args.gaze_smoothing_alpha,
        left_threshold=args.gaze_left_threshold,
        right_threshold=args.gaze_right_threshold,
        eye_aspect_ratio_threshold=args.eye_aspect_ratio_threshold,
        eye_closed_confirmation_frames=args.eye_closed_confirmation_frames,
        eye_open_confirmation_frames=args.eye_open_confirmation_frames,
    )
    calibration_settings = CalibrationSettings(
        preparation_duration_ms=int(args.calibration_prep_seconds * 1000),
        sampling_duration_ms=int(args.calibration_sample_seconds * 1000),
        min_samples_per_target=args.calibration_min_samples,
        min_confidence=gaze_settings.min_confidence,
        min_horizontal_separation=args.calibration_min_separation,
    )
    watch_settings = CameraWatchSettings(
        confirmation_ms=args.watch_confirmation_ms,
    )

    try:
        run_phase_4_debug(
            camera_settings,
            face_settings,
            gaze_settings,
            calibration_settings,
            watch_settings,
            calibration_file=args.calibration_file,
            grid_calibration_file=args.grid_calibration_file,
            recalibrate=args.recalibrate,
            skip_calibration=args.skip_calibration,
            auto_download_model=not args.no_auto_download,
            calibration_grid_3x3=args.calibrate_grid_3x3,
            calibration_full_profile=args.calibrate_full_profile,
            calibration_fullscreen=args.fullscreen,
        )
    finally:
        cv2.destroyAllWindows()


def run_phase_4_debug(
    camera_settings: CameraSettings,
    face_settings: FaceTrackerSettings,
    gaze_settings: GazeTrackerSettings,
    calibration_settings: CalibrationSettings,
    watch_settings: CameraWatchSettings,
    *,
    calibration_file: Path,
    grid_calibration_file: Path = DEFAULT_GRID_CALIBRATION_FILE,
    recalibrate: bool,
    skip_calibration: bool,
    auto_download_model: bool,
    calibration_grid_3x3: bool = False,
    calibration_full_profile: bool = False,
    calibration_fullscreen: bool = False,
) -> None:
    window_name = "FNAF Webcam Prototype - Phase 4 Camera Watch Debug"
    profile = _load_existing_profile(
        calibration_file,
        recalibrate=recalibrate,
        skip_calibration=skip_calibration,
        expected_mirror=camera_settings.mirror,
    )

    with CameraCapture(camera_settings) as camera, MediaPipeFaceTracker(
        face_settings,
        auto_download_model=auto_download_model,
    ) as tracker:
        grid_profile: GridCalibrationProfile | None = None
        if calibration_grid_3x3:
            grid_result = _run_grid_calibration(
                camera,
                tracker,
                gaze_settings,
                calibration_settings,
                mirror=camera_settings.mirror,
                window_name=window_name,
                fullscreen=calibration_fullscreen,
            )
            if grid_result.cancelled or grid_result.profile is None:
                return
            grid_profile = grid_result.profile
            try:
                save_grid_calibration_profile(
                    grid_profile,
                    grid_calibration_file,
                )
                print(f"3x3 calibration saved to {grid_calibration_file}")
            except CalibrationError as error:
                print(f"3x3 calibration profile was not saved: {error}")

        if (
            profile is None
            and not skip_calibration
            and not calibration_grid_3x3
        ):
            result = _run_calibration(
                camera,
                tracker,
                gaze_settings,
                calibration_settings,
                mirror=camera_settings.mirror,
                window_name=window_name,
                sequence=(
                    CALIBRATION_SEQUENCE
                    if calibration_full_profile
                    else HORIZONTAL_CALIBRATION_SEQUENCE
                ),
                fullscreen=calibration_fullscreen,
            )
            if result.cancelled or result.profile is None:
                return
            profile = result.profile
            try:
                save_calibration_profile(profile, calibration_file)
            except CalibrationError as error:
                print(f"Calibration profile was not saved: {error}")

        active_settings = (
            apply_profile_to_gaze_settings(gaze_settings, profile)
            if profile is not None
            else gaze_settings
        )
        if grid_profile is not None:
            calibration_status = (
                "GRID_3X3+PROFILE" if profile is not None else "GRID_3X3"
            )
        elif profile is not None:
            calibration_status = "PROFILE"
        else:
            calibration_status = "SKIPPED" if skip_calibration else "DEFAULT"
        vertical_quality = (
            evaluate_vertical_quality(
                profile.targets,
                min_separation=profile.min_horizontal_separation,
            )
            if profile is not None
            else None
        )
        _run_debug(
            camera,
            tracker,
            active_settings,
            face_settings,
            watch_settings,
            window_name=window_name,
            calibration_status=calibration_status,
            vertical_quality=vertical_quality,
        )


def _load_existing_profile(
    path: Path,
    *,
    recalibrate: bool,
    skip_calibration: bool,
    expected_mirror: bool | None = None,
) -> CalibrationProfile | None:
    if recalibrate or skip_calibration:
        return None
    try:
        profile = load_calibration_profile(path)
    except CalibrationError as error:
        print(f"Calibration profile ignored; recalibration required: {error}")
        return None
    if (
        profile is not None
        and expected_mirror is not None
        and profile.mirror is not expected_mirror
    ):
        print(
            "Calibration profile ignored; recalibration required: "
            f"profile mirror={profile.mirror} but camera mirror={expected_mirror}"
        )
        return None
    return profile


def _run_calibration(
    camera: CameraCapture,
    face_tracker: MediaPipeFaceTracker,
    gaze_settings: GazeTrackerSettings,
    calibration_settings: CalibrationSettings,
    *,
    mirror: bool,
    window_name: str,
    sequence: Sequence[CalibrationTarget] = HORIZONTAL_CALIBRATION_SEQUENCE,
    fullscreen: bool = False,
) -> CalibrationRunResult:
    session = CalibrationSession(
        calibration_settings,
        mirror=mirror,
        sequence=sequence,
    )
    gaze_tracker = GazeTracker(gaze_settings)

    with _calibration_window_mode(window_name, fullscreen=fullscreen):
        while True:
            frame = camera.read()
            timestamp_ms = int(time.monotonic() * 1000)
            face_state = face_tracker.process(frame, timestamp_ms)
            gaze_state = gaze_tracker.process(face_state)
            previous_target = session.current_target
            progress = session.update(face_state, gaze_state, timestamp_ms)
            _reset_gaze_on_target_change(
                gaze_tracker,
                previous_target,
                progress.target,
            )
            calibration_frame = draw_calibration_screen(
                frame,
                progress,
                gaze_state,
            )
            cv2.imshow(window_name, calibration_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return CalibrationRunResult(profile=None, cancelled=True)
            if progress.failed and key == ord("r"):
                if not _retry_calibration(session, gaze_tracker):
                    _restart_calibration(session, gaze_tracker)
                continue
            if progress.complete:
                return CalibrationRunResult(profile=session.profile)


def _run_grid_calibration(
    camera: CameraCapture,
    face_tracker: MediaPipeFaceTracker,
    gaze_settings: GazeTrackerSettings,
    calibration_settings: CalibrationSettings,
    *,
    mirror: bool,
    window_name: str,
    fullscreen: bool = False,
) -> GridCalibrationRunResult:
    session = GridCalibrationSession(calibration_settings, mirror=mirror)
    gaze_tracker = GazeTracker(gaze_settings)

    with _calibration_window_mode(window_name, fullscreen=fullscreen):
        while True:
            frame = camera.read()
            timestamp_ms = int(time.monotonic() * 1000)
            face_state = face_tracker.process(frame, timestamp_ms)
            gaze_state = gaze_tracker.process(face_state)
            previous_target = session.current_target
            progress = session.update(face_state, gaze_state, timestamp_ms)
            _reset_gaze_on_grid_target_change(
                gaze_tracker,
                previous_target,
                progress.target,
            )
            calibration_frame = draw_calibration_screen(
                frame,
                progress,
                gaze_state,
                show_grid_3x3=True,
            )
            cv2.imshow(window_name, calibration_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return GridCalibrationRunResult(profile=None, cancelled=True)
            if progress.failed and key == ord("r"):
                _restart_grid_calibration(session, gaze_tracker)
                continue
            if progress.complete:
                return GridCalibrationRunResult(profile=session.profile)


def _run_debug(
    camera: CameraCapture,
    face_tracker: MediaPipeFaceTracker,
    gaze_settings: GazeTrackerSettings,
    face_settings: FaceTrackerSettings,
    watch_settings: CameraWatchSettings,
    *,
    window_name: str,
    calibration_status: str,
    vertical_quality: VerticalQualityReport | None,
) -> None:
    gaze_tracker = GazeTracker(gaze_settings)
    camera_watch_resolver = CameraWatchResolver(
        confirmation_ms=watch_settings.confirmation_ms,
    )
    attention_service = PlayerAttentionService(
        camera,
        face_tracker,
        gaze_tracker,
        camera_watch_resolver,
        min_confidence=gaze_settings.min_confidence,
        calibration_status=calibration_status,
        gaze_thresholds=(
            gaze_settings.left_threshold,
            gaze_settings.right_threshold,
        ),
    )
    last_frame_time = time.perf_counter()
    fps = 0.0

    while True:
        now = time.perf_counter()
        elapsed = now - last_frame_time
        last_frame_time = now
        if elapsed > 0:
            instant_fps = 1.0 / elapsed
            fps = instant_fps if fps == 0.0 else (fps * 0.9 + instant_fps * 0.1)

        timestamp_ms = int(time.monotonic() * 1000)
        attention_update = attention_service.update(timestamp_ms)
        debug_frame = draw_debug_overlay(
            attention_update.frame,
            attention_update.face_state,
            attention_update.gaze_state,
            fps=fps,
            settings=face_settings,
            calibration_status=calibration_status,
            gaze_thresholds=(
                gaze_settings.left_threshold,
                gaze_settings.right_threshold,
            ),
            vertical_quality=vertical_quality,
            camera_observation=attention_update.camera_observation,
        )

        cv2.imshow(window_name, debug_frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return


def _reset_gaze_on_target_change(
    gaze_tracker: GazeTracker,
    previous_target: CalibrationTarget | None,
    current_target: CalibrationTarget | None,
) -> bool:
    if current_target is None or current_target is previous_target:
        return False
    gaze_tracker.reset()
    return True


def _restart_calibration(
    session: CalibrationSession,
    gaze_tracker: GazeTracker,
) -> None:
    session.restart()
    gaze_tracker.reset()


def _retry_calibration(
    session: CalibrationSession,
    gaze_tracker: GazeTracker,
) -> bool:
    target = session.retry_failed_target()
    if target is None:
        return False
    gaze_tracker.reset()
    print(f"Retrying horizontal calibration target: {target.value}")
    return True


def _reset_gaze_on_grid_target_change(
    gaze_tracker: GazeTracker,
    previous_target: GridCalibrationPoint | None,
    current_target: GridCalibrationPoint | None,
) -> bool:
    if current_target is None or current_target is previous_target:
        return False
    gaze_tracker.reset()
    return True


def _restart_grid_calibration(
    session: GridCalibrationSession,
    gaze_tracker: GazeTracker,
) -> None:
    session.restart()
    gaze_tracker.reset()


@contextmanager
def _calibration_window_mode(
    window_name: str,
    *,
    fullscreen: bool,
) -> Iterator[None]:
    if not fullscreen:
        yield
        return

    configured = False
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(
            window_name,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN,
        )
        configured = True
        yield
    finally:
        if configured:
            try:
                cv2.setWindowProperty(
                    window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_NORMAL,
                )
            except Exception:
                pass


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fase 4: calibrated gaze-to-camera confirmation debug."
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument(
        "--fullscreen",
        action="store_true",
        help="show calibration in an OpenCV fullscreen window",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=FaceTrackerSettings.model_path,
        help="Ruta al modelo face_landmarker.task.",
    )
    parser.add_argument("--no-auto-download", action="store_true")
    parser.add_argument("--min-face-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-face-presence-confidence", type=float, default=0.5)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    parser.add_argument("--head-pose-smoothing-alpha", type=float, default=0.25)
    parser.add_argument("--gaze-smoothing-alpha", type=float, default=0.25)
    parser.add_argument("--gaze-left-threshold", type=float, default=0.42)
    parser.add_argument("--gaze-right-threshold", type=float, default=0.58)
    parser.add_argument("--eye-aspect-ratio-threshold", type=float, default=0.18)
    parser.add_argument("--eye-closed-confirmation-frames", type=int, default=3)
    parser.add_argument("--eye-open-confirmation-frames", type=int, default=2)
    calibration_mode = parser.add_mutually_exclusive_group()
    calibration_mode.add_argument("--recalibrate", action="store_true")
    calibration_mode.add_argument("--skip-calibration", action="store_true")
    calibration_mode.add_argument(
        "--calibrate-grid-3x3",
        action="store_true",
        help=(
            "run and save a real nine-point Phase 10.5 calibration"
        ),
    )
    parser.add_argument(
        "--calibrate-full-profile",
        action="store_true",
        help="include UP/DOWN in the legacy five-point calibration",
    )
    parser.add_argument(
        "--calibration-file",
        type=Path,
        default=DEFAULT_GAZE_CALIBRATION_FILE,
    )
    parser.add_argument(
        "--grid-calibration-file",
        type=Path,
        default=DEFAULT_GRID_CALIBRATION_FILE,
    )
    parser.add_argument("--calibration-prep-seconds", type=float, default=0.75)
    parser.add_argument("--calibration-sample-seconds", type=float, default=1.5)
    parser.add_argument("--calibration-min-samples", type=int, default=20)
    parser.add_argument("--calibration-min-separation", type=float, default=0.05)
    parser.add_argument(
        "--watch-confirmation-ms",
        type=_positive_int,
        default=250,
    )
    parser.add_argument("--draw-landmark-stride", type=int, default=2)
    return parser.parse_args(argv)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


if __name__ == "__main__":
    main()
