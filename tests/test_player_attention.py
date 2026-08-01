from __future__ import annotations

import ast
import unittest
from dataclasses import dataclass
from pathlib import Path

from src.application.player_attention import PlayerAttentionService
from src.game.camera_observation import CameraId, CameraWatchResolver
from src.integration.gaze_camera_mapper import build_camera_grid_2d_config
from src.vision.calibration import build_calibration_profile
from src.vision.vision_state import (
    FaceStatus,
    FaceTrackingState,
    GazeDirection,
    GazeState,
)
from tests.test_calibration import _target_results


@dataclass
class _FrameSource:
    frame: object
    reads: int = 0

    def read(self) -> object:
        self.reads += 1
        return self.frame


@dataclass
class _FaceProcessor:
    state: FaceTrackingState
    calls: int = 0

    def process(
        self,
        frame: object,
        timestamp_ms: int,
    ) -> FaceTrackingState:
        self.calls += 1
        return self.state


@dataclass
class _GazeProcessor:
    state: GazeState
    calls: int = 0

    def process(self, face_state: FaceTrackingState) -> GazeState:
        self.calls += 1
        return self.state


def _face(*, detected: bool = True) -> FaceTrackingState:
    return FaceTrackingState(
        status=FaceStatus.DETECTED if detected else FaceStatus.NO_FACE,
        frame_width=960,
        frame_height=540,
    )


def _gaze(
    direction: GazeDirection = GazeDirection.CENTER,
    *,
    eyes_open: bool = True,
    confidence: float = 0.9,
    gaze_y: float | None = 0.5,
) -> GazeState:
    gaze_x = {
        GazeDirection.LEFT: 0.3,
        GazeDirection.CENTER: 0.5,
        GazeDirection.RIGHT: 0.7,
        GazeDirection.UNKNOWN: 0.5,
    }[direction]
    return GazeState(
        direction=direction,
        gaze_x=gaze_x,
        gaze_y=gaze_y,
        confidence=confidence,
        left_eye_ratio=gaze_x,
        right_eye_ratio=gaze_x,
        face_detected=True,
        eyes_open=eyes_open,
    )


class PlayerAttentionServiceTests(unittest.TestCase):
    def test_pipeline_exposes_only_abstract_snapshot_to_consumers(self) -> None:
        frame = object()
        frame_source = _FrameSource(frame)
        face_processor = _FaceProcessor(_face())
        gaze_processor = _GazeProcessor(_gaze(GazeDirection.RIGHT))
        service = PlayerAttentionService(
            frame_source,
            face_processor,
            gaze_processor,
            CameraWatchResolver(confirmation_ms=250),
            min_confidence=0.5,
            calibration_status="PROFILE",
            gaze_thresholds=(0.45, 0.51),
        )

        first = service.update(1000)
        confirmed = service.update(1250)

        self.assertIs(first.frame, frame)
        self.assertEqual(first.snapshot.candidate_camera, CameraId.CAMERA_3)
        self.assertIsNone(first.snapshot.current_watched_camera)
        self.assertEqual(
            confirmed.snapshot.current_watched_camera,
            CameraId.CAMERA_3,
        )
        self.assertEqual(confirmed.snapshot.gaze_direction, "RIGHT")
        self.assertEqual(confirmed.snapshot.gaze_y, 0.5)
        self.assertEqual(confirmed.snapshot.calibration_status, "PROFILE")
        self.assertEqual(confirmed.snapshot.left_threshold, 0.45)
        self.assertEqual(confirmed.snapshot.right_threshold, 0.51)
        self.assertEqual(frame_source.reads, 2)
        self.assertEqual(face_processor.calls, 2)
        self.assertEqual(gaze_processor.calls, 2)

    def test_invalid_attention_resets_camera_in_snapshot(self) -> None:
        face_processor = _FaceProcessor(_face())
        gaze_processor = _GazeProcessor(_gaze())
        service = PlayerAttentionService(
            _FrameSource(object()),
            face_processor,
            gaze_processor,
            CameraWatchResolver(confirmation_ms=250),
            min_confidence=0.5,
            calibration_status="PROFILE",
            gaze_thresholds=(0.45, 0.51),
        )
        service.update(0)
        service.update(250)
        gaze_processor.state = _gaze(eyes_open=False)

        invalid = service.update(251).snapshot

        self.assertFalse(invalid.observable)
        self.assertIsNone(invalid.candidate_camera)
        self.assertIsNone(invalid.current_watched_camera)

    def test_grid_mapping_and_gaze_y_cross_application_snapshot(self) -> None:
        profile = build_calibration_profile(
            _target_results(),
            min_horizontal_separation=0.05,
        )
        service = PlayerAttentionService(
            _FrameSource(object()),
            _FaceProcessor(_face()),
            _GazeProcessor(
                _gaze(
                    GazeDirection.LEFT,
                    gaze_y=0.70,
                )
            ),
            CameraWatchResolver(confirmation_ms=250),
            min_confidence=0.5,
            calibration_status="PROFILE",
            gaze_thresholds=(0.40, 0.60),
            camera_mapping_2d=build_camera_grid_2d_config(profile),
        )

        first = service.update(1000).snapshot
        confirmed = service.update(1250).snapshot

        self.assertEqual(first.gaze_y, 0.70)
        self.assertEqual(first.candidate_camera, CameraId.CAMERA_4)
        self.assertIsNone(first.current_watched_camera)
        self.assertEqual(
            confirmed.current_watched_camera,
            CameraId.CAMERA_4,
        )

    def test_application_service_does_not_import_cv_or_pygame(self) -> None:
        path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "application"
            / "player_attention.py"
        )
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)

        self.assertFalse(
            any(
                module.split(".", 1)[0] in {"cv2", "mediapipe", "pygame"}
                for module in modules
            ),
            modules,
        )

    def test_opencv_debug_reuses_player_attention_service(self) -> None:
        main_path = Path(__file__).resolve().parents[1] / "src" / "main.py"
        source = main_path.read_text(encoding="utf-8")

        self.assertIn("PlayerAttentionService(", source)
        self.assertNotIn("map_gaze_to_camera(", source)


if __name__ == "__main__":
    unittest.main()
