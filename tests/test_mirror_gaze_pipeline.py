from __future__ import annotations

import unittest
from dataclasses import replace

from src.game.camera_observation import CameraId
from src.integration.gaze_camera_mapper import (
    build_camera_grid_2d_config,
    map_gaze_to_camera,
)
from src.vision.calibration import (
    CalibrationTarget,
    TargetCalibration,
    build_calibration_profile,
)
from src.vision.gaze_tracker import GazeTracker
from tests.test_gaze_tracker import _face_state, _mirror_state, _settings


class MirrorGazePipelineTests(unittest.TestCase):
    def test_equivalent_landmarks_map_to_same_camera_and_calibration_order(
        self,
    ) -> None:
        expected_cameras = (
            (CalibrationTarget.LEFT, 0.30, CameraId.CAMERA_1),
            (CalibrationTarget.CENTER, 0.50, CameraId.CAMERA_2),
            (CalibrationTarget.RIGHT, 0.70, CameraId.CAMERA_3),
        )

        for input_mirrored in (True, False):
            with self.subTest(input_mirrored=input_mirrored):
                horizontal_targets: dict[
                    CalibrationTarget,
                    TargetCalibration,
                ] = {}

                for target, physical_ratio, expected_camera in expected_cameras:
                    mirrored_state = _face_state(
                        left_ratio=physical_ratio,
                        right_ratio=physical_ratio,
                    )
                    face_state = (
                        mirrored_state
                        if input_mirrored
                        else _mirror_state(mirrored_state)
                    )
                    gaze_state = GazeTracker(
                        _settings(input_mirrored=input_mirrored)
                    ).process(face_state)
                    candidate = map_gaze_to_camera(
                        face_state,
                        gaze_state,
                        min_confidence=0.5,
                    )

                    self.assertEqual(candidate.candidate_camera, expected_camera)
                    self.assertTrue(candidate.observable)
                    self.assertAlmostEqual(
                        gaze_state.gaze_x or 0.0,
                        physical_ratio,
                    )
                    self.assertTrue(
                        0.0 <= (gaze_state.left_eye_ratio or 0.0) <= 1.0
                    )
                    self.assertTrue(
                        0.0 <= (gaze_state.right_eye_ratio or 0.0) <= 1.0
                    )
                    horizontal_targets[target] = _target(
                        target,
                        gaze_state.gaze_x or 0.0,
                    )

                center = horizontal_targets[CalibrationTarget.CENTER]
                targets = {
                    **horizontal_targets,
                    CalibrationTarget.UP: _target(
                        CalibrationTarget.UP,
                        center.gaze_x_mean,
                        gaze_y=0.30,
                    ),
                    CalibrationTarget.DOWN: _target(
                        CalibrationTarget.DOWN,
                        center.gaze_x_mean,
                        gaze_y=0.70,
                    ),
                }
                profile = build_calibration_profile(
                    targets,
                    min_horizontal_separation=0.05,
                    mirror=input_mirrored,
                )

                left = profile.targets[CalibrationTarget.LEFT].gaze_x_mean
                center_x = profile.targets[
                    CalibrationTarget.CENTER
                ].gaze_x_mean
                right = profile.targets[CalibrationTarget.RIGHT].gaze_x_mean
                self.assertLess(left, center_x)
                self.assertLess(center_x, right)
                self.assertIs(profile.mirror, input_mirrored)

    def test_grid_mapping_is_interface_stable_for_both_mirror_modes(
        self,
    ) -> None:
        expected_columns = (
            (0.30, CameraId.CAMERA_1, CameraId.CAMERA_4),
            (0.50, CameraId.CAMERA_2, CameraId.CAMERA_5),
            (0.70, CameraId.CAMERA_3, CameraId.CAMERA_6),
        )

        for input_mirrored in (True, False):
            profile = build_calibration_profile(
                {
                    CalibrationTarget.LEFT: _target(
                        CalibrationTarget.LEFT,
                        0.30,
                    ),
                    CalibrationTarget.CENTER: _target(
                        CalibrationTarget.CENTER,
                        0.50,
                    ),
                    CalibrationTarget.RIGHT: _target(
                        CalibrationTarget.RIGHT,
                        0.70,
                    ),
                    CalibrationTarget.UP: _target(
                        CalibrationTarget.UP,
                        0.50,
                        gaze_y=0.30,
                    ),
                    CalibrationTarget.DOWN: _target(
                        CalibrationTarget.DOWN,
                        0.50,
                        gaze_y=0.70,
                    ),
                },
                min_horizontal_separation=0.05,
                mirror=input_mirrored,
            )
            mapping = build_camera_grid_2d_config(profile)

            for physical_x, top_camera, bottom_camera in expected_columns:
                mirrored_state = _face_state(
                    left_ratio=physical_x,
                    right_ratio=physical_x,
                )
                face_state = (
                    mirrored_state
                    if input_mirrored
                    else _mirror_state(mirrored_state)
                )
                gaze_state = GazeTracker(
                    _settings(input_mirrored=input_mirrored)
                ).process(face_state)
                for gaze_y, expected in (
                    (0.30, top_camera),
                    (0.70, bottom_camera),
                ):
                    with self.subTest(
                        input_mirrored=input_mirrored,
                        physical_x=physical_x,
                        gaze_y=gaze_y,
                    ):
                        mapped = map_gaze_to_camera(
                            face_state,
                            replace(gaze_state, gaze_y=gaze_y),
                            min_confidence=0.5,
                            mapping_2d=mapping,
                        )

                        self.assertTrue(mapped.observable)
                        self.assertEqual(mapped.candidate_camera, expected)


def _target(
    target: CalibrationTarget,
    gaze_x: float,
    *,
    gaze_y: float = 0.50,
) -> TargetCalibration:
    return TargetCalibration(
        target=target,
        sample_count=20,
        gaze_x_mean=gaze_x,
        gaze_x_stddev=0.01,
        gaze_y_mean=gaze_y,
        gaze_y_stddev=0.01,
        head_yaw_mean=0.0,
        head_pitch_mean=0.0,
    )


if __name__ == "__main__":
    unittest.main()
