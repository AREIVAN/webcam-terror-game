from __future__ import annotations

import math
import unittest

import cv2
import numpy as np

from src.vision.head_pose import (
    HeadPoseSmoother,
    MODEL_POINTS,
    OPENCV_CAMERA_TO_HEAD_COORDINATES,
    solvepnp_rotation_to_head_pose,
    wrap_degrees,
)
from src.vision.vision_state import HeadPose


def _rotation_x(degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array(
        [[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]]
    )


def _rotation_y(degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]]
    )


def _rotation_z(degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
    )


def _as_solvepnp_rotation(head_rotation: np.ndarray) -> np.ndarray:
    return OPENCV_CAMERA_TO_HEAD_COORDINATES @ head_rotation


class SolvePnPRotationConversionTests(unittest.TestCase):
    def test_frontal_pose_is_zero_without_magic_offset(self) -> None:
        pose = solvepnp_rotation_to_head_pose(OPENCV_CAMERA_TO_HEAD_COORDINATES)

        self.assertAlmostEqual(pose.yaw, 0.0)
        self.assertAlmostEqual(pose.pitch, 0.0)
        self.assertAlmostEqual(pose.roll, 0.0)

    def test_projected_frontal_face_survives_solvepnp_round_trip(self) -> None:
        width, height = 960, 540
        camera_matrix = np.array(
            [
                [width, 0.0, width / 2.0],
                [0.0, width, height / 2.0],
                [0.0, 0.0, 1.0],
            ]
        )
        distortion = np.zeros((4, 1))
        frontal_vector, _ = cv2.Rodrigues(OPENCV_CAMERA_TO_HEAD_COORDINATES)
        translation = np.array([[0.0], [0.0], [1000.0]])
        image_points, _ = cv2.projectPoints(
            MODEL_POINTS,
            frontal_vector,
            translation,
            camera_matrix,
            distortion,
        )

        solved, rotation_vector, _ = cv2.solvePnP(
            MODEL_POINTS,
            image_points.reshape(-1, 2),
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        solved_rotation, _ = cv2.Rodrigues(rotation_vector)
        pose = solvepnp_rotation_to_head_pose(solved_rotation)

        self.assertTrue(solved)
        self.assertAlmostEqual(pose.yaw, 0.0, places=6)
        self.assertAlmostEqual(pose.pitch, 0.0, places=6)
        self.assertAlmostEqual(pose.roll, 0.0, places=6)

    def test_desired_axis_signs_are_preserved(self) -> None:
        cases = (
            (_rotation_y(-25.0), ("yaw", -25.0)),
            (_rotation_y(25.0), ("yaw", 25.0)),
            (_rotation_x(-18.0), ("pitch", -18.0)),
            (_rotation_x(18.0), ("pitch", 18.0)),
            (_rotation_z(-12.0), ("roll", -12.0)),
            (_rotation_z(12.0), ("roll", 12.0)),
        )

        for head_rotation, (field, expected) in cases:
            with self.subTest(field=field, expected=expected):
                pose = solvepnp_rotation_to_head_pose(
                    _as_solvepnp_rotation(head_rotation)
                )
                self.assertAlmostEqual(getattr(pose, field), expected, places=6)

    def test_mirroring_reverses_yaw_and_roll_only(self) -> None:
        head_rotation = _rotation_z(8.0) @ _rotation_y(20.0) @ _rotation_x(-10.0)
        solvepnp_rotation = _as_solvepnp_rotation(head_rotation)

        regular = solvepnp_rotation_to_head_pose(solvepnp_rotation)
        mirrored = solvepnp_rotation_to_head_pose(
            solvepnp_rotation,
            image_mirrored=True,
        )

        self.assertAlmostEqual(mirrored.yaw, -regular.yaw, places=6)
        self.assertAlmostEqual(mirrored.pitch, regular.pitch, places=6)
        self.assertAlmostEqual(mirrored.roll, -regular.roll, places=6)


class AngleSmoothingTests(unittest.TestCase):
    def test_wrap_degrees_uses_expected_interval(self) -> None:
        self.assertEqual(wrap_degrees(181.0), -179.0)
        self.assertEqual(wrap_degrees(-181.0), 179.0)
        self.assertEqual(wrap_degrees(360.0), 0.0)

    def test_smoothing_crosses_wrap_using_shortest_path(self) -> None:
        smoother = HeadPoseSmoother(alpha=0.5)
        smoother.update(HeadPose(yaw=179.0, solved=True))

        smoothed = smoother.update(HeadPose(yaw=-179.0, solved=True))

        self.assertAlmostEqual(abs(smoothed.yaw), 180.0)

    def test_unsolved_pose_resets_smoothing_history(self) -> None:
        smoother = HeadPoseSmoother(alpha=0.25)
        smoother.update(HeadPose(yaw=40.0, solved=True))
        smoother.update(HeadPose(solved=False))

        pose = smoother.update(HeadPose(yaw=-20.0, solved=True))

        self.assertEqual(pose.yaw, -20.0)


if __name__ == "__main__":
    unittest.main()
