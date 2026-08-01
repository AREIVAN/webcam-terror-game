from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from src.config.settings import FaceTrackerSettings
from src.vision.head_pose import HeadPoseSmoother, estimate_head_pose
from src.vision.model_assets import ensure_face_landmarker_model
from src.vision.vision_state import FaceStatus, FaceTrackingState, Landmark


class MediaPipeFaceTracker:
    def __init__(
        self,
        settings: FaceTrackerSettings,
        *,
        auto_download_model: bool = True,
    ) -> None:
        self._settings = settings
        self._model_path = Path(settings.model_path)
        ensure_face_landmarker_model(self._model_path, auto_download=auto_download_model)

        base_options = mp.tasks.BaseOptions(model_asset_path=str(self._model_path))
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=settings.min_face_detection_confidence,
            min_face_presence_confidence=settings.min_face_presence_confidence,
            min_tracking_confidence=settings.min_tracking_confidence,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._head_pose_smoother = HeadPoseSmoother(settings.head_pose_smoothing_alpha)
        self._last_timestamp_ms = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FaceTrackingState:
        timestamp_ms = max(timestamp_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        frame_height, frame_width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.face_landmarks:
            self._head_pose_smoother.reset()
            return FaceTrackingState(
                status=FaceStatus.NO_FACE,
                frame_width=frame_width,
                frame_height=frame_height,
                timestamp_ms=timestamp_ms,
            )

        landmarks = tuple(
            Landmark(index=index, x=point.x, y=point.y, z=point.z)
            for index, point in enumerate(result.face_landmarks[0])
        )
        head_pose = estimate_head_pose(
            landmarks,
            frame_width,
            frame_height,
            image_mirrored=self._settings.input_mirrored,
        )
        head_pose = self._head_pose_smoother.update(head_pose)

        return FaceTrackingState(
            status=FaceStatus.DETECTED,
            frame_width=frame_width,
            frame_height=frame_height,
            landmarks=landmarks,
            head_pose=head_pose,
            timestamp_ms=timestamp_ms,
        )

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> MediaPipeFaceTracker:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
