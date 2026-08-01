from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from src.application.attention_state import PlayerAttentionSnapshot
from src.game.camera_observation import (
    CameraObservationState,
    CameraWatchResolver,
)
from src.integration.gaze_camera_mapper import (
    CameraGrid2DConfig,
    map_gaze_to_camera,
)
from src.vision.vision_state import FaceTrackingState, GazeState


class FrameSource(Protocol):
    def read(self) -> Any: ...


class FaceProcessor(Protocol):
    def process(
        self,
        frame: Any,
        timestamp_ms: int,
    ) -> FaceTrackingState: ...


class GazeProcessor(Protocol):
    def process(self, face_state: FaceTrackingState) -> GazeState: ...


@dataclass(frozen=True)
class PlayerAttentionUpdate:
    snapshot: PlayerAttentionSnapshot
    frame: Any
    face_state: FaceTrackingState
    gaze_state: GazeState
    camera_observation: CameraObservationState


class PlayerAttentionService:
    """Run the shared capture-to-camera-observation pipeline once per frame."""

    def __init__(
        self,
        frame_source: FrameSource,
        face_processor: FaceProcessor,
        gaze_processor: GazeProcessor,
        camera_watch_resolver: CameraWatchResolver,
        *,
        min_confidence: float,
        calibration_status: str,
        gaze_thresholds: tuple[float, float],
        profile_version: int | None = None,
        profile_mirror: bool | None = None,
        camera_mapping_2d: CameraGrid2DConfig | None = None,
    ) -> None:
        if (
            camera_mapping_2d is not None
            and not isinstance(camera_mapping_2d, CameraGrid2DConfig)
        ):
            raise TypeError(
                "camera_mapping_2d must be CameraGrid2DConfig or None"
            )
        self._frame_source = frame_source
        self._face_processor = face_processor
        self._gaze_processor = gaze_processor
        self._camera_watch_resolver = camera_watch_resolver
        self._min_confidence = min_confidence
        self._calibration_status = calibration_status
        self._gaze_thresholds = gaze_thresholds
        self._profile_version = profile_version
        self._profile_mirror = profile_mirror
        self._camera_mapping_2d = camera_mapping_2d

    def update(self, timestamp_ms: int) -> PlayerAttentionUpdate:
        frame = self._frame_source.read()
        face_state = self._face_processor.process(frame, timestamp_ms)
        gaze_state = self._gaze_processor.process(face_state)
        camera_candidate = map_gaze_to_camera(
            face_state,
            gaze_state,
            min_confidence=self._min_confidence,
            mapping_2d=self._camera_mapping_2d,
        )
        camera_observation = self._camera_watch_resolver.update(
            camera_candidate.candidate_camera,
            observable=camera_candidate.observable,
            timestamp_ms=timestamp_ms,
        )
        snapshot = PlayerAttentionSnapshot(
            candidate_camera=camera_observation.candidate_camera,
            current_watched_camera=camera_observation.current_watched_camera,
            hold_elapsed_ms=camera_observation.hold_elapsed_ms,
            hold_progress=camera_observation.hold_progress,
            confirmation_ms=camera_observation.confirmation_ms,
            observable=camera_observation.observable,
            face_detected=face_state.face_detected,
            eyes_open=gaze_state.eyes_open,
            gaze_direction=gaze_state.direction.value,
            gaze_x=gaze_state.gaze_x,
            confidence=gaze_state.confidence,
            vision_fps=0.0,
            timestamp_ms=timestamp_ms,
            calibration_status=self._calibration_status,
            profile_version=self._profile_version,
            profile_mirror=self._profile_mirror,
            left_threshold=self._gaze_thresholds[0],
            right_threshold=self._gaze_thresholds[1],
            gaze_y=gaze_state.gaze_y,
        )
        return PlayerAttentionUpdate(
            snapshot=snapshot,
            frame=frame,
            face_state=face_state,
            gaze_state=gaze_state,
            camera_observation=camera_observation,
        )
