from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from statistics import fmean, median, pstdev
from typing import Mapping, Sequence

from src.config.settings import CalibrationSettings, GazeTrackerSettings
from src.vision.vision_state import FaceTrackingState, GazeState

LEGACY_CALIBRATION_PROFILE_VERSION = 1
CALIBRATION_PROFILE_VERSION = 2
GRID_CALIBRATION_PROFILE_SCHEMA = "gaze_calibration_3x3"
GRID_CALIBRATION_PROFILE_VERSION = 1


class CalibrationTarget(str, Enum):
    CENTER = "CENTER"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    UP = "UP"
    DOWN = "DOWN"


class GridCalibrationPoint(str, Enum):
    TOP_LEFT = "TOP_LEFT"
    TOP_CENTER = "TOP_CENTER"
    TOP_RIGHT = "TOP_RIGHT"
    MIDDLE_LEFT = "MIDDLE_LEFT"
    CENTER = "CENTER"
    MIDDLE_RIGHT = "MIDDLE_RIGHT"
    BOTTOM_LEFT = "BOTTOM_LEFT"
    BOTTOM_CENTER = "BOTTOM_CENTER"
    BOTTOM_RIGHT = "BOTTOM_RIGHT"

    @property
    def normalized_x(self) -> float:
        return _GRID_POINT_POSITIONS[self][0]

    @property
    def normalized_y(self) -> float:
        return _GRID_POINT_POSITIONS[self][1]


class CalibrationPhase(str, Enum):
    PREPARING = "PREPARING"
    SAMPLING = "SAMPLING"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"


class VerticalQualityStatus(str, Enum):
    READY = "READY"
    NOT_READY = "NOT_READY"


CALIBRATION_SEQUENCE = (
    CalibrationTarget.CENTER,
    CalibrationTarget.LEFT,
    CalibrationTarget.RIGHT,
    CalibrationTarget.UP,
    CalibrationTarget.DOWN,
)
HORIZONTAL_CALIBRATION_SEQUENCE = (
    CalibrationTarget.CENTER,
    CalibrationTarget.LEFT,
    CalibrationTarget.RIGHT,
)

_GRID_POINT_POSITIONS = {
    GridCalibrationPoint.TOP_LEFT: (0.0, 0.0),
    GridCalibrationPoint.TOP_CENTER: (0.5, 0.0),
    GridCalibrationPoint.TOP_RIGHT: (1.0, 0.0),
    GridCalibrationPoint.MIDDLE_LEFT: (0.0, 0.5),
    GridCalibrationPoint.CENTER: (0.5, 0.5),
    GridCalibrationPoint.MIDDLE_RIGHT: (1.0, 0.5),
    GridCalibrationPoint.BOTTOM_LEFT: (0.0, 1.0),
    GridCalibrationPoint.BOTTOM_CENTER: (0.5, 1.0),
    GridCalibrationPoint.BOTTOM_RIGHT: (1.0, 1.0),
}

GRID_CALIBRATION_SEQUENCE = (
    GridCalibrationPoint.CENTER,
    GridCalibrationPoint.TOP_LEFT,
    GridCalibrationPoint.TOP_CENTER,
    GridCalibrationPoint.TOP_RIGHT,
    GridCalibrationPoint.MIDDLE_LEFT,
    GridCalibrationPoint.MIDDLE_RIGHT,
    GridCalibrationPoint.BOTTOM_LEFT,
    GridCalibrationPoint.BOTTOM_CENTER,
    GridCalibrationPoint.BOTTOM_RIGHT,
)


class CalibrationError(ValueError):
    pass


@dataclass(frozen=True)
class TargetCalibration:
    target: CalibrationTarget
    sample_count: int
    gaze_x_mean: float
    gaze_x_stddev: float
    gaze_y_mean: float
    gaze_y_stddev: float
    head_yaw_mean: float | None
    head_pitch_mean: float | None


@dataclass(frozen=True)
class CalibrationProfile:
    version: int
    created_at_utc: str
    mirror: bool
    left_threshold: float
    right_threshold: float
    min_horizontal_separation: float
    targets: dict[CalibrationTarget, TargetCalibration]


@dataclass(frozen=True)
class GridCalibrationSample:
    gaze_x: float
    gaze_y: float
    confidence: float
    head_yaw: float | None = None
    head_pitch: float | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("gaze_x", self.gaze_x),
            ("gaze_y", self.gaze_y),
            ("confidence", self.confidence),
        ):
            if not _is_normalized_value(value):
                raise CalibrationError(f"{name} must be finite and in [0, 1]")
        for name, value in (
            ("head_yaw", self.head_yaw),
            ("head_pitch", self.head_pitch),
        ):
            if value is not None and not _is_finite_number(value):
                raise CalibrationError(f"{name} must be finite or null")


@dataclass(frozen=True)
class GridPointCalibration:
    point: GridCalibrationPoint
    raw_sample_count: int
    retained_sample_count: int
    gaze_x_center: float
    gaze_y_center: float
    gaze_x_mad: float
    gaze_y_mad: float
    head_yaw_center: float | None
    head_pitch_center: float | None

    @property
    def outlier_count(self) -> int:
        return self.raw_sample_count - self.retained_sample_count


@dataclass(frozen=True)
class GridCalibrationProfile:
    schema: str
    version: int
    created_at_utc: str
    mirror: bool
    min_axis_separation: float
    min_retained_samples: int
    outlier_mad_multiplier: float
    x_anchors: tuple[float, float, float]
    y_anchors: tuple[float, float, float]
    points: dict[GridCalibrationPoint, GridPointCalibration]


@dataclass(frozen=True)
class NormalizedGazePoint:
    x: float
    y: float


@dataclass(frozen=True)
class VerticalQualityReport:
    status: VerticalQualityStatus
    up_mean: float
    center_mean: float
    down_mean: float
    up_center_separation: float
    center_down_separation: float
    minimum_separation: float
    message: str

    @property
    def ready(self) -> bool:
        return self.status is VerticalQualityStatus.READY


@dataclass(frozen=True)
class VerticalGazeThresholds:
    """Two-row thresholds with an intentional ambiguous center band."""

    top_threshold: float | None
    bottom_threshold: float | None
    quality: VerticalQualityReport

    def __post_init__(self) -> None:
        if not isinstance(self.quality, VerticalQualityReport):
            raise CalibrationError(
                "vertical thresholds quality must be VerticalQualityReport"
            )
        if not self.quality.ready:
            if (
                self.top_threshold is not None
                or self.bottom_threshold is not None
            ):
                raise CalibrationError(
                    "NOT_READY vertical thresholds must not define boundaries"
                )
            return
        if (
            not _is_normalized_value(self.top_threshold)
            or not _is_normalized_value(self.bottom_threshold)
            or float(self.top_threshold) >= float(self.bottom_threshold)
        ):
            raise CalibrationError(
                "READY vertical thresholds must satisfy "
                "0 <= top < bottom <= 1"
            )

    @property
    def ready(self) -> bool:
        return self.quality.ready


@dataclass(frozen=True)
class CalibrationDiagnostics:
    target_results: dict[CalibrationTarget, TargetCalibration]
    horizontal_means: tuple[float, float, float] | None
    horizontal_separations: tuple[float, float] | None
    vertical_quality: VerticalQualityReport | None


@dataclass(frozen=True)
class CalibrationProgress:
    phase: CalibrationPhase
    target: CalibrationTarget | None
    target_index: int
    total_targets: int
    phase_progress: float
    accepted_samples: int
    minimum_samples: int
    sample_valid: bool
    confidence: float
    message: str
    ready_to_sample: bool = False
    error: str | None = None
    diagnostics: CalibrationDiagnostics | None = None

    @property
    def complete(self) -> bool:
        return self.phase is CalibrationPhase.COMPLETE

    @property
    def failed(self) -> bool:
        return self.phase is CalibrationPhase.FAILED


@dataclass(frozen=True)
class GridCalibrationProgress:
    phase: CalibrationPhase
    target: GridCalibrationPoint | None
    target_index: int
    total_targets: int
    phase_progress: float
    accepted_samples: int
    minimum_samples: int
    sample_valid: bool
    confidence: float
    message: str
    ready_to_sample: bool = False
    error: str | None = None
    point_results: dict[GridCalibrationPoint, GridPointCalibration] | None = None

    @property
    def complete(self) -> bool:
        return self.phase is CalibrationPhase.COMPLETE

    @property
    def failed(self) -> bool:
        return self.phase is CalibrationPhase.FAILED

    @property
    def paused(self) -> bool:
        return not self.sample_valid


@dataclass(frozen=True)
class _CalibrationSample:
    gaze_x: float
    gaze_y: float
    head_yaw: float | None
    head_pitch: float | None


class CalibrationSession:
    """Timestamp-driven calibration state machine over abstract vision states."""

    def __init__(
        self,
        settings: CalibrationSettings,
        *,
        mirror: bool = True,
        sequence: Sequence[CalibrationTarget] = CALIBRATION_SEQUENCE,
    ) -> None:
        _validate_settings(settings)
        if not isinstance(mirror, bool):
            raise ValueError("mirror must be a boolean")
        self._sequence = _validate_calibration_sequence(sequence)
        self._strict_sample_gate = (
            self._sequence == HORIZONTAL_CALIBRATION_SEQUENCE
        )
        self._settings = settings
        self._mirror = mirror
        self.restart()

    @property
    def profile(self) -> CalibrationProfile | None:
        return self._profile

    @property
    def current_target(self) -> CalibrationTarget | None:
        if self._target_index >= len(self._sequence):
            return None
        return self._sequence[self._target_index]

    @property
    def can_retry_failed_target(self) -> bool:
        return (
            self._phase is CalibrationPhase.FAILED
            and self._sequence == HORIZONTAL_CALIBRATION_SEQUENCE
        )

    @property
    def diagnostics(self) -> CalibrationDiagnostics:
        return _build_diagnostics(
            self._target_results,
            min_separation=self._settings.min_horizontal_separation,
        )

    def restart(self) -> None:
        self._phase = CalibrationPhase.PREPARING
        self._target_index = 0
        self._phase_elapsed_ms = 0
        self._last_timestamp_ms: int | None = None
        self._previous_sample_valid = False
        self._ready_to_sample = False
        self._samples: list[_CalibrationSample] = []
        self._target_results: dict[CalibrationTarget, TargetCalibration] = {}
        self._profile: CalibrationProfile | None = None
        self._error: str | None = None

    def retry_failed_target(self) -> CalibrationTarget | None:
        """Retry only the horizontal point responsible for a failed profile."""
        if not self.can_retry_failed_target:
            return None
        diagnostics = self.diagnostics
        horizontal = diagnostics.horizontal_means
        separations = diagnostics.horizontal_separations
        if horizontal is None or separations is None:
            return None
        if horizontal[0] >= horizontal[1] or separations[0] < self._settings.min_horizontal_separation:
            target = CalibrationTarget.LEFT
        else:
            target = CalibrationTarget.RIGHT
        self._target_index = self._sequence.index(target)
        self._target_results.pop(target, None)
        self._phase = CalibrationPhase.PREPARING
        self._phase_elapsed_ms = 0
        self._last_timestamp_ms = None
        self._previous_sample_valid = False
        self._ready_to_sample = False
        self._samples = []
        self._profile = None
        self._error = None
        return target

    def update(
        self,
        face_state: FaceTrackingState,
        gaze_state: GazeState,
        timestamp_ms: int,
    ) -> CalibrationProgress:
        if self._phase in (CalibrationPhase.COMPLETE, CalibrationPhase.FAILED):
            return self._progress(False, gaze_state.confidence)
        if self._last_timestamp_ms is not None and timestamp_ms < self._last_timestamp_ms:
            raise ValueError("timestamp_ms must be monotonic")

        sample = _sample_from_states(
            face_state,
            gaze_state,
            min_confidence=self._settings.min_confidence,
        )
        sample_valid = sample is not None
        delta_ms = (
            0
            if self._last_timestamp_ms is None
            else timestamp_ms - self._last_timestamp_ms
        )
        self._last_timestamp_ms = timestamp_ms

        stable_valid = sample_valid and self._previous_sample_valid
        if stable_valid:
            self._phase_elapsed_ms += delta_ms

        if self._phase is CalibrationPhase.PREPARING:
            if (
                stable_valid
                and self._phase_elapsed_ms >= self._settings.preparation_duration_ms
            ):
                self._phase = CalibrationPhase.SAMPLING
                self._phase_elapsed_ms = 0
                self._samples = []
                self._previous_sample_valid = False
                self._ready_to_sample = False
            else:
                self._previous_sample_valid = sample_valid
                self._ready_to_sample = False
        elif self._phase is CalibrationPhase.SAMPLING:
            self._ready_to_sample = (
                stable_valid if self._strict_sample_gate else sample_valid
            )
            self._previous_sample_valid = sample_valid
        if (
            self._phase is CalibrationPhase.SAMPLING
            and self._ready_to_sample
            and sample is not None
        ):
            self._samples.append(sample)
            if (
                self._phase_elapsed_ms >= self._settings.sampling_duration_ms
                and len(self._samples) >= self._settings.min_samples_per_target
            ):
                self._finish_target()

        return self._progress(sample_valid, gaze_state.confidence)

    def _finish_target(self) -> None:
        target = self._sequence[self._target_index]
        self._target_results[target] = _summarize_target(target, self._samples)
        self._target_index += 1

        if self._target_index < len(self._sequence):
            self._phase = CalibrationPhase.PREPARING
            self._phase_elapsed_ms = 0
            self._samples = []
            self._previous_sample_valid = False
            self._ready_to_sample = False
            return

        try:
            self._ready_to_sample = False
            self._profile = build_calibration_profile(
                self._target_results,
                min_horizontal_separation=self._settings.min_horizontal_separation,
                mirror=self._mirror,
            )
            self._phase = CalibrationPhase.COMPLETE
        except CalibrationError as error:
            self._phase = CalibrationPhase.FAILED
            self._error = str(error)

    def _progress(
        self,
        sample_valid: bool,
        confidence: float,
    ) -> CalibrationProgress:
        target = (
            self._sequence[self._target_index]
            if self._target_index < len(self._sequence)
            else None
        )
        duration_ms = (
            self._settings.preparation_duration_ms
            if self._phase is CalibrationPhase.PREPARING
            else self._settings.sampling_duration_ms
        )
        phase_progress = (
            min(1.0, self._phase_elapsed_ms / duration_ms)
            if duration_ms > 0
            and self._phase in (CalibrationPhase.PREPARING, CalibrationPhase.SAMPLING)
            else float(self._phase is CalibrationPhase.COMPLETE)
        )
        return CalibrationProgress(
            phase=self._phase,
            target=target,
            target_index=min(self._target_index, len(self._sequence) - 1),
            total_targets=len(self._sequence),
            phase_progress=phase_progress,
            accepted_samples=len(self._samples),
            minimum_samples=self._settings.min_samples_per_target,
            sample_valid=sample_valid,
            confidence=confidence,
            message=self._message(sample_valid),
            ready_to_sample=self._ready_to_sample,
            error=self._error,
            diagnostics=self.diagnostics,
        )

    def _message(self, sample_valid: bool) -> str:
        if self._phase is CalibrationPhase.COMPLETE:
            return "Calibration complete"
        if self._phase is CalibrationPhase.FAILED:
            return "Calibration failed; press R to repeat"
        if not sample_valid:
            return "Paused: keep face visible, eyes open and gaze stable"
        if self._phase is CalibrationPhase.PREPARING:
            return "Hold your gaze on the target"
        if (
            self._phase_elapsed_ms >= self._settings.sampling_duration_ms
            and len(self._samples) < self._settings.min_samples_per_target
        ):
            return "Keep looking: more valid samples are required"
        return "Collecting valid samples"


class GridCalibrationSession:
    """Timestamp-driven 3x3 calibration over the existing abstract states."""

    def __init__(
        self,
        settings: CalibrationSettings,
        *,
        mirror: bool = True,
        outlier_mad_multiplier: float = 3.5,
    ) -> None:
        _validate_settings(settings)
        _validate_grid_build_settings(
            min_axis_separation=settings.min_horizontal_separation,
            min_retained_samples=settings.min_samples_per_target,
            outlier_mad_multiplier=outlier_mad_multiplier,
            mirror=mirror,
        )
        self._settings = settings
        self._mirror = mirror
        self._outlier_mad_multiplier = float(outlier_mad_multiplier)
        self.restart()

    @property
    def profile(self) -> GridCalibrationProfile | None:
        return self._profile

    @property
    def current_target(self) -> GridCalibrationPoint | None:
        if self._target_index >= len(GRID_CALIBRATION_SEQUENCE):
            return None
        return GRID_CALIBRATION_SEQUENCE[self._target_index]

    @property
    def point_results(
        self,
    ) -> dict[GridCalibrationPoint, GridPointCalibration]:
        return dict(self._point_results)

    @property
    def ready_to_sample(self) -> bool:
        return self._ready_to_sample

    def restart(self) -> None:
        self._phase = CalibrationPhase.PREPARING
        self._target_index = 0
        self._phase_elapsed_ms = 0
        self._last_timestamp_ms: int | None = None
        self._previous_sample_valid = False
        self._ready_to_sample = False
        self._samples: list[GridCalibrationSample] = []
        self._point_results: dict[
            GridCalibrationPoint,
            GridPointCalibration,
        ] = {}
        self._samples_by_point: dict[
            GridCalibrationPoint,
            list[GridCalibrationSample],
        ] = {}
        self._profile: GridCalibrationProfile | None = None
        self._error: str | None = None

    def update(
        self,
        face_state: FaceTrackingState,
        gaze_state: GazeState,
        timestamp_ms: int,
    ) -> GridCalibrationProgress:
        if self._phase in (CalibrationPhase.COMPLETE, CalibrationPhase.FAILED):
            return self._progress(False, gaze_state.confidence)
        _validate_calibration_timestamp(timestamp_ms, self._last_timestamp_ms)

        sample = grid_sample_from_states(
            face_state,
            gaze_state,
            min_confidence=self._settings.min_confidence,
        )
        sample_valid = sample is not None
        previous_sample_valid = self._previous_sample_valid
        stable_valid = sample_valid and previous_sample_valid
        delta_ms = (
            0
            if self._last_timestamp_ms is None
            else timestamp_ms - self._last_timestamp_ms
        )
        self._last_timestamp_ms = timestamp_ms
        if stable_valid:
            self._phase_elapsed_ms += delta_ms

        if self._phase is CalibrationPhase.PREPARING:
            if (
                stable_valid
                and self._phase_elapsed_ms
                >= self._settings.preparation_duration_ms
            ):
                self._phase = CalibrationPhase.SAMPLING
                self._phase_elapsed_ms = 0
                self._samples = []
                self._previous_sample_valid = False
                self._ready_to_sample = False
            else:
                self._previous_sample_valid = sample_valid
                self._ready_to_sample = False
        elif self._phase is CalibrationPhase.SAMPLING:
            self._ready_to_sample = stable_valid
            self._previous_sample_valid = sample_valid
        if (
            self._phase is CalibrationPhase.SAMPLING
            and self._ready_to_sample
            and sample is not None
        ):
            self._samples.append(sample)
            if (
                self._phase_elapsed_ms >= self._settings.sampling_duration_ms
                and len(self._samples) >= self._settings.min_samples_per_target
            ):
                self._try_finish_target()
            if self._phase is not CalibrationPhase.SAMPLING:
                self._ready_to_sample = False
        return self._progress(sample_valid, gaze_state.confidence)

    def _try_finish_target(self) -> None:
        target = GRID_CALIBRATION_SEQUENCE[self._target_index]
        result = summarize_grid_samples(
            target,
            self._samples,
            outlier_mad_multiplier=self._outlier_mad_multiplier,
        )
        if (
            result.retained_sample_count
            < self._settings.min_samples_per_target
        ):
            return
        self._point_results[target] = result
        self._samples_by_point[target] = list(self._samples)
        self._target_index += 1
        if self._target_index < len(GRID_CALIBRATION_SEQUENCE):
            self._phase = CalibrationPhase.PREPARING
            self._phase_elapsed_ms = 0
            self._samples = []
            self._previous_sample_valid = False
            return
        try:
            self._profile = build_grid_calibration_profile(
                self._samples_by_point,
                min_axis_separation=self._settings.min_horizontal_separation,
                min_retained_samples=self._settings.min_samples_per_target,
                outlier_mad_multiplier=self._outlier_mad_multiplier,
                mirror=self._mirror,
            )
            self._phase = CalibrationPhase.COMPLETE
        except CalibrationError as error:
            self._phase = CalibrationPhase.FAILED
            self._error = str(error)

    def _progress(
        self,
        sample_valid: bool,
        confidence: float,
    ) -> GridCalibrationProgress:
        target = self.current_target
        duration_ms = (
            self._settings.preparation_duration_ms
            if self._phase is CalibrationPhase.PREPARING
            else self._settings.sampling_duration_ms
        )
        phase_progress = (
            min(1.0, self._phase_elapsed_ms / duration_ms)
            if duration_ms > 0
            and self._phase
            in (CalibrationPhase.PREPARING, CalibrationPhase.SAMPLING)
            else float(self._phase is CalibrationPhase.COMPLETE)
        )
        return GridCalibrationProgress(
            phase=self._phase,
            target=target,
            target_index=min(
                self._target_index,
                len(GRID_CALIBRATION_SEQUENCE) - 1,
            ),
            total_targets=len(GRID_CALIBRATION_SEQUENCE),
            phase_progress=phase_progress,
            accepted_samples=len(self._samples),
            minimum_samples=self._settings.min_samples_per_target,
            sample_valid=sample_valid,
            confidence=confidence,
            message=self._message(sample_valid, self._ready_to_sample),
            ready_to_sample=self._ready_to_sample,
            error=self._error,
            point_results=self.point_results,
        )

    def _message(
        self,
        sample_valid: bool,
        ready_to_sample: bool,
    ) -> str:
        if self._phase is CalibrationPhase.COMPLETE:
            return "3x3 calibration complete"
        if self._phase is CalibrationPhase.FAILED:
            return "3x3 calibration failed; press R to repeat"
        if not sample_valid:
            return "Paused: keep face visible, eyes open and gaze stable"
        if self._phase is CalibrationPhase.PREPARING:
            return "Hold your gaze on the highlighted grid point"
        if not ready_to_sample:
            return "Stabilizing: hold steady until the target turns green"
        if (
            self._phase_elapsed_ms >= self._settings.sampling_duration_ms
            and len(self._samples) >= self._settings.min_samples_per_target
        ):
            return "Keep looking: robust filtering needs more samples"
        return "Collecting valid 3x3 samples"


def build_calibration_profile(
    targets: Mapping[CalibrationTarget, TargetCalibration],
    *,
    min_horizontal_separation: float,
    mirror: bool = True,
    created_at_utc: str | None = None,
) -> CalibrationProfile:
    if not isinstance(mirror, bool):
        raise CalibrationError("mirror must be a boolean")
    left_threshold, right_threshold = _derive_horizontal_thresholds(
        targets,
        min_horizontal_separation=min_horizontal_separation,
    )
    profile = CalibrationProfile(
        version=CALIBRATION_PROFILE_VERSION,
        created_at_utc=created_at_utc or _utc_now_iso(),
        mirror=mirror,
        left_threshold=left_threshold,
        right_threshold=right_threshold,
        min_horizontal_separation=min_horizontal_separation,
        targets=dict(targets),
    )
    validate_calibration_profile(profile)
    return profile


def grid_sample_from_states(
    face_state: FaceTrackingState,
    gaze_state: GazeState,
    *,
    min_confidence: float,
) -> GridCalibrationSample | None:
    """Adapt the existing abstract vision states into one grid sample."""

    if not _is_normalized_value(min_confidence):
        raise CalibrationError("min_confidence must be finite and in [0, 1]")
    sample = _sample_from_states(
        face_state,
        gaze_state,
        min_confidence=min_confidence,
    )
    if sample is None:
        return None
    return GridCalibrationSample(
        gaze_x=sample.gaze_x,
        gaze_y=sample.gaze_y,
        confidence=float(gaze_state.confidence),
        head_yaw=sample.head_yaw,
        head_pitch=sample.head_pitch,
    )


def summarize_grid_samples(
    point: GridCalibrationPoint,
    samples: Sequence[GridCalibrationSample],
    *,
    outlier_mad_multiplier: float = 3.5,
) -> GridPointCalibration:
    """Summarize one point after joint x/y median-absolute-deviation filtering."""

    if not isinstance(point, GridCalibrationPoint):
        raise CalibrationError("point must be GridCalibrationPoint")
    if (
        not _is_finite_number(outlier_mad_multiplier)
        or outlier_mad_multiplier <= 0.0
    ):
        raise CalibrationError("outlier_mad_multiplier must be positive")
    if not isinstance(samples, Sequence) or not samples:
        raise CalibrationError(f"{point.value} requires at least one sample")
    if any(not isinstance(sample, GridCalibrationSample) for sample in samples):
        raise CalibrationError("samples must contain GridCalibrationSample values")

    gaze_x_values = [sample.gaze_x for sample in samples]
    gaze_y_values = [sample.gaze_y for sample in samples]
    initial_x = float(median(gaze_x_values))
    initial_y = float(median(gaze_y_values))
    initial_x_mad = _median_absolute_deviation(gaze_x_values, initial_x)
    initial_y_mad = _median_absolute_deviation(gaze_y_values, initial_y)
    x_limit = outlier_mad_multiplier * max(initial_x_mad, 1e-6)
    y_limit = outlier_mad_multiplier * max(initial_y_mad, 1e-6)
    retained = [
        sample
        for sample in samples
        if abs(sample.gaze_x - initial_x) <= x_limit
        and abs(sample.gaze_y - initial_y) <= y_limit
    ]
    if not retained:
        raise CalibrationError(f"{point.value} rejected every sample")

    retained_x = [sample.gaze_x for sample in retained]
    retained_y = [sample.gaze_y for sample in retained]
    gaze_x_center = float(median(retained_x))
    gaze_y_center = float(median(retained_y))
    yaw_values = [
        sample.head_yaw for sample in retained if sample.head_yaw is not None
    ]
    pitch_values = [
        sample.head_pitch for sample in retained if sample.head_pitch is not None
    ]
    result = GridPointCalibration(
        point=point,
        raw_sample_count=len(samples),
        retained_sample_count=len(retained),
        gaze_x_center=gaze_x_center,
        gaze_y_center=gaze_y_center,
        gaze_x_mad=_median_absolute_deviation(retained_x, gaze_x_center),
        gaze_y_mad=_median_absolute_deviation(retained_y, gaze_y_center),
        head_yaw_center=float(median(yaw_values)) if yaw_values else None,
        head_pitch_center=float(median(pitch_values)) if pitch_values else None,
    )
    _validate_grid_point_calibration(result)
    return result


def build_grid_calibration_profile(
    samples_by_point: Mapping[
        GridCalibrationPoint,
        Sequence[GridCalibrationSample],
    ],
    *,
    min_axis_separation: float,
    min_retained_samples: int,
    outlier_mad_multiplier: float = 3.5,
    mirror: bool = True,
    created_at_utc: str | None = None,
) -> GridCalibrationProfile:
    """Build a standalone 3x3 profile without changing legacy profile v2."""

    _validate_grid_build_settings(
        min_axis_separation=min_axis_separation,
        min_retained_samples=min_retained_samples,
        outlier_mad_multiplier=outlier_mad_multiplier,
        mirror=mirror,
    )
    if not isinstance(samples_by_point, Mapping):
        raise CalibrationError("samples_by_point must be a mapping")
    missing = [
        point.value
        for point in GRID_CALIBRATION_SEQUENCE
        if point not in samples_by_point
    ]
    if missing:
        raise CalibrationError(f"missing grid points: {', '.join(missing)}")
    unexpected = [
        repr(point)
        for point in samples_by_point
        if not isinstance(point, GridCalibrationPoint)
    ]
    if unexpected:
        raise CalibrationError(f"unexpected grid points: {', '.join(unexpected)}")

    points = {
        point: summarize_grid_samples(
            point,
            samples_by_point[point],
            outlier_mad_multiplier=outlier_mad_multiplier,
        )
        for point in GRID_CALIBRATION_SEQUENCE
    }
    insufficient = [
        point.value
        for point, result in points.items()
        if result.retained_sample_count < min_retained_samples
    ]
    if insufficient:
        raise CalibrationError(
            "insufficient retained samples for grid points: "
            + ", ".join(insufficient)
        )

    return _build_grid_profile_from_results(
        points,
        min_axis_separation=min_axis_separation,
        min_retained_samples=min_retained_samples,
        outlier_mad_multiplier=outlier_mad_multiplier,
        mirror=mirror,
        created_at_utc=created_at_utc,
    )


def _build_grid_profile_from_results(
    points: Mapping[GridCalibrationPoint, GridPointCalibration],
    *,
    min_axis_separation: float,
    min_retained_samples: int,
    outlier_mad_multiplier: float,
    mirror: bool,
    created_at_utc: str | None = None,
) -> GridCalibrationProfile:
    x_anchors, y_anchors = _derive_grid_anchors(points)
    _validate_grid_anchors(
        x_anchors,
        y_anchors,
        min_axis_separation=min_axis_separation,
    )
    profile = GridCalibrationProfile(
        schema=GRID_CALIBRATION_PROFILE_SCHEMA,
        version=GRID_CALIBRATION_PROFILE_VERSION,
        created_at_utc=created_at_utc or _utc_now_iso(),
        mirror=mirror,
        min_axis_separation=float(min_axis_separation),
        min_retained_samples=min_retained_samples,
        outlier_mad_multiplier=float(outlier_mad_multiplier),
        x_anchors=x_anchors,
        y_anchors=y_anchors,
        points=dict(points),
    )
    validate_grid_calibration_profile(profile)
    return profile


def validate_grid_calibration_profile(profile: GridCalibrationProfile) -> None:
    if not isinstance(profile, GridCalibrationProfile):
        raise CalibrationError("profile must be GridCalibrationProfile")
    if profile.schema != GRID_CALIBRATION_PROFILE_SCHEMA:
        raise CalibrationError(f"unsupported grid profile schema: {profile.schema!r}")
    if (
        not isinstance(profile.version, int)
        or isinstance(profile.version, bool)
        or profile.version != GRID_CALIBRATION_PROFILE_VERSION
    ):
        raise CalibrationError(
            f"unsupported grid profile version: {profile.version!r}"
        )
    if not isinstance(profile.created_at_utc, str) or not profile.created_at_utc:
        raise CalibrationError("created_at_utc must be a non-empty string")
    _validate_grid_build_settings(
        min_axis_separation=profile.min_axis_separation,
        min_retained_samples=profile.min_retained_samples,
        outlier_mad_multiplier=profile.outlier_mad_multiplier,
        mirror=profile.mirror,
    )
    if not isinstance(profile.points, Mapping):
        raise CalibrationError("points must be a mapping")
    expected = set(GRID_CALIBRATION_SEQUENCE)
    if set(profile.points) != expected:
        raise CalibrationError("grid profile must contain exactly nine grid points")
    for point in GRID_CALIBRATION_SEQUENCE:
        result = profile.points[point]
        if not isinstance(result, GridPointCalibration):
            raise CalibrationError(
                f"{point.value} calibration must be GridPointCalibration"
            )
        if result.point is not point:
            raise CalibrationError(f"grid point key does not match {point.value}")
        _validate_grid_point_calibration(result)
        if result.retained_sample_count < profile.min_retained_samples:
            raise CalibrationError(
                f"{point.value} has fewer than min_retained_samples"
            )

    expected_x, expected_y = _derive_grid_anchors(profile.points)
    _validate_grid_anchors(
        profile.x_anchors,
        profile.y_anchors,
        min_axis_separation=profile.min_axis_separation,
    )
    if not _anchors_close(profile.x_anchors, expected_x):
        raise CalibrationError("stored x_anchors do not match grid point centers")
    if not _anchors_close(profile.y_anchors, expected_y):
        raise CalibrationError("stored y_anchors do not match grid point centers")


def map_grid_gaze_to_normalized(
    profile: GridCalibrationProfile,
    gaze_x: float,
    gaze_y: float,
    *,
    input_mirrored: bool | None = None,
) -> NormalizedGazePoint:
    """Piecewise-linear mapping from calibrated gaze space to screen space."""

    validate_grid_calibration_profile(profile)
    if not _is_normalized_value(gaze_x) or not _is_normalized_value(gaze_y):
        raise CalibrationError("gaze_x and gaze_y must be finite and in [0, 1]")
    if input_mirrored is not None:
        if not isinstance(input_mirrored, bool):
            raise CalibrationError("input_mirrored must be boolean or null")
        if input_mirrored is not profile.mirror:
            raise CalibrationError(
                "input mirror convention does not match grid profile mirror"
            )
    return NormalizedGazePoint(
        x=_piecewise_normalize(float(gaze_x), profile.x_anchors),
        y=_piecewise_normalize(float(gaze_y), profile.y_anchors),
    )


def serialize_grid_calibration_profile(profile: GridCalibrationProfile) -> str:
    validate_grid_calibration_profile(profile)
    try:
        return json.dumps(
            _grid_profile_to_dict(profile),
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise CalibrationError(f"could not serialize grid profile: {error}") from error


def deserialize_grid_calibration_profile(payload: str) -> GridCalibrationProfile:
    if not isinstance(payload, str):
        raise CalibrationError("grid profile payload must be a string")
    try:
        data = json.loads(payload, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as error:
        raise CalibrationError(f"could not parse grid profile: {error}") from error
    return _grid_profile_from_dict(data)


def validate_calibration_profile(profile: CalibrationProfile) -> None:
    if (
        not isinstance(profile.version, int)
        or isinstance(profile.version, bool)
        or profile.version != CALIBRATION_PROFILE_VERSION
    ):
        raise CalibrationError(
            f"unsupported calibration profile version: {profile.version!r}"
        )
    if not isinstance(profile.created_at_utc, str) or not profile.created_at_utc:
        raise CalibrationError("created_at_utc must be a non-empty string")
    if not isinstance(profile.mirror, bool):
        raise CalibrationError("mirror must be a boolean")

    left_threshold, right_threshold = _derive_horizontal_thresholds(
        profile.targets,
        min_horizontal_separation=profile.min_horizontal_separation,
    )
    _validate_thresholds(profile.left_threshold, profile.right_threshold)
    if not math.isclose(profile.left_threshold, left_threshold, abs_tol=1e-9):
        raise CalibrationError("stored left_threshold does not match target means")
    if not math.isclose(profile.right_threshold, right_threshold, abs_tol=1e-9):
        raise CalibrationError("stored right_threshold does not match target means")


def apply_profile_to_gaze_settings(
    settings: GazeTrackerSettings,
    profile: CalibrationProfile,
) -> GazeTrackerSettings:
    validate_calibration_profile(profile)
    return replace(
        settings,
        left_threshold=profile.left_threshold,
        right_threshold=profile.right_threshold,
    )


def evaluate_vertical_quality(
    targets: Mapping[CalibrationTarget, TargetCalibration],
    *,
    min_separation: float,
) -> VerticalQualityReport:
    if not _is_finite_number(min_separation) or min_separation <= 0.0:
        raise CalibrationError("vertical quality min_separation must be positive")
    required = (
        CalibrationTarget.UP,
        CalibrationTarget.CENTER,
        CalibrationTarget.DOWN,
    )
    missing = [target.value for target in required if target not in targets]
    if missing:
        raise CalibrationError(
            f"missing vertical calibration targets: {', '.join(missing)}"
        )

    up_mean = targets[CalibrationTarget.UP].gaze_y_mean
    center_mean = targets[CalibrationTarget.CENTER].gaze_y_mean
    down_mean = targets[CalibrationTarget.DOWN].gaze_y_mean
    for name, value in (
        ("UP", up_mean),
        ("CENTER", center_mean),
        ("DOWN", down_mean),
    ):
        if not _is_normalized_value(value):
            raise CalibrationError(f"vertical {name} mean must be in [0, 1]")

    up_center_separation = center_mean - up_mean
    center_down_separation = down_mean - center_mean
    ordered = up_mean < center_mean < down_mean
    separated = (
        up_center_separation >= min_separation
        and center_down_separation >= min_separation
    )
    ready = ordered and separated
    if not ordered:
        message = (
            "Expected UP < CENTER < DOWN for top-to-bottom gaze_y coordinates"
        )
    elif not separated:
        message = "Vertical target separation is below the required minimum"
    else:
        message = "Vertical signal order and separation are usable"

    return VerticalQualityReport(
        status=(
            VerticalQualityStatus.READY
            if ready
            else VerticalQualityStatus.NOT_READY
        ),
        up_mean=up_mean,
        center_mean=center_mean,
        down_mean=down_mean,
        up_center_separation=up_center_separation,
        center_down_separation=center_down_separation,
        minimum_separation=min_separation,
        message=message,
    )


def derive_vertical_gaze_thresholds(
    profile: CalibrationProfile,
    *,
    min_vertical_separation: float | None = None,
) -> VerticalGazeThresholds:
    """Derive inclusive top/bottom bands from UP/CENTER/DOWN calibration."""

    validate_calibration_profile(profile)
    separation = (
        profile.min_horizontal_separation
        if min_vertical_separation is None
        else min_vertical_separation
    )
    quality = evaluate_vertical_quality(
        profile.targets,
        min_separation=separation,
    )
    if not quality.ready:
        return VerticalGazeThresholds(
            top_threshold=None,
            bottom_threshold=None,
            quality=quality,
        )
    return VerticalGazeThresholds(
        top_threshold=(quality.up_mean + quality.center_mean) / 2.0,
        bottom_threshold=(
            quality.center_mean + quality.down_mean
        )
        / 2.0,
        quality=quality,
    )


def _sample_from_states(
    face_state: FaceTrackingState,
    gaze_state: GazeState,
    *,
    min_confidence: float,
) -> _CalibrationSample | None:
    normalized_values = (
        gaze_state.gaze_x,
        gaze_state.gaze_y,
        gaze_state.left_eye_ratio,
        gaze_state.right_eye_ratio,
    )
    if (
        not face_state.face_detected
        or not gaze_state.face_detected
        or not gaze_state.eyes_open
        or not _is_normalized_value(gaze_state.confidence)
        or gaze_state.confidence < min_confidence
        or any(not _is_normalized_value(value) for value in normalized_values)
    ):
        return None

    pose = face_state.head_pose
    head_yaw = pose.yaw if pose.solved and math.isfinite(pose.yaw) else None
    head_pitch = pose.pitch if pose.solved and math.isfinite(pose.pitch) else None
    return _CalibrationSample(
        gaze_x=float(gaze_state.gaze_x),
        gaze_y=float(gaze_state.gaze_y),
        head_yaw=head_yaw,
        head_pitch=head_pitch,
    )


def _summarize_target(
    target: CalibrationTarget,
    samples: list[_CalibrationSample],
) -> TargetCalibration:
    gaze_x_values = [sample.gaze_x for sample in samples]
    gaze_y_values = [sample.gaze_y for sample in samples]
    yaw_values = [
        sample.head_yaw for sample in samples if sample.head_yaw is not None
    ]
    pitch_values = [
        sample.head_pitch for sample in samples if sample.head_pitch is not None
    ]
    return TargetCalibration(
        target=target,
        sample_count=len(samples),
        gaze_x_mean=fmean(gaze_x_values),
        gaze_x_stddev=pstdev(gaze_x_values),
        gaze_y_mean=fmean(gaze_y_values),
        gaze_y_stddev=pstdev(gaze_y_values),
        head_yaw_mean=fmean(yaw_values) if yaw_values else None,
        head_pitch_mean=fmean(pitch_values) if pitch_values else None,
    )


def _build_diagnostics(
    targets: Mapping[CalibrationTarget, TargetCalibration],
    *,
    min_separation: float,
) -> CalibrationDiagnostics:
    horizontal_targets = (
        CalibrationTarget.LEFT,
        CalibrationTarget.CENTER,
        CalibrationTarget.RIGHT,
    )
    if all(target in targets for target in horizontal_targets):
        horizontal_means = tuple(
            targets[target].gaze_x_mean for target in horizontal_targets
        )
        horizontal_separations = (
            horizontal_means[1] - horizontal_means[0],
            horizontal_means[2] - horizontal_means[1],
        )
    else:
        horizontal_means = None
        horizontal_separations = None

    vertical_targets = (
        CalibrationTarget.UP,
        CalibrationTarget.CENTER,
        CalibrationTarget.DOWN,
    )
    vertical_quality = (
        evaluate_vertical_quality(targets, min_separation=min_separation)
        if all(target in targets for target in vertical_targets)
        else None
    )
    return CalibrationDiagnostics(
        target_results=dict(targets),
        horizontal_means=horizontal_means,
        horizontal_separations=horizontal_separations,
        vertical_quality=vertical_quality,
    )


def _derive_horizontal_thresholds(
    targets: Mapping[CalibrationTarget, TargetCalibration],
    *,
    min_horizontal_separation: float,
) -> tuple[float, float]:
    if (
        not _is_finite_number(min_horizontal_separation)
        or not 0.0 < min_horizontal_separation < 0.5
    ):
        raise CalibrationError("min_horizontal_separation must be in (0, 0.5)")
    if not isinstance(targets, Mapping):
        raise CalibrationError("targets must be a mapping")
    if any(not isinstance(target, CalibrationTarget) for target in targets):
        raise CalibrationError("target keys must be CalibrationTarget values")
    required = HORIZONTAL_CALIBRATION_SEQUENCE
    missing = [target.value for target in required if target not in targets]
    if missing:
        raise CalibrationError(f"missing calibration targets: {', '.join(missing)}")
    unexpected = [target.value for target in targets if target not in CALIBRATION_SEQUENCE]
    if unexpected:
        raise CalibrationError(
            f"unexpected calibration targets: {', '.join(unexpected)}"
        )
    if set(targets) not in (
        set(HORIZONTAL_CALIBRATION_SEQUENCE),
        set(CALIBRATION_SEQUENCE),
    ):
        raise CalibrationError(
            "calibration targets must contain LEFT/CENTER/RIGHT, "
            "optionally with UP/DOWN"
        )
    for target in targets:
        calibration = targets[target]
        if not isinstance(calibration, TargetCalibration):
            raise CalibrationError(
                f"{target.value} calibration must be TargetCalibration"
            )
        if calibration.target is not target:
            raise CalibrationError(
                f"target key {target.value} does not match "
                f"{calibration.target.value}"
            )
        _validate_target_calibration(calibration)

    left_mean = targets[CalibrationTarget.LEFT].gaze_x_mean
    center_mean = targets[CalibrationTarget.CENTER].gaze_x_mean
    right_mean = targets[CalibrationTarget.RIGHT].gaze_x_mean
    if not left_mean < center_mean < right_mean:
        raise CalibrationError(
            "horizontal target means must satisfy LEFT < CENTER < RIGHT"
        )
    if (
        center_mean - left_mean < min_horizontal_separation
        or right_mean - center_mean < min_horizontal_separation
    ):
        raise CalibrationError(
            "horizontal target means do not meet minimum separation "
            f"{min_horizontal_separation:.3f}"
        )
    return (
        (left_mean + center_mean) / 2.0,
        (center_mean + right_mean) / 2.0,
    )


def _validate_calibration_sequence(
    sequence: Sequence[CalibrationTarget],
) -> tuple[CalibrationTarget, ...]:
    normalized = tuple(sequence)
    if not normalized or len(set(normalized)) != len(normalized):
        raise ValueError("calibration sequence must contain unique targets")
    if set(normalized) not in (
        set(HORIZONTAL_CALIBRATION_SEQUENCE),
        set(CALIBRATION_SEQUENCE),
    ):
        raise ValueError(
            "calibration sequence must be horizontal or full five-point"
        )
    return normalized


def _validate_thresholds(left_threshold: float, right_threshold: float) -> None:
    if (
        not _is_finite_number(left_threshold)
        or not _is_finite_number(right_threshold)
        or not 0.0 <= left_threshold < right_threshold <= 1.0
    ):
        raise CalibrationError(
            "calibration thresholds must satisfy 0 <= left < right <= 1"
        )


def _validate_target_calibration(calibration: TargetCalibration) -> None:
    if (
        not isinstance(calibration.sample_count, int)
        or isinstance(calibration.sample_count, bool)
        or calibration.sample_count < 1
    ):
        raise CalibrationError(
            f"{calibration.target.value}.sample_count must be positive"
        )
    unit_values = {
        "gaze_x_mean": calibration.gaze_x_mean,
        "gaze_y_mean": calibration.gaze_y_mean,
    }
    for name, value in unit_values.items():
        if not _is_normalized_value(value):
            raise CalibrationError(
                f"{calibration.target.value}.{name} must be in [0, 1]"
            )
    dispersion_values = {
        "gaze_x_stddev": calibration.gaze_x_stddev,
        "gaze_y_stddev": calibration.gaze_y_stddev,
    }
    for name, value in dispersion_values.items():
        if not _is_finite_number(value) or value < 0.0:
            raise CalibrationError(
                f"{calibration.target.value}.{name} must be finite and non-negative"
            )
    for name, value in (
        ("head_yaw_mean", calibration.head_yaw_mean),
        ("head_pitch_mean", calibration.head_pitch_mean),
    ):
        if value is not None and not _is_finite_number(value):
            raise CalibrationError(
                f"{calibration.target.value}.{name} must be finite or null"
            )


def _validate_grid_build_settings(
    *,
    min_axis_separation: float,
    min_retained_samples: int,
    outlier_mad_multiplier: float,
    mirror: bool,
) -> None:
    if (
        not _is_finite_number(min_axis_separation)
        or not 0.0 < min_axis_separation < 0.5
    ):
        raise CalibrationError("min_axis_separation must be in (0, 0.5)")
    if (
        not isinstance(min_retained_samples, int)
        or isinstance(min_retained_samples, bool)
        or min_retained_samples < 1
    ):
        raise CalibrationError("min_retained_samples must be a positive integer")
    if (
        not _is_finite_number(outlier_mad_multiplier)
        or outlier_mad_multiplier <= 0.0
    ):
        raise CalibrationError("outlier_mad_multiplier must be positive")
    if not isinstance(mirror, bool):
        raise CalibrationError("mirror must be a boolean")


def _validate_calibration_timestamp(
    timestamp_ms: int,
    previous_timestamp_ms: int | None,
) -> None:
    if (
        not isinstance(timestamp_ms, int)
        or isinstance(timestamp_ms, bool)
        or timestamp_ms < 0
    ):
        raise ValueError("timestamp_ms must be a non-negative integer")
    if previous_timestamp_ms is not None and timestamp_ms < previous_timestamp_ms:
        raise ValueError("timestamp_ms must be monotonic")


def _validate_grid_point_calibration(result: GridPointCalibration) -> None:
    if not isinstance(result.point, GridCalibrationPoint):
        raise CalibrationError("grid calibration point must be GridCalibrationPoint")
    for name, value in (
        ("raw_sample_count", result.raw_sample_count),
        ("retained_sample_count", result.retained_sample_count),
    ):
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 1
        ):
            raise CalibrationError(
                f"{result.point.value}.{name} must be a positive integer"
            )
    if result.retained_sample_count > result.raw_sample_count:
        raise CalibrationError(
            f"{result.point.value}.retained_sample_count exceeds raw count"
        )
    for name, value in (
        ("gaze_x_center", result.gaze_x_center),
        ("gaze_y_center", result.gaze_y_center),
    ):
        if not _is_normalized_value(value):
            raise CalibrationError(
                f"{result.point.value}.{name} must be in [0, 1]"
            )
    for name, value in (
        ("gaze_x_mad", result.gaze_x_mad),
        ("gaze_y_mad", result.gaze_y_mad),
    ):
        if not _is_finite_number(value) or value < 0.0:
            raise CalibrationError(
                f"{result.point.value}.{name} must be finite and non-negative"
            )
    for name, value in (
        ("head_yaw_center", result.head_yaw_center),
        ("head_pitch_center", result.head_pitch_center),
    ):
        if value is not None and not _is_finite_number(value):
            raise CalibrationError(
                f"{result.point.value}.{name} must be finite or null"
            )


def _derive_grid_anchors(
    points: Mapping[GridCalibrationPoint, GridPointCalibration],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    columns = (0.0, 0.5, 1.0)
    rows = (0.0, 0.5, 1.0)
    x_anchors = tuple(
        float(
            median(
                points[point].gaze_x_center
                for point in GRID_CALIBRATION_SEQUENCE
                if point.normalized_x == column
            )
        )
        for column in columns
    )
    y_anchors = tuple(
        float(
            median(
                points[point].gaze_y_center
                for point in GRID_CALIBRATION_SEQUENCE
                if point.normalized_y == row
            )
        )
        for row in rows
    )
    return (
        (x_anchors[0], x_anchors[1], x_anchors[2]),
        (y_anchors[0], y_anchors[1], y_anchors[2]),
    )


def _validate_grid_anchors(
    x_anchors: tuple[float, float, float],
    y_anchors: tuple[float, float, float],
    *,
    min_axis_separation: float,
) -> None:
    for name, anchors in (("horizontal", x_anchors), ("vertical", y_anchors)):
        if (
            not isinstance(anchors, tuple)
            or len(anchors) != 3
            or any(not _is_normalized_value(value) for value in anchors)
        ):
            raise CalibrationError(
                f"{name} anchors must contain three normalized values"
            )
        if not anchors[0] < anchors[1] < anchors[2]:
            raise CalibrationError(
                f"{name} anchors must be strictly increasing"
            )
        if (
            anchors[1] - anchors[0] < min_axis_separation
            or anchors[2] - anchors[1] < min_axis_separation
        ):
            raise CalibrationError(
                f"{name} anchors do not meet minimum axis separation"
            )


def _anchors_close(
    actual: tuple[float, float, float],
    expected: tuple[float, float, float],
) -> bool:
    return all(
        math.isclose(left, right, rel_tol=0.0, abs_tol=1e-9)
        for left, right in zip(actual, expected, strict=True)
    )


def _piecewise_normalize(
    value: float,
    anchors: tuple[float, float, float],
) -> float:
    low, center, high = anchors
    if value <= center:
        normalized = 0.5 * (value - low) / (center - low)
    else:
        normalized = 0.5 + 0.5 * (value - center) / (high - center)
    return min(1.0, max(0.0, normalized))


def _median_absolute_deviation(
    values: Sequence[float],
    center: float,
) -> float:
    return float(median(abs(value - center) for value in values))


def _grid_profile_to_dict(
    profile: GridCalibrationProfile,
) -> dict[str, object]:
    return {
        "schema": profile.schema,
        "version": profile.version,
        "created_at_utc": profile.created_at_utc,
        "mirror": profile.mirror,
        "min_axis_separation": profile.min_axis_separation,
        "min_retained_samples": profile.min_retained_samples,
        "outlier_mad_multiplier": profile.outlier_mad_multiplier,
        "x_anchors": list(profile.x_anchors),
        "y_anchors": list(profile.y_anchors),
        "points": {
            point.value: _grid_point_to_dict(profile.points[point])
            for point in GRID_CALIBRATION_SEQUENCE
        },
    }


def _grid_point_to_dict(result: GridPointCalibration) -> dict[str, object]:
    return {
        "raw_sample_count": result.raw_sample_count,
        "retained_sample_count": result.retained_sample_count,
        "gaze_x_center": result.gaze_x_center,
        "gaze_y_center": result.gaze_y_center,
        "gaze_x_mad": result.gaze_x_mad,
        "gaze_y_mad": result.gaze_y_mad,
        "head_yaw_center": result.head_yaw_center,
        "head_pitch_center": result.head_pitch_center,
    }


def _grid_profile_from_dict(data: object) -> GridCalibrationProfile:
    if not isinstance(data, dict):
        raise CalibrationError("grid profile root must be a JSON object")
    schema = data.get("schema")
    if schema != GRID_CALIBRATION_PROFILE_SCHEMA:
        raise CalibrationError(f"unsupported grid profile schema: {schema!r}")
    version = data.get("version")
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version != GRID_CALIBRATION_PROFILE_VERSION
    ):
        raise CalibrationError(f"unsupported grid profile version: {version!r}")
    created_at_utc = data.get("created_at_utc")
    if not isinstance(created_at_utc, str) or not created_at_utc:
        raise CalibrationError("created_at_utc must be a non-empty string")
    mirror = data.get("mirror")
    if not isinstance(mirror, bool):
        raise CalibrationError("mirror must be a boolean")
    raw_points = data.get("points")
    if not isinstance(raw_points, dict):
        raise CalibrationError("points must be a JSON object")
    expected_point_names = {point.value for point in GRID_CALIBRATION_SEQUENCE}
    if set(raw_points) != expected_point_names:
        raise CalibrationError(
            "points must contain exactly the nine 3x3 grid point names"
        )
    points = {
        point: _grid_point_from_dict(point, raw_points.get(point.value))
        for point in GRID_CALIBRATION_SEQUENCE
    }
    profile = GridCalibrationProfile(
        schema=schema,
        version=version,
        created_at_utc=created_at_utc,
        mirror=mirror,
        min_axis_separation=_grid_required_number(
            data,
            "min_axis_separation",
        ),
        min_retained_samples=_grid_required_integer(
            data,
            "min_retained_samples",
        ),
        outlier_mad_multiplier=_grid_required_number(
            data,
            "outlier_mad_multiplier",
        ),
        x_anchors=_grid_required_anchors(data, "x_anchors"),
        y_anchors=_grid_required_anchors(data, "y_anchors"),
        points=points,
    )
    validate_grid_calibration_profile(profile)
    return profile


def _grid_point_from_dict(
    point: GridCalibrationPoint,
    data: object,
) -> GridPointCalibration:
    if not isinstance(data, dict):
        raise CalibrationError(f"missing grid point: {point.value}")
    result = GridPointCalibration(
        point=point,
        raw_sample_count=_grid_required_integer(data, "raw_sample_count"),
        retained_sample_count=_grid_required_integer(
            data,
            "retained_sample_count",
        ),
        gaze_x_center=_grid_required_number(data, "gaze_x_center"),
        gaze_y_center=_grid_required_number(data, "gaze_y_center"),
        gaze_x_mad=_grid_required_number(data, "gaze_x_mad"),
        gaze_y_mad=_grid_required_number(data, "gaze_y_mad"),
        head_yaw_center=_grid_optional_number(data, "head_yaw_center"),
        head_pitch_center=_grid_optional_number(data, "head_pitch_center"),
    )
    _validate_grid_point_calibration(result)
    return result


def _grid_required_number(data: Mapping[object, object], key: str) -> float:
    value = data.get(key)
    if not _is_finite_number(value):
        raise CalibrationError(f"{key} must be a finite number")
    return float(value)


def _grid_optional_number(
    data: Mapping[object, object],
    key: str,
) -> float | None:
    value = data.get(key)
    if value is None:
        return None
    if not _is_finite_number(value):
        raise CalibrationError(f"{key} must be finite or null")
    return float(value)


def _grid_required_integer(data: Mapping[object, object], key: str) -> int:
    value = data.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise CalibrationError(f"{key} must be an integer")
    return value


def _grid_required_anchors(
    data: Mapping[object, object],
    key: str,
) -> tuple[float, float, float]:
    values = data.get(key)
    if not isinstance(values, list) or len(values) != 3:
        raise CalibrationError(f"{key} must contain three values")
    anchors = tuple(_grid_sequence_number(value, key) for value in values)
    return (anchors[0], anchors[1], anchors[2])


def _grid_sequence_number(value: object, key: str) -> float:
    if not _is_finite_number(value):
        raise CalibrationError(f"{key} values must be finite numbers")
    return float(value)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value}")


def _is_normalized_value(value: object) -> bool:
    return _is_finite_number(value) and 0.0 <= float(value) <= 1.0


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_settings(settings: CalibrationSettings) -> None:
    if settings.preparation_duration_ms <= 0:
        raise ValueError("preparation_duration_ms must be positive")
    if settings.sampling_duration_ms <= 0:
        raise ValueError("sampling_duration_ms must be positive")
    if settings.min_samples_per_target < 1:
        raise ValueError("min_samples_per_target must be at least 1")
    if not 0.0 <= settings.min_confidence <= 1.0:
        raise ValueError("min_confidence must be in the interval [0, 1]")
    if not 0.0 < settings.min_horizontal_separation < 0.5:
        raise ValueError("min_horizontal_separation must be in (0, 0.5)")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
