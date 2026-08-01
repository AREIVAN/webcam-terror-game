from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Mapping

from src.vision.calibration import (
    CALIBRATION_PROFILE_VERSION,
    CALIBRATION_SEQUENCE,
    LEGACY_CALIBRATION_PROFILE_VERSION,
    CalibrationError,
    CalibrationProfile,
    CalibrationTarget,
    GridCalibrationProfile,
    TargetCalibration,
    deserialize_grid_calibration_profile,
    serialize_grid_calibration_profile,
    validate_calibration_profile,
)


def save_calibration_profile(
    profile: CalibrationProfile,
    path: Path,
) -> None:
    temporary_path: Path | None = None
    validate_calibration_profile(profile)
    profile_data = _profile_to_dict(profile)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(
                profile_data,
                stream,
                allow_nan=False,
                indent=2,
                sort_keys=True,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    except (OSError, TypeError, ValueError) as error:
        raise CalibrationError(
            f"could not save calibration profile {path}: {error}"
        ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_calibration_profile(path: Path) -> CalibrationProfile | None:
    try:
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CalibrationError(
            f"could not read calibration profile {path}: {error}"
        ) from error
    return _profile_from_dict(data)


def save_grid_calibration_profile(
    profile: GridCalibrationProfile,
    path: Path,
) -> None:
    temporary_path: Path | None = None
    payload = serialize_grid_calibration_profile(profile)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    except (OSError, TypeError, ValueError) as error:
        raise CalibrationError(
            f"could not save grid calibration profile {path}: {error}"
        ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_grid_calibration_profile(
    path: Path,
) -> GridCalibrationProfile | None:
    try:
        if not path.exists():
            return None
        payload = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise CalibrationError(
            f"could not read grid calibration profile {path}: {error}"
        ) from error
    return deserialize_grid_calibration_profile(payload)


def _profile_to_dict(profile: CalibrationProfile) -> dict[str, object]:
    return {
        "version": profile.version,
        "created_at_utc": profile.created_at_utc,
        "mirror": profile.mirror,
        "left_threshold": profile.left_threshold,
        "right_threshold": profile.right_threshold,
        "min_horizontal_separation": profile.min_horizontal_separation,
        "targets": {
            target.value: _target_to_dict(calibration)
            for target, calibration in profile.targets.items()
        },
    }


def _target_to_dict(calibration: TargetCalibration) -> dict[str, object]:
    return {
        "sample_count": calibration.sample_count,
        "gaze_x_mean": calibration.gaze_x_mean,
        "gaze_x_stddev": calibration.gaze_x_stddev,
        "gaze_y_mean": calibration.gaze_y_mean,
        "gaze_y_stddev": calibration.gaze_y_stddev,
        "head_yaw_mean": calibration.head_yaw_mean,
        "head_pitch_mean": calibration.head_pitch_mean,
    }


def _profile_from_dict(data: object) -> CalibrationProfile:
    if not isinstance(data, dict):
        raise CalibrationError("calibration profile root must be a JSON object")

    version = data.get("version")
    if not isinstance(version, int) or isinstance(version, bool):
        raise CalibrationError(
            f"unsupported calibration profile version: {version!r}"
        )
    if version == LEGACY_CALIBRATION_PROFILE_VERSION:
        if "mirror" in data:
            raise CalibrationError("legacy v1 profile must not define mirror")
        mirror = True
    elif version == CALIBRATION_PROFILE_VERSION:
        mirror = data.get("mirror")
        if not isinstance(mirror, bool):
            raise CalibrationError("mirror must be a boolean")
    else:
        raise CalibrationError(
            f"unsupported calibration profile version: {version!r}"
        )

    created_at_utc = data.get("created_at_utc")
    if not isinstance(created_at_utc, str) or not created_at_utc:
        raise CalibrationError("created_at_utc must be a non-empty string")

    left_threshold = _required_number(data, "left_threshold")
    right_threshold = _required_number(data, "right_threshold")
    if not 0.0 <= left_threshold < right_threshold <= 1.0:
        raise CalibrationError(
            "calibration thresholds must satisfy 0 <= left < right <= 1"
        )
    min_horizontal_separation = _required_number(
        data,
        "min_horizontal_separation",
    )

    raw_targets = data.get("targets")
    if not isinstance(raw_targets, dict):
        raise CalibrationError("targets must be a JSON object")

    targets: dict[CalibrationTarget, TargetCalibration] = {}
    for raw_name, raw_target in raw_targets.items():
        try:
            target = CalibrationTarget(raw_name)
        except (TypeError, ValueError) as error:
            raise CalibrationError(
                f"unsupported calibration target: {raw_name!r}"
            ) from error
        if not isinstance(raw_target, dict):
            raise CalibrationError(f"calibration target must be an object: {target.value}")
        targets[target] = _target_from_dict(target, raw_target)

    profile = CalibrationProfile(
        version=CALIBRATION_PROFILE_VERSION,
        created_at_utc=created_at_utc,
        mirror=mirror,
        left_threshold=left_threshold,
        right_threshold=right_threshold,
        min_horizontal_separation=min_horizontal_separation,
        targets=targets,
    )
    validate_calibration_profile(profile)
    return profile


def _target_from_dict(
    target: CalibrationTarget,
    data: Mapping[object, object],
) -> TargetCalibration:
    sample_count = data.get("sample_count")
    if not isinstance(sample_count, int) or isinstance(sample_count, bool):
        raise CalibrationError(f"{target.value}.sample_count must be an integer")
    if sample_count < 1:
        raise CalibrationError(f"{target.value}.sample_count must be positive")

    return TargetCalibration(
        target=target,
        sample_count=sample_count,
        gaze_x_mean=_required_number(data, "gaze_x_mean", target),
        gaze_x_stddev=_required_non_negative_number(
            data, "gaze_x_stddev", target
        ),
        gaze_y_mean=_required_number(data, "gaze_y_mean", target),
        gaze_y_stddev=_required_non_negative_number(
            data, "gaze_y_stddev", target
        ),
        head_yaw_mean=_optional_number(data, "head_yaw_mean", target),
        head_pitch_mean=_optional_number(data, "head_pitch_mean", target),
    )


def _required_number(
    data: Mapping[object, object],
    key: str,
    target: CalibrationTarget | None = None,
) -> float:
    value = data.get(key)
    if not _is_finite_number(value):
        prefix = f"{target.value}." if target else ""
        raise CalibrationError(f"{prefix}{key} must be a finite number")
    return float(value)


def _required_non_negative_number(
    data: Mapping[object, object],
    key: str,
    target: CalibrationTarget,
) -> float:
    value = _required_number(data, key, target)
    if value < 0.0:
        raise CalibrationError(f"{target.value}.{key} must be non-negative")
    return value


def _optional_number(
    data: Mapping[object, object],
    key: str,
    target: CalibrationTarget,
) -> float | None:
    value = data.get(key)
    if value is None:
        return None
    if not _is_finite_number(value):
        raise CalibrationError(f"{target.value}.{key} must be finite or null")
    return float(value)


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )
