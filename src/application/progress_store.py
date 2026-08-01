"""Atomic, corruption-tolerant JSON persistence for campaign progress."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.game.difficulty import DifficultyLevel, _coerce_level
from src.game.night import (
    NIGHT_NUMBERS,
    NightDefinition,
    get_night_definition,
    is_night_unlocked,
    unlocked_nights,
)


PROGRESS_SCHEMA_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROGRESS_PATH = PROJECT_ROOT / "user_data" / "progress.json"


class ProgressStoreError(RuntimeError):
    """Raised when valid progress cannot be written."""


@dataclass(frozen=True, slots=True)
class ProgressState:
    """Completed nights and selected difficulty, with strict invariants."""

    completed_nights: frozenset[int] = field(default_factory=frozenset)
    difficulty: DifficultyLevel = DifficultyLevel.NORMAL

    def __post_init__(self) -> None:
        if isinstance(self.completed_nights, (str, bytes)):
            raise TypeError("completed_nights must be an iterable of integers")
        try:
            completed = frozenset(self.completed_nights)
        except TypeError as error:
            raise TypeError(
                "completed_nights must be an iterable of integers"
            ) from error
        for number in completed:
            _validate_supported_night_number(number)
        if completed:
            highest = max(completed)
            if completed != frozenset(range(1, highest + 1)):
                raise ValueError(
                    "completed_nights must contain a contiguous prefix from night 1"
                )
        object.__setattr__(self, "completed_nights", completed)
        object.__setattr__(self, "difficulty", _coerce_level(self.difficulty))

    @property
    def highest_completed_night(self) -> int:
        return max(self.completed_nights, default=0)

    def is_completed(self, night_number: int) -> bool:
        _validate_supported_night_number(night_number)
        return night_number in self.completed_nights

    def is_unlocked(self, night_number: int) -> bool:
        _validate_supported_night_number(night_number)
        return is_night_unlocked(night_number, self.completed_nights)

    @property
    def unlocked_nights(self) -> tuple[NightDefinition, ...]:
        return unlocked_nights(self.completed_nights)

    @property
    def unlocked_night_numbers(self) -> tuple[int, ...]:
        return tuple(night.number for night in self.unlocked_nights)

    def complete_night(self, night_number: int) -> "ProgressState":
        _validate_supported_night_number(night_number)
        if night_number in self.completed_nights:
            return self
        if not self.is_unlocked(night_number):
            raise ValueError(f"night {night_number} is locked")
        return ProgressState(
            completed_nights=self.completed_nights | {night_number},
            difficulty=self.difficulty,
        )

    def mark_night_completed(self, night_number: int) -> "ProgressState":
        return self.complete_night(night_number)

    def with_difficulty(
        self,
        difficulty: DifficultyLevel | str,
    ) -> "ProgressState":
        return ProgressState(
            completed_nights=self.completed_nights,
            difficulty=_coerce_level(difficulty),
        )

    def to_dict(self) -> dict[str, object]:
        return _progress_to_payload(self)

    @classmethod
    def from_dict(cls, payload: object) -> "ProgressState":
        return _progress_from_payload(payload)


Progress = ProgressState
PlayerProgress = ProgressState
GameProgress = ProgressState
DEFAULT_PROGRESS = ProgressState()


class ProgressStore:
    """Read and atomically write one progress JSON file."""

    def __init__(self, path: str | os.PathLike[str] = DEFAULT_PROGRESS_PATH) -> None:
        if not isinstance(path, (str, os.PathLike)):
            raise TypeError("path must be a string or os.PathLike")
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> ProgressState:
        """Recover to fresh progress for missing, corrupt, or invalid JSON."""

        try:
            payload = json.loads(
                self._path.read_text(encoding="utf-8"),
                parse_constant=_reject_json_constant,
            )
            return _progress_from_payload(payload)
        except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError):
            return DEFAULT_PROGRESS

    def save(self, progress: ProgressState) -> None:
        """Write complete JSON through same-directory temp + ``os.replace``."""

        if not isinstance(progress, ProgressState):
            raise TypeError("progress must be ProgressState")

        temporary_path: str | None = None
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._path.parent,
                prefix=f".{self._path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = temporary.name
                json.dump(
                    _progress_to_payload(progress),
                    temporary,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                temporary.write("\n")
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_path, self._path)
            temporary_path = None
            _fsync_directory(self._path.parent)
        except (OSError, TypeError, ValueError) as error:
            raise ProgressStoreError(
                f"could not save progress {self._path}: {error}"
            ) from error
        finally:
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except FileNotFoundError:
                    pass

    def complete_night(self, night_number: int) -> ProgressState:
        progress = self.load().complete_night(night_number)
        self.save(progress)
        return progress

    mark_night_completed = complete_night


def _validate_supported_night_number(number: int) -> None:
    if not isinstance(number, int) or isinstance(number, bool):
        raise TypeError("night_number must be an integer")
    if number not in NIGHT_NUMBERS:
        raise ValueError(f"unknown night number: {number!r}")
    get_night_definition(number)


def _progress_from_payload(payload: Any) -> ProgressState:
    if not isinstance(payload, dict):
        raise ValueError("progress payload must be an object")
    version = payload.get("version")
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError("progress version must be an integer")
    if version != PROGRESS_SCHEMA_VERSION:
        raise ValueError(f"unsupported progress version: {version}")

    completed_nights = payload.get("completed_nights")
    if not isinstance(completed_nights, list):
        raise ValueError("completed_nights must be a JSON array")
    if any(
        not isinstance(number, int) or isinstance(number, bool)
        for number in completed_nights
    ):
        raise ValueError("completed_nights must contain integers")
    difficulty = payload.get("difficulty", payload.get("selected_difficulty"))
    if difficulty is None:
        difficulty = DifficultyLevel.NORMAL
    return ProgressState(
        completed_nights=frozenset(completed_nights),
        difficulty=_coerce_level(difficulty),
    )


def _progress_to_payload(progress: ProgressState) -> dict[str, Any]:
    return {
        "completed_nights": sorted(progress.completed_nights),
        "difficulty": progress.difficulty.value,
        "version": PROGRESS_SCHEMA_VERSION,
    }


def _fsync_directory(directory: Path) -> None:
    """Best-effort directory fsync after the atomic replacement."""

    try:
        directory_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(directory_fd)
    except OSError:
        pass
    finally:
        os.close(directory_fd)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def load_progress(
    path: str | os.PathLike[str] = DEFAULT_PROGRESS_PATH,
) -> ProgressState:
    return ProgressStore(path).load()


def save_progress(
    progress: ProgressState,
    path: str | os.PathLike[str] = DEFAULT_PROGRESS_PATH,
) -> None:
    ProgressStore(path).save(progress)
