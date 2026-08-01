"""Pure gameplay difficulty presets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Mapping


_UNSET = object()


class DifficultyLevel(str, Enum):
    EASY = "EASY"
    NORMAL = "NORMAL"
    HARD = "HARD"


Difficulty = DifficultyLevel


@dataclass(frozen=True, slots=True, init=False)
class DifficultyPreset:
    """Validated tuning values for one product difficulty level."""

    level: DifficultyLevel
    night_duration_ms: int = 60_000
    enemy_check_interval_ms: int = 3_000
    enemy_move_probability: float = 0.35
    second_enemy_activation_ms: int = 30_000
    second_enemy_check_interval_ms: int = 2_500
    second_enemy_move_probability: float = 0.45
    power_capacity: float = 100.0
    passive_drain_per_second: float = 0.20
    closed_door_drain_per_second: float = 2.0
    lurker_unobserved_checks_required: int = 2

    def __init__(
        self,
        level: DifficultyLevel,
        night_duration_ms: int = 60_000,
        enemy_check_interval_ms: int | object = _UNSET,
        enemy_move_probability: float | object = _UNSET,
        second_enemy_activation_ms: int = 30_000,
        second_enemy_check_interval_ms: int = 2_500,
        second_enemy_move_probability: float | object = _UNSET,
        power_capacity: float = 100.0,
        passive_drain_per_second: float = 0.20,
        closed_door_drain_per_second: float = 2.0,
        lurker_unobserved_checks_required: int = 2,
        *,
        movement_check_interval_ms: int | object = _UNSET,
        movement_probability: float | object = _UNSET,
        second_enemy_movement_probability: float | object = _UNSET,
    ) -> None:
        object.__setattr__(self, "level", level)
        object.__setattr__(self, "night_duration_ms", night_duration_ms)
        object.__setattr__(
            self,
            "enemy_check_interval_ms",
            _resolve_alias(
                enemy_check_interval_ms,
                movement_check_interval_ms,
                3_000,
                "enemy_check_interval_ms",
                "movement_check_interval_ms",
            ),
        )
        object.__setattr__(
            self,
            "enemy_move_probability",
            _resolve_alias(
                enemy_move_probability,
                movement_probability,
                0.35,
                "enemy_move_probability",
                "movement_probability",
            ),
        )
        object.__setattr__(self, "second_enemy_activation_ms", second_enemy_activation_ms)
        object.__setattr__(
            self,
            "second_enemy_check_interval_ms",
            second_enemy_check_interval_ms,
        )
        object.__setattr__(
            self,
            "second_enemy_move_probability",
            _resolve_alias(
                second_enemy_move_probability,
                second_enemy_movement_probability,
                0.45,
                "second_enemy_move_probability",
                "second_enemy_movement_probability",
            ),
        )
        object.__setattr__(self, "power_capacity", power_capacity)
        object.__setattr__(self, "passive_drain_per_second", passive_drain_per_second)
        object.__setattr__(
            self,
            "closed_door_drain_per_second",
            closed_door_drain_per_second,
        )
        object.__setattr__(
            self,
            "lurker_unobserved_checks_required",
            lurker_unobserved_checks_required,
        )
        self.__post_init__()

    def __post_init__(self) -> None:
        if not isinstance(self.level, DifficultyLevel):
            raise TypeError("level must be DifficultyLevel")
        _positive_int(self.night_duration_ms, "night_duration_ms")
        _positive_int(self.enemy_check_interval_ms, "enemy_check_interval_ms")
        _probability(self.enemy_move_probability, "enemy_move_probability")
        _non_negative_int(
            self.second_enemy_activation_ms,
            "second_enemy_activation_ms",
        )
        _positive_int(
            self.second_enemy_check_interval_ms,
            "second_enemy_check_interval_ms",
        )
        _probability(
            self.second_enemy_move_probability,
            "second_enemy_move_probability",
        )
        _finite_non_negative(self.power_capacity, "power_capacity")
        _finite_non_negative(
            self.passive_drain_per_second,
            "passive_drain_per_second",
        )
        _finite_non_negative(
            self.closed_door_drain_per_second,
            "closed_door_drain_per_second",
        )
        _positive_int(
            self.lurker_unobserved_checks_required,
            "lurker_unobserved_checks_required",
        )

    @property
    def movement_check_interval_ms(self) -> int:
        return self.enemy_check_interval_ms

    @property
    def movement_probability(self) -> float:
        return self.enemy_move_probability

    @property
    def second_enemy_movement_probability(self) -> float:
        return self.second_enemy_move_probability

    @property
    def lurker_unobserved_checks(self) -> int:
        return self.lurker_unobserved_checks_required

    @property
    def door_drain_per_second(self) -> float:
        return self.closed_door_drain_per_second


def _positive_int(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _non_negative_int(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _probability(value: object, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{name} must be finite and in [0, 1]")


def _finite_non_negative(value: object, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError(f"{name} must be finite and non-negative")


def _resolve_alias(
    canonical: object,
    alias: object,
    default: object,
    canonical_name: str,
    alias_name: str,
) -> object:
    if canonical is not _UNSET and alias is not _UNSET and canonical != alias:
        raise ValueError(f"{canonical_name} and {alias_name} disagree")
    if canonical is not _UNSET:
        return canonical
    if alias is not _UNSET:
        return alias
    return default


DIFFICULTY_PRESETS: Mapping[DifficultyLevel, DifficultyPreset] = MappingProxyType(
    {
        DifficultyLevel.EASY: DifficultyPreset(
            level=DifficultyLevel.EASY,
            enemy_check_interval_ms=3_500,
            enemy_move_probability=0.25,
            second_enemy_activation_ms=40_000,
            second_enemy_check_interval_ms=3_500,
            second_enemy_move_probability=0.30,
            power_capacity=120.0,
            passive_drain_per_second=0.15,
            closed_door_drain_per_second=1.5,
            lurker_unobserved_checks_required=3,
        ),
        DifficultyLevel.NORMAL: DifficultyPreset(level=DifficultyLevel.NORMAL),
        DifficultyLevel.HARD: DifficultyPreset(
            level=DifficultyLevel.HARD,
            enemy_check_interval_ms=2_500,
            enemy_move_probability=0.50,
            second_enemy_activation_ms=20_000,
            second_enemy_check_interval_ms=2_000,
            second_enemy_move_probability=0.60,
            power_capacity=80.0,
            passive_drain_per_second=0.30,
            closed_door_drain_per_second=3.0,
            lurker_unobserved_checks_required=1,
        ),
    }
)

PRESETS = DIFFICULTY_PRESETS


def get_difficulty_preset(level: DifficultyLevel | str) -> DifficultyPreset:
    return DIFFICULTY_PRESETS[_coerce_level(level)]


def all_difficulty_presets() -> tuple[DifficultyPreset, ...]:
    return tuple(DIFFICULTY_PRESETS.values())


def available_difficulties() -> tuple[DifficultyLevel, ...]:
    return tuple(DifficultyLevel)


def difficulty_preset(level: DifficultyLevel | str) -> DifficultyPreset:
    return get_difficulty_preset(level)


def _coerce_level(level: DifficultyLevel | str) -> DifficultyLevel:
    if isinstance(level, DifficultyLevel):
        return level
    if not isinstance(level, str):
        raise TypeError("difficulty level must be DifficultyLevel or str")
    try:
        return DifficultyLevel(level.strip().upper())
    except ValueError as error:
        raise ValueError(f"unsupported difficulty level: {level!r}") from error
