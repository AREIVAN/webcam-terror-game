"""Pure night catalog and sequential unlock rules."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable

from src.game.difficulty import DifficultyLevel, DifficultyPreset, get_difficulty_preset


NIGHT_NUMBERS = frozenset({1, 2, 3})


class NightNumber(IntEnum):
    NIGHT_1 = 1
    NIGHT_2 = 2
    NIGHT_3 = 3


def _validate_night_number(number: object) -> None:
    if isinstance(number, bool) or not isinstance(number, int):
        raise TypeError("night number must be an integer")
    if number not in NIGHT_NUMBERS:
        raise ValueError("night number must be 1, 2 or 3")


def _normalize_completed_nights(completed_nights: Iterable[int]) -> frozenset[int]:
    if isinstance(completed_nights, (str, bytes)):
        raise TypeError("completed_nights must be an iterable of integers")
    try:
        completed = frozenset(completed_nights)
    except TypeError as error:
        raise TypeError("completed_nights must be an iterable of integers") from error
    for number in completed:
        _validate_night_number(number)
    return completed


@dataclass(frozen=True, slots=True)
class NightDefinition:
    number: int
    title: str
    difficulty: DifficultyLevel
    enemy_ids: tuple[str, ...]
    unlock_after_night: int | None

    def __post_init__(self) -> None:
        _validate_night_number(self.number)
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("title must be a non-empty string")
        if not isinstance(self.difficulty, DifficultyLevel):
            raise TypeError("difficulty must be DifficultyLevel")
        if (
            not isinstance(self.enemy_ids, tuple)
            or not self.enemy_ids
            or any(
                not isinstance(enemy_id, str) or not enemy_id.strip()
                for enemy_id in self.enemy_ids
            )
            or len(set(self.enemy_ids)) != len(self.enemy_ids)
        ):
            raise ValueError("enemy_ids must contain unique non-empty strings")
        required = self.unlock_after_night
        if required is not None:
            if not isinstance(required, int) or isinstance(required, bool):
                raise TypeError("unlock_after_night must be an integer or None")
            if required != self.number - 1:
                raise ValueError(
                    "unlock_after_night must be the immediately preceding night"
                )
        elif self.number != 1:
            raise ValueError("nights 2 and 3 require the preceding night")

    def is_unlocked(self, completed_nights: Iterable[int]) -> bool:
        completed = _normalize_completed_nights(completed_nights)
        return all(previous in completed for previous in range(1, self.number))

    @property
    def preset(self) -> DifficultyPreset:
        """Return the immutable tuning authored for this night."""

        return get_difficulty_preset(self.difficulty)


NIGHT_DEFINITIONS: tuple[NightDefinition, ...] = (
    NightDefinition(
        number=1,
        title="Night 1",
        difficulty=DifficultyLevel.EASY,
        enemy_ids=("watcher",),
        unlock_after_night=None,
    ),
    NightDefinition(
        number=2,
        title="Night 2",
        difficulty=DifficultyLevel.NORMAL,
        enemy_ids=("watcher", "lurker"),
        unlock_after_night=1,
    ),
    NightDefinition(
        number=3,
        title="Night 3",
        difficulty=DifficultyLevel.HARD,
        enemy_ids=("watcher", "lurker"),
        unlock_after_night=2,
    ),
)

NIGHTS = NIGHT_DEFINITIONS


def get_night_definition(number: int | NightNumber) -> NightDefinition:
    _validate_night_number(number)
    return NIGHT_DEFINITIONS[number - 1]


def get_night(number: int | NightNumber) -> NightDefinition:
    return get_night_definition(number)


def next_night_number(number: int | NightNumber) -> int | None:
    """Return the sequential follow-up night, or ``None`` after Night 3."""

    current = get_night_definition(number).number
    if current == max(NIGHT_NUMBERS):
        return None
    return current + 1


def all_nights() -> tuple[NightDefinition, ...]:
    return NIGHT_DEFINITIONS


def unlocked_nights(
    completed_nights: Iterable[int],
) -> tuple[NightDefinition, ...]:
    completed = _normalize_completed_nights(completed_nights)
    return tuple(
        definition
        for definition in NIGHT_DEFINITIONS
        if definition.is_unlocked(completed)
    )


def unlocked_night_numbers(completed_nights: Iterable[int]) -> tuple[int, ...]:
    return tuple(night.number for night in unlocked_nights(completed_nights))


def is_night_unlocked(
    number: int | NightNumber,
    completed_nights: Iterable[int],
) -> bool:
    return get_night_definition(number).is_unlocked(completed_nights)
