from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.game.camera_observation import CameraId


@dataclass(frozen=True, slots=True)
class EnemyDefinition:
    enemy_id: str
    name: str
    activation_delay_ms: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.enemy_id, str):
            raise TypeError("enemy_id must be a string")
        if not self.enemy_id.strip():
            raise ValueError("enemy_id must not be empty")
        if not isinstance(self.name, str):
            raise TypeError("name must be a string")
        if not self.name.strip():
            raise ValueError("name must not be empty")
        if (
            not isinstance(self.activation_delay_ms, int)
            or isinstance(self.activation_delay_ms, bool)
            or self.activation_delay_ms < 0
        ):
            raise ValueError(
                "activation_delay_ms must be a non-negative integer"
            )


class EnemyState(str, Enum):
    SPAWN = "SPAWN"
    CAMERA_1 = "CAMERA_1"
    CAMERA_2 = "CAMERA_2"
    HALLWAY = "HALLWAY"
    DOOR = "DOOR"
    ATTACK = "ATTACK"


class EnemyPattern(str, Enum):
    """Movement policy used by an enemy at each unobserved check."""

    STANDARD = "STANDARD"
    LURKER = "LURKER"


class EnemyMoveOutcome(str, Enum):
    WAITING = "WAITING"
    BLOCKED = "BLOCKED"
    BLOCKED_BY_DOOR = "BLOCKED_BY_DOOR"
    ROLL_FAILED = "ROLL_FAILED"
    PATTERN_WAITING = "PATTERN_WAITING"
    ADVANCED = "ADVANCED"
    TERMINAL = "TERMINAL"


ENEMY_ROUTE: tuple[EnemyState, ...] = (
    EnemyState.SPAWN,
    EnemyState.CAMERA_1,
    EnemyState.CAMERA_2,
    EnemyState.HALLWAY,
    EnemyState.DOOR,
    EnemyState.ATTACK,
)

WATCHABLE_CAMERA_BY_STATE: dict[EnemyState, CameraId | None] = {
    EnemyState.SPAWN: None,
    EnemyState.CAMERA_1: CameraId.CAMERA_1,
    EnemyState.CAMERA_2: CameraId.CAMERA_2,
    EnemyState.HALLWAY: CameraId.CAMERA_3,
    EnemyState.DOOR: None,
    EnemyState.ATTACK: None,
}


def watchable_camera_for_state(state: EnemyState) -> CameraId | None:
    return WATCHABLE_CAMERA_BY_STATE[state]


def next_enemy_state(state: EnemyState) -> EnemyState:
    if state is EnemyState.ATTACK:
        return EnemyState.ATTACK
    return ENEMY_ROUTE[ENEMY_ROUTE.index(state) + 1]


@dataclass(frozen=True, slots=True)
class EnemyMovementEvent:
    timestamp_ms: int
    previous_state: EnemyState
    state: EnemyState
    outcome: EnemyMoveOutcome
    roll: float | None


@dataclass(frozen=True, slots=True)
class EnemySnapshot:
    state: EnemyState
    pattern: EnemyPattern
    unobserved_streak: int
    watchable_camera: CameraId | None
    next_check_ms: int | None
    remaining_ms: int | None
    last_outcome: EnemyMoveOutcome
    last_roll: float | None
    started: bool
    timestamp_ms: int | None


@dataclass(frozen=True, slots=True)
class EnemyUpdate:
    snapshot: EnemySnapshot
    event: EnemyMovementEvent | None


def inactive_enemy_snapshot(
    *,
    pattern: EnemyPattern = EnemyPattern.STANDARD,
) -> EnemySnapshot:
    if not isinstance(pattern, EnemyPattern):
        raise TypeError("pattern must be EnemyPattern")
    return EnemySnapshot(
        state=EnemyState.SPAWN,
        pattern=pattern,
        unobserved_streak=0,
        watchable_camera=None,
        next_check_ms=None,
        remaining_ms=None,
        last_outcome=EnemyMoveOutcome.WAITING,
        last_roll=None,
        started=False,
        timestamp_ms=None,
    )
