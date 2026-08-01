from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.game.enemy import EnemyState


class GameSessionStatus(str, Enum):
    WAITING = "WAITING"
    PLAYING = "PLAYING"
    WON = "WON"
    LOST = "LOST"


class GameSessionEventType(str, Enum):
    STARTED = "STARTED"
    WON = "WON"
    LOST = "LOST"


@dataclass(frozen=True, slots=True)
class GameSessionConfig:
    night_duration_ms: int = 60_000

    def __post_init__(self) -> None:
        duration = self.night_duration_ms
        if (
            not isinstance(duration, int)
            or isinstance(duration, bool)
            or duration <= 0
        ):
            raise ValueError("night_duration_ms must be a positive integer")


@dataclass(frozen=True, slots=True)
class GameSessionEvent:
    type: GameSessionEventType
    previous_status: GameSessionStatus
    status: GameSessionStatus
    active_elapsed_ms: int


@dataclass(frozen=True, slots=True)
class GameSessionSnapshot:
    status: GameSessionStatus
    night_duration_ms: int
    active_elapsed_ms: int
    remaining_ms: int
    progress: float

    @property
    def terminal(self) -> bool:
        return self.status in (GameSessionStatus.WON, GameSessionStatus.LOST)


@dataclass(frozen=True, slots=True)
class GameSessionUpdate:
    snapshot: GameSessionSnapshot
    event: GameSessionEvent | None


class GameSession:
    """Pure win/loss state machine driven by the shared active game clock."""

    def __init__(self, config: GameSessionConfig | None = None) -> None:
        self._config = config or GameSessionConfig()
        self._status = GameSessionStatus.WAITING
        self._active_elapsed_ms = 0

    @property
    def snapshot(self) -> GameSessionSnapshot:
        return self._snapshot()

    def update(
        self,
        enemy_state: EnemyState,
        *,
        active_elapsed_ms: int,
    ) -> GameSessionUpdate:
        self._validate_inputs(enemy_state, active_elapsed_ms)
        if self.snapshot.terminal:
            return GameSessionUpdate(self._snapshot(), None)
        if active_elapsed_ms < self._active_elapsed_ms:
            raise ValueError("active_elapsed_ms must be monotonic")

        previous_status = self._status
        event_type: GameSessionEventType | None = None
        if enemy_state is EnemyState.ATTACK:
            self._status = GameSessionStatus.LOST
            event_type = GameSessionEventType.LOST
        elif active_elapsed_ms >= self._config.night_duration_ms:
            self._status = GameSessionStatus.WON
            event_type = GameSessionEventType.WON
        elif self._status is GameSessionStatus.WAITING:
            self._status = GameSessionStatus.PLAYING
            event_type = GameSessionEventType.STARTED

        self._active_elapsed_ms = active_elapsed_ms
        event = (
            None
            if event_type is None
            else GameSessionEvent(
                type=event_type,
                previous_status=previous_status,
                status=self._status,
                active_elapsed_ms=active_elapsed_ms,
            )
        )
        return GameSessionUpdate(self._snapshot(), event)

    def reset(self) -> GameSessionSnapshot:
        self._status = GameSessionStatus.WAITING
        self._active_elapsed_ms = 0
        return self._snapshot()

    def _snapshot(self) -> GameSessionSnapshot:
        remaining_ms = max(
            0,
            self._config.night_duration_ms - self._active_elapsed_ms,
        )
        return GameSessionSnapshot(
            status=self._status,
            night_duration_ms=self._config.night_duration_ms,
            active_elapsed_ms=self._active_elapsed_ms,
            remaining_ms=remaining_ms,
            progress=min(
                1.0,
                self._active_elapsed_ms / self._config.night_duration_ms,
            ),
        )

    @staticmethod
    def _validate_inputs(
        enemy_state: EnemyState,
        active_elapsed_ms: int,
    ) -> None:
        if not isinstance(enemy_state, EnemyState):
            raise TypeError("enemy_state must be EnemyState")
        if (
            not isinstance(active_elapsed_ms, int)
            or isinstance(active_elapsed_ms, bool)
            or active_elapsed_ms < 0
        ):
            raise ValueError("active_elapsed_ms must be a non-negative integer")


def inactive_game_session_snapshot(
    *,
    night_duration_ms: int = 60_000,
) -> GameSessionSnapshot:
    return GameSession(
        GameSessionConfig(night_duration_ms=night_duration_ms)
    ).snapshot
