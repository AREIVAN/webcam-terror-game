from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Protocol

from src.game.camera_observation import CameraId
from src.game.enemy import (
    EnemyMovementEvent,
    EnemyMoveOutcome,
    EnemySnapshot,
    EnemyState,
    EnemyUpdate,
    EnemyPattern,
    inactive_enemy_snapshot,
    next_enemy_state,
    watchable_camera_for_state,
)


class RandomSource(Protocol):
    def random(self) -> float: ...


@dataclass(frozen=True, slots=True)
class EnemyAIConfig:
    movement_check_interval_ms: int = 3000
    movement_probability: float = 0.35
    pattern: EnemyPattern = EnemyPattern.STANDARD
    unobserved_checks_required: int = 1
    seed: int | None = None

    def __post_init__(self) -> None:
        interval = self.movement_check_interval_ms
        if (
            not isinstance(interval, int)
            or isinstance(interval, bool)
            or interval <= 0
        ):
            raise ValueError("movement_check_interval_ms must be a positive integer")
        probability = self.movement_probability
        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not math.isfinite(float(probability))
            or not 0.0 <= float(probability) <= 1.0
        ):
            raise ValueError("movement_probability must be finite and in [0, 1]")
        if self.seed is not None and (
            not isinstance(self.seed, int) or isinstance(self.seed, bool)
        ):
            raise ValueError("seed must be an integer or None")
        if not isinstance(self.pattern, EnemyPattern):
            raise TypeError("pattern must be EnemyPattern")
        if (
            not isinstance(self.unobserved_checks_required, int)
            or isinstance(self.unobserved_checks_required, bool)
            or self.unobserved_checks_required <= 0
        ):
            raise ValueError(
                "unobserved_checks_required must be a positive integer"
            )


class EnemyAI:
    """Pure deterministic movement state machine driven by abstract attention."""

    def __init__(
        self,
        config: EnemyAIConfig | None = None,
        *,
        rng: RandomSource | None = None,
    ) -> None:
        self._config = config or EnemyAIConfig()
        self._injected_rng = rng
        self._rng: RandomSource = rng or random.Random(self._config.seed)
        self._state = EnemyState.SPAWN
        self._next_check_ms: int | None = None
        self._last_timestamp_ms: int | None = None
        self._last_outcome = EnemyMoveOutcome.WAITING
        self._last_roll: float | None = None
        self._unobserved_streak = 0
        self._started = False

    @property
    def config(self) -> EnemyAIConfig:
        return self._config

    @property
    def snapshot(self) -> EnemySnapshot:
        if not self._started:
            return inactive_enemy_snapshot(pattern=self._config.pattern)
        return self._snapshot(self._last_timestamp_ms)

    def start(self, timestamp_ms: int) -> EnemySnapshot:
        self._validate_timestamp_value(timestamp_ms)
        if self._started:
            raise RuntimeError("enemy AI is already started")
        self._started = True
        self._last_timestamp_ms = timestamp_ms
        self._next_check_ms = (
            timestamp_ms + self._config.movement_check_interval_ms
        )
        self._last_outcome = EnemyMoveOutcome.WAITING
        self._last_roll = None
        self._unobserved_streak = 0
        return self._snapshot(timestamp_ms)

    def reset(self) -> EnemySnapshot:
        self._state = EnemyState.SPAWN
        self._next_check_ms = None
        self._last_timestamp_ms = None
        self._last_outcome = EnemyMoveOutcome.WAITING
        self._last_roll = None
        self._started = False
        if self._injected_rng is None:
            self._rng = random.Random(self._config.seed)
        return inactive_enemy_snapshot(pattern=self._config.pattern)

    def update(
        self,
        current_watched_camera: CameraId | None,
        *,
        timestamp_ms: int,
        door_closed: bool = False,
    ) -> EnemyUpdate:
        self._validate_update(
            current_watched_camera,
            timestamp_ms,
            door_closed,
        )
        if not self._started:
            raise RuntimeError("enemy AI must be started before update")

        if self._state is EnemyState.ATTACK:
            self._last_timestamp_ms = timestamp_ms
            self._last_outcome = EnemyMoveOutcome.TERMINAL
            self._last_roll = None
            return EnemyUpdate(self._snapshot(timestamp_ms), None)

        assert self._next_check_ms is not None
        if timestamp_ms < self._next_check_ms:
            self._last_timestamp_ms = timestamp_ms
            return EnemyUpdate(self._snapshot(timestamp_ms), None)

        watchable_camera = watchable_camera_for_state(self._state)
        previous_state = self._state
        if self._state is EnemyState.DOOR and door_closed:
            outcome = EnemyMoveOutcome.BLOCKED_BY_DOOR
            roll = None
            self._unobserved_streak = 0
        elif (
            watchable_camera is not None
            and current_watched_camera is watchable_camera
        ):
            outcome = EnemyMoveOutcome.BLOCKED
            roll = None
            self._unobserved_streak = 0
        else:
            self._unobserved_streak += 1
            required_checks = self._config.unobserved_checks_required
            if self._unobserved_streak < required_checks:
                outcome = EnemyMoveOutcome.PATTERN_WAITING
                roll = None
            else:
                roll = float(self._rng.random())
                if not math.isfinite(roll) or not 0.0 <= roll < 1.0:
                    raise ValueError(
                        "rng.random() must return a finite value in [0, 1)"
                    )
                self._unobserved_streak = 0
                if roll < self._config.movement_probability:
                    self._state = next_enemy_state(self._state)
                    outcome = EnemyMoveOutcome.ADVANCED
                else:
                    outcome = EnemyMoveOutcome.ROLL_FAILED

        self._last_timestamp_ms = timestamp_ms
        self._last_outcome = outcome
        self._last_roll = roll
        self._next_check_ms = (
            None
            if self._state is EnemyState.ATTACK
            else timestamp_ms + self._config.movement_check_interval_ms
        )
        event = EnemyMovementEvent(
            timestamp_ms=timestamp_ms,
            previous_state=previous_state,
            state=self._state,
            outcome=outcome,
            roll=roll,
        )
        return EnemyUpdate(self._snapshot(timestamp_ms), event)

    def _validate_update(
        self,
        current_watched_camera: CameraId | None,
        timestamp_ms: int,
        door_closed: bool,
    ) -> None:
        self._validate_timestamp_value(timestamp_ms)
        if (
            current_watched_camera is not None
            and not isinstance(current_watched_camera, CameraId)
        ):
            raise TypeError("current_watched_camera must be CameraId or None")
        if not isinstance(door_closed, bool):
            raise TypeError("door_closed must be bool")
        if (
            self._last_timestamp_ms is not None
            and timestamp_ms < self._last_timestamp_ms
        ):
            raise ValueError("timestamp_ms must be monotonic")

    @staticmethod
    def _validate_timestamp_value(timestamp_ms: int) -> None:
        if (
            not isinstance(timestamp_ms, int)
            or isinstance(timestamp_ms, bool)
            or timestamp_ms < 0
        ):
            raise ValueError("timestamp_ms must be a non-negative integer")

    def _snapshot(self, timestamp_ms: int | None) -> EnemySnapshot:
        remaining_ms = (
            None
            if self._next_check_ms is None or timestamp_ms is None
            else max(0, self._next_check_ms - timestamp_ms)
        )
        return EnemySnapshot(
            state=self._state,
            pattern=self._config.pattern,
            unobserved_streak=self._unobserved_streak,
            watchable_camera=watchable_camera_for_state(self._state),
            next_check_ms=self._next_check_ms,
            remaining_ms=remaining_ms,
            last_outcome=self._last_outcome,
            last_roll=self._last_roll,
            started=self._started,
            timestamp_ms=timestamp_ms,
        )
