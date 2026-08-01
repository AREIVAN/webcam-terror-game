from __future__ import annotations

from dataclasses import dataclass

from src.application.attention_state import (
    VisionWorkerMessage,
    VisionWorkerStatus,
)
from src.application.enemy_runtime import (
    EnemyRuntime,
    EnemyRuntimeMemberSnapshot,
)
from src.game.door import Door, DoorSnapshot, DoorUpdate
from src.game.enemy import EnemySnapshot, EnemyState
from src.game.game_session import (
    GameSession,
    GameSessionSnapshot,
    GameSessionStatus,
)
from src.game.power import PowerSnapshot, PowerSystem


@dataclass(frozen=True, slots=True)
class GameRuntimeSnapshot:
    """Game snapshot with `enemy` as the primary-enemy compatibility view."""

    enemy: EnemySnapshot
    enemies: tuple[EnemyRuntimeMemberSnapshot, ...]
    session: GameSessionSnapshot
    door: DoorSnapshot
    power: PowerSnapshot
    consumed_fresh_snapshot: bool
    producer_timestamp_ms: int | None


class GameRuntime:
    """Compose enemy and session over one freshness-aware active clock."""

    def __init__(
        self,
        enemy_runtime: EnemyRuntime,
        game_session: GameSession,
        door: Door | None = None,
        power: PowerSystem | None = None,
    ) -> None:
        self._enemy_runtime = enemy_runtime
        self._game_session = game_session
        self._door = door or Door()
        self._power = power or PowerSystem()
        self._last_parent_timestamp_ms: int | None = None
        self._last_observed_producer_timestamp_ms: int | None = None

    @property
    def snapshot(self) -> GameRuntimeSnapshot:
        enemy_runtime = self._enemy_runtime.runtime_snapshot
        return GameRuntimeSnapshot(
            enemy=enemy_runtime.enemy,
            enemies=enemy_runtime.enemies,
            session=self._game_session.snapshot,
            door=self._door.snapshot,
            power=self._power.snapshot,
            consumed_fresh_snapshot=False,
            producer_timestamp_ms=self._last_observed_producer_timestamp_ms,
        )

    def update(
        self,
        worker_message: VisionWorkerMessage,
        *,
        parent_timestamp_ms: int,
    ) -> GameRuntimeSnapshot:
        self._validate_parent_timestamp(parent_timestamp_ms)
        producer_timestamp_ms = self._producer_timestamp(worker_message)

        if self._game_session.snapshot.terminal:
            self._commit_observation(
                parent_timestamp_ms,
                producer_timestamp_ms,
            )
            return self.snapshot

        tick = self._enemy_runtime.advance_clock(
            worker_message,
            parent_timestamp_ms=parent_timestamp_ms,
        )
        if tick.consumed_fresh_snapshot:
            power_update = self._power.consume(
                tick.active_delta_ms,
                door_closed=self._door.snapshot.closed,
            )
            if power_update.snapshot.depleted:
                self._door.force_open()
            enemy_runtime = self._enemy_runtime.apply_tick(
                tick,
                door_closed=self._door.snapshot.closed,
            )
            self._game_session.update(
                self._session_enemy_state(enemy_runtime.enemies),
                active_elapsed_ms=enemy_runtime.active_elapsed_ms,
            )
        else:
            enemy_runtime = self._enemy_runtime.runtime_snapshot
        self._commit_observation(
            parent_timestamp_ms,
            producer_timestamp_ms,
        )

        return GameRuntimeSnapshot(
            enemy=enemy_runtime.enemy,
            enemies=enemy_runtime.enemies,
            session=self._game_session.snapshot,
            door=self._door.snapshot,
            power=self._power.snapshot,
            consumed_fresh_snapshot=enemy_runtime.consumed_fresh_snapshot,
            producer_timestamp_ms=enemy_runtime.producer_timestamp_ms,
        )

    def reset(self) -> GameRuntimeSnapshot:
        boundary = self._last_observed_producer_timestamp_ms
        self._enemy_runtime.reset(
            wait_for_new_snapshot_after_timestamp_ms=boundary,
        )
        enemy_runtime = self._enemy_runtime.runtime_snapshot
        session = self._game_session.reset()
        door = self._door.reset()
        power = self._power.reset()
        self._last_parent_timestamp_ms = None
        return GameRuntimeSnapshot(
            enemy=enemy_runtime.enemy,
            enemies=enemy_runtime.enemies,
            session=session,
            door=door,
            power=power,
            consumed_fresh_snapshot=False,
            producer_timestamp_ms=boundary,
        )

    @staticmethod
    def _session_enemy_state(
        enemies: tuple[EnemyRuntimeMemberSnapshot, ...],
    ) -> EnemyState:
        if any(item.enemy.state is EnemyState.ATTACK for item in enemies):
            return EnemyState.ATTACK
        return enemies[0].enemy.state

    def toggle_door(self) -> DoorUpdate:
        if (
            self._game_session.snapshot.status
            is not GameSessionStatus.PLAYING
            or self._power.snapshot.depleted
        ):
            return DoorUpdate(self._door.snapshot, None)
        return self._door.toggle(power_available=True)

    def _producer_timestamp(
        self,
        worker_message: VisionWorkerMessage,
    ) -> int | None:
        if (
            worker_message.status is not VisionWorkerStatus.READY
            or worker_message.snapshot is None
        ):
            return None
        timestamp_ms = worker_message.snapshot.timestamp_ms
        if (
            not isinstance(timestamp_ms, int)
            or isinstance(timestamp_ms, bool)
            or timestamp_ms < 0
        ):
            raise ValueError("snapshot timestamp_ms must be a non-negative integer")
        return timestamp_ms

    def _commit_observation(
        self,
        parent_timestamp_ms: int,
        producer_timestamp_ms: int | None,
    ) -> None:
        self._last_parent_timestamp_ms = parent_timestamp_ms
        if producer_timestamp_ms is not None:
            self._last_observed_producer_timestamp_ms = producer_timestamp_ms

    def _validate_parent_timestamp(self, timestamp_ms: int) -> None:
        if (
            not isinstance(timestamp_ms, int)
            or isinstance(timestamp_ms, bool)
            or timestamp_ms < 0
        ):
            raise ValueError("parent_timestamp_ms must be a non-negative integer")
        if (
            self._last_parent_timestamp_ms is not None
            and timestamp_ms < self._last_parent_timestamp_ms
        ):
            raise ValueError("parent_timestamp_ms must be monotonic")
