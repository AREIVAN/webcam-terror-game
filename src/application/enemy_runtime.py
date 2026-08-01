from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from src.application.attention_state import (
    VisionWorkerMessage,
    VisionWorkerStatus,
)
from src.game.camera_observation import CameraId
from src.game.enemy import (
    EnemyDefinition,
    EnemySnapshot,
)
from src.game.enemy_ai import EnemyAI


@dataclass(frozen=True, slots=True)
class EnemyRuntimeEntry:
    definition: EnemyDefinition
    enemy_ai: EnemyAI

    def __post_init__(self) -> None:
        if not isinstance(self.definition, EnemyDefinition):
            raise TypeError("definition must be EnemyDefinition")
        if not isinstance(self.enemy_ai, EnemyAI):
            raise TypeError("enemy_ai must be EnemyAI")


@dataclass(frozen=True, slots=True)
class EnemyRuntimeMemberSnapshot:
    enemy_id: str
    name: str
    activation_delay_ms: int
    activation_remaining_ms: int
    active: bool
    enemy: EnemySnapshot


@dataclass(frozen=True, slots=True)
class EnemyRuntimeSnapshot:
    """Roster snapshot; `enemy` remains the primary-enemy compatibility view."""

    enemy: EnemySnapshot
    enemies: tuple[EnemyRuntimeMemberSnapshot, ...]
    active_elapsed_ms: int
    consumed_fresh_snapshot: bool
    producer_timestamp_ms: int | None


@dataclass(frozen=True, slots=True)
class EnemyRuntimeTick:
    active_elapsed_ms: int
    active_delta_ms: int
    consumed_fresh_snapshot: bool
    producer_timestamp_ms: int | None
    current_watched_camera: CameraId | None


class EnemyRuntime:
    """Run an enemy roster on one clock that pauses with worker failures."""

    def __init__(
        self,
        enemy_ai: EnemyAI | None = None,
        *,
        enemies: Sequence[EnemyRuntimeEntry] | None = None,
        freshness_timeout_ms: int = 250,
    ) -> None:
        if (
            not isinstance(freshness_timeout_ms, int)
            or isinstance(freshness_timeout_ms, bool)
            or freshness_timeout_ms <= 0
        ):
            raise ValueError("freshness_timeout_ms must be a positive integer")
        if enemy_ai is not None and enemies is not None:
            raise ValueError("provide either enemy_ai or enemies, not both")
        if enemy_ai is None and enemies is None:
            raise ValueError("enemy roster must contain at least one enemy")
        if enemy_ai is not None:
            if not isinstance(enemy_ai, EnemyAI):
                raise TypeError("enemy_ai must be EnemyAI")
            roster = (
                EnemyRuntimeEntry(
                    definition=EnemyDefinition(
                        enemy_id="primary",
                        name="Primary Enemy",
                        activation_delay_ms=0,
                    ),
                    enemy_ai=enemy_ai,
                ),
            )
        else:
            assert enemies is not None
            roster = tuple(enemies)
            if not roster:
                raise ValueError("enemy roster must contain at least one enemy")
            if any(not isinstance(entry, EnemyRuntimeEntry) for entry in roster):
                raise TypeError("enemies must contain EnemyRuntimeEntry values")
        enemy_ids = [entry.definition.enemy_id for entry in roster]
        if len(set(enemy_ids)) != len(enemy_ids):
            raise ValueError("enemy_id values must be unique")

        self._roster = roster
        self._freshness_timeout_ms = freshness_timeout_ms
        self._last_parent_timestamp_ms: int | None = None
        self._last_fresh_parent_timestamp_ms: int | None = None
        self._last_snapshot_timestamp_ms: int | None = None
        self._active_timestamp_ms = 0
        self._continuity = False

    @property
    def snapshot(self) -> EnemySnapshot:
        return self._primary_entry.enemy_ai.snapshot

    @property
    def runtime_snapshot(self) -> EnemyRuntimeSnapshot:
        return EnemyRuntimeSnapshot(
            enemy=self.snapshot,
            enemies=self._roster_snapshots(),
            active_elapsed_ms=self._active_timestamp_ms,
            consumed_fresh_snapshot=False,
            producer_timestamp_ms=self._last_snapshot_timestamp_ms,
        )

    def update(
        self,
        worker_message: VisionWorkerMessage,
        *,
        parent_timestamp_ms: int,
        door_closed: bool = False,
    ) -> EnemySnapshot:
        return self.update_runtime(
            worker_message,
            parent_timestamp_ms=parent_timestamp_ms,
            door_closed=door_closed,
        ).enemy

    def update_runtime(
        self,
        worker_message: VisionWorkerMessage,
        *,
        parent_timestamp_ms: int,
        door_closed: bool = False,
    ) -> EnemyRuntimeSnapshot:
        tick = self.advance_clock(
            worker_message,
            parent_timestamp_ms=parent_timestamp_ms,
        )
        return self.apply_tick(tick, door_closed=door_closed)

    def advance_clock(
        self,
        worker_message: VisionWorkerMessage,
        *,
        parent_timestamp_ms: int,
    ) -> EnemyRuntimeTick:
        self._validate_parent_timestamp(parent_timestamp_ms)
        ready = (
            worker_message.status is VisionWorkerStatus.READY
            and worker_message.snapshot is not None
        )
        if not ready:
            self._continuity = False
            self._last_parent_timestamp_ms = parent_timestamp_ms
            return self._inactive_tick()

        assert worker_message.snapshot is not None
        producer_timestamp_ms = worker_message.snapshot.timestamp_ms
        self._validate_producer_timestamp(producer_timestamp_ms)
        if producer_timestamp_ms == self._last_snapshot_timestamp_ms:
            self._last_parent_timestamp_ms = parent_timestamp_ms
            return self._inactive_tick()

        active_delta_ms = 0
        if self._continuity:
            assert self._last_snapshot_timestamp_ms is not None
            assert self._last_fresh_parent_timestamp_ms is not None
            producer_delta_ms = (
                producer_timestamp_ms - self._last_snapshot_timestamp_ms
            )
            reception_delta_ms = (
                parent_timestamp_ms - self._last_fresh_parent_timestamp_ms
            )
            if (
                0 < producer_delta_ms <= self._freshness_timeout_ms
                and 0 <= reception_delta_ms <= self._freshness_timeout_ms
            ):
                active_delta_ms = producer_delta_ms
                self._active_timestamp_ms += active_delta_ms

        self._last_snapshot_timestamp_ms = producer_timestamp_ms
        self._last_fresh_parent_timestamp_ms = parent_timestamp_ms
        self._last_parent_timestamp_ms = parent_timestamp_ms
        self._continuity = True
        return EnemyRuntimeTick(
            active_elapsed_ms=self._active_timestamp_ms,
            active_delta_ms=active_delta_ms,
            consumed_fresh_snapshot=True,
            producer_timestamp_ms=producer_timestamp_ms,
            current_watched_camera=(
                worker_message.snapshot.current_watched_camera
            ),
        )

    def apply_tick(
        self,
        tick: EnemyRuntimeTick,
        *,
        door_closed: bool,
    ) -> EnemyRuntimeSnapshot:
        if not isinstance(door_closed, bool):
            raise TypeError("door_closed must be bool")
        if not tick.consumed_fresh_snapshot:
            return self.runtime_snapshot
        if tick.active_elapsed_ms != self._active_timestamp_ms:
            raise ValueError("tick does not match the current active clock")
        for entry in self._roster:
            definition = entry.definition
            enemy_ai = entry.enemy_ai
            if tick.active_elapsed_ms < definition.activation_delay_ms:
                continue
            if not enemy_ai.snapshot.started:
                enemy_ai.start(definition.activation_delay_ms)
            enemy_ai.update(
                tick.current_watched_camera,
                timestamp_ms=tick.active_elapsed_ms,
                door_closed=door_closed,
            )
        return EnemyRuntimeSnapshot(
            enemy=self.snapshot,
            enemies=self._roster_snapshots(),
            active_elapsed_ms=tick.active_elapsed_ms,
            consumed_fresh_snapshot=True,
            producer_timestamp_ms=tick.producer_timestamp_ms,
        )

    def reset(
        self,
        *,
        wait_for_new_snapshot_after_timestamp_ms: int | None = None,
    ) -> EnemySnapshot:
        if wait_for_new_snapshot_after_timestamp_ms is not None:
            self._validate_producer_timestamp(
                wait_for_new_snapshot_after_timestamp_ms
            )
        self._last_parent_timestamp_ms = None
        self._last_fresh_parent_timestamp_ms = None
        self._last_snapshot_timestamp_ms = (
            wait_for_new_snapshot_after_timestamp_ms
        )
        self._active_timestamp_ms = 0
        self._continuity = False
        for entry in self._roster:
            entry.enemy_ai.reset()
        return self.snapshot

    @property
    def _primary_entry(self) -> EnemyRuntimeEntry:
        return self._roster[0]

    def _roster_snapshots(self) -> tuple[EnemyRuntimeMemberSnapshot, ...]:
        return tuple(
            EnemyRuntimeMemberSnapshot(
                enemy_id=entry.definition.enemy_id,
                name=entry.definition.name,
                activation_delay_ms=entry.definition.activation_delay_ms,
                activation_remaining_ms=max(
                    0,
                    entry.definition.activation_delay_ms
                    - self._active_timestamp_ms,
                ),
                active=entry.enemy_ai.snapshot.started,
                enemy=entry.enemy_ai.snapshot,
            )
            for entry in self._roster
        )

    def _inactive_tick(self) -> EnemyRuntimeTick:
        return EnemyRuntimeTick(
            active_elapsed_ms=self._active_timestamp_ms,
            active_delta_ms=0,
            consumed_fresh_snapshot=False,
            producer_timestamp_ms=self._last_snapshot_timestamp_ms,
            current_watched_camera=None,
        )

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

    @staticmethod
    def _validate_producer_timestamp(timestamp_ms: int) -> None:
        if (
            not isinstance(timestamp_ms, int)
            or isinstance(timestamp_ms, bool)
            or timestamp_ms < 0
        ):
            raise ValueError("snapshot timestamp_ms must be a non-negative integer")
