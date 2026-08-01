from __future__ import annotations

import unittest
from dataclasses import replace

from src.application.attention_state import (
    VisionWorkerMessage,
    VisionWorkerStatus,
    inactive_attention_snapshot,
)
from src.application.enemy_runtime import (
    EnemyRuntime,
    EnemyRuntimeEntry,
)
from src.application.game_runtime import GameRuntime
from src.game.door import DoorState
from src.game.enemy import (
    EnemyDefinition,
    EnemyMoveOutcome,
    EnemyState,
)
from src.game.enemy_ai import EnemyAI, EnemyAIConfig
from src.game.game_session import (
    GameSession,
    GameSessionConfig,
    GameSessionStatus,
)
from src.game.power import PowerConfig, PowerSystem


class _ZeroRng:
    def random(self) -> float:
        return 0.0


class _OneRng:
    def random(self) -> float:
        return 0.999


def _message(
    status: VisionWorkerStatus,
    *,
    timestamp_ms: int = 0,
) -> VisionWorkerMessage:
    if status is not VisionWorkerStatus.READY:
        return VisionWorkerMessage(status)
    snapshot = replace(
        inactive_attention_snapshot(
            confirmation_ms=250,
            calibration_status="PROFILE",
            profile_version=2,
            profile_mirror=True,
            left_threshold=0.45,
            right_threshold=0.51,
        ),
        timestamp_ms=timestamp_ms,
    )
    return VisionWorkerMessage(status, snapshot=snapshot)


def _entry(
    enemy_id: str,
    name: str,
    *,
    activation_delay_ms: int,
    interval_ms: int = 100,
    probability: float = 1.0,
    succeeds: bool = True,
) -> EnemyRuntimeEntry:
    return EnemyRuntimeEntry(
        definition=EnemyDefinition(
            enemy_id=enemy_id,
            name=name,
            activation_delay_ms=activation_delay_ms,
        ),
        enemy_ai=EnemyAI(
            EnemyAIConfig(
                movement_check_interval_ms=interval_ms,
                movement_probability=probability,
            ),
            rng=_ZeroRng() if succeeds else _OneRng(),
        ),
    )


def _roster_runtime(
    *entries: EnemyRuntimeEntry,
    freshness_timeout_ms: int = 250,
) -> EnemyRuntime:
    return EnemyRuntime(
        enemies=entries,
        freshness_timeout_ms=freshness_timeout_ms,
    )


class EnemyDefinitionTests(unittest.TestCase):
    def test_identity_and_activation_delay_are_strict(self) -> None:
        definition = EnemyDefinition("watcher", "The Watcher", 250)

        self.assertEqual(definition.enemy_id, "watcher")
        self.assertEqual(definition.name, "The Watcher")
        self.assertEqual(definition.activation_delay_ms, 250)
        for invalid_id in ("", "   ", 1):
            with self.subTest(enemy_id=invalid_id):
                with self.assertRaises((TypeError, ValueError)):
                    EnemyDefinition(invalid_id, "Name", 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            EnemyDefinition("id", "Name", -1)


class MultiEnemyRuntimeTests(unittest.TestCase):
    def test_progressive_activation_uses_one_active_clock(self) -> None:
        runtime = _roster_runtime(
            _entry("primary", "Primary", activation_delay_ms=0),
            _entry("late", "Late", activation_delay_ms=200),
        )

        first = runtime.update_runtime(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=0,
        )
        at_100 = runtime.update_runtime(
            _message(VisionWorkerStatus.READY, timestamp_ms=1100),
            parent_timestamp_ms=100,
        )
        at_200 = runtime.update_runtime(
            _message(VisionWorkerStatus.READY, timestamp_ms=1200),
            parent_timestamp_ms=200,
        )
        at_300 = runtime.update_runtime(
            _message(VisionWorkerStatus.READY, timestamp_ms=1300),
            parent_timestamp_ms=300,
        )

        self.assertEqual(first.active_elapsed_ms, 0)
        self.assertTrue(first.enemies[0].active)
        self.assertFalse(first.enemies[1].active)
        self.assertEqual(first.enemies[1].activation_remaining_ms, 200)
        self.assertEqual(at_100.enemy.state, EnemyState.CAMERA_1)
        self.assertFalse(at_100.enemies[1].active)
        self.assertEqual(at_100.enemies[1].activation_remaining_ms, 100)
        self.assertTrue(at_200.enemies[1].active)
        self.assertEqual(at_200.enemies[1].enemy.state, EnemyState.SPAWN)
        self.assertEqual(at_300.enemies[1].enemy.state, EnemyState.CAMERA_1)
        self.assertEqual(at_300.active_elapsed_ms, 300)

    def test_technical_pause_does_not_activate_delayed_enemy(self) -> None:
        runtime = _roster_runtime(
            _entry("primary", "Primary", activation_delay_ms=0),
            _entry("late", "Late", activation_delay_ms=100),
        )
        runtime.update_runtime(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=0,
        )

        paused = runtime.update_runtime(
            _message(VisionWorkerStatus.STALE),
            parent_timestamp_ms=10_000,
        )
        recovered = runtime.update_runtime(
            _message(VisionWorkerStatus.READY, timestamp_ms=5000),
            parent_timestamp_ms=20_000,
        )

        self.assertFalse(paused.enemies[1].active)
        self.assertFalse(recovered.enemies[1].active)
        self.assertEqual(
            recovered.enemies[1].enemy.state,
            EnemyState.SPAWN,
        )
        self.assertEqual(recovered.enemies[1].activation_remaining_ms, 100)

    def test_inactive_enemy_cannot_move_or_attack_before_delay(self) -> None:
        runtime = _roster_runtime(
            _entry(
                "delayed",
                "Delayed attacker",
                activation_delay_ms=100,
                interval_ms=1,
            ),
        )
        runtime.update_runtime(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=0,
        )
        before_delay = runtime.update_runtime(
            _message(VisionWorkerStatus.READY, timestamp_ms=1099),
            parent_timestamp_ms=99,
        )
        at_delay = runtime.update_runtime(
            _message(VisionWorkerStatus.READY, timestamp_ms=1100),
            parent_timestamp_ms=100,
        )

        self.assertFalse(before_delay.enemies[0].active)
        self.assertEqual(before_delay.enemy.state, EnemyState.SPAWN)
        self.assertIsNone(before_delay.enemy.last_roll)
        self.assertTrue(at_delay.enemies[0].active)
        self.assertEqual(at_delay.enemy.state, EnemyState.SPAWN)

    def test_primary_enemy_api_aliases_first_roster_member(self) -> None:
        runtime = _roster_runtime(
            _entry("first", "First", activation_delay_ms=0),
            _entry("second", "Second", activation_delay_ms=0),
        )
        snapshot = runtime.update_runtime(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=0,
        )

        self.assertEqual(runtime.snapshot, snapshot.enemies[0].enemy)
        self.assertEqual(snapshot.enemy, snapshot.enemies[0].enemy)
        self.assertEqual(snapshot.enemies[0].enemy_id, "first")

    def test_duplicate_enemy_ids_and_ambiguous_construction_are_rejected(
        self,
    ) -> None:
        first = _entry("same", "First", activation_delay_ms=0)
        duplicate = _entry("same", "Second", activation_delay_ms=0)

        with self.assertRaisesRegex(ValueError, "unique"):
            _roster_runtime(first, duplicate)
        with self.assertRaisesRegex(ValueError, "either"):
            EnemyRuntime(first.enemy_ai, enemies=(first,))

    def test_reset_restores_entire_roster_and_activation_delays(self) -> None:
        runtime = _roster_runtime(
            _entry("primary", "Primary", activation_delay_ms=0),
            _entry("late", "Late", activation_delay_ms=100),
        )
        runtime.update_runtime(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=0,
        )
        moved = runtime.update_runtime(
            _message(VisionWorkerStatus.READY, timestamp_ms=1100),
            parent_timestamp_ms=100,
        )
        self.assertTrue(moved.enemies[1].active)

        reset_primary = runtime.reset(
            wait_for_new_snapshot_after_timestamp_ms=1100,
        )
        reset = runtime.runtime_snapshot

        self.assertEqual(reset_primary, reset.enemies[0].enemy)
        self.assertTrue(all(not item.active for item in reset.enemies))
        self.assertEqual(reset.enemies[1].activation_remaining_ms, 100)
        self.assertEqual(
            [item.enemy.state for item in reset.enemies],
            [EnemyState.SPAWN, EnemyState.SPAWN],
        )


class MultiEnemyGameRuntimeTests(unittest.TestCase):
    def _game(
        self,
        *entries: EnemyRuntimeEntry,
        power: PowerSystem | None = None,
        night_duration_ms: int = 10_000,
    ) -> GameRuntime:
        return GameRuntime(
            _roster_runtime(*entries),
            GameSession(
                GameSessionConfig(night_duration_ms=night_duration_ms)
            ),
            power=power,
        )

    def test_any_enemy_attack_causes_loss_while_primary_api_is_preserved(
        self,
    ) -> None:
        runtime = self._game(
            _entry(
                "primary",
                "Primary",
                activation_delay_ms=0,
                interval_ms=1,
                probability=0.0,
                succeeds=False,
            ),
            _entry(
                "attacker",
                "Attacker",
                activation_delay_ms=0,
                interval_ms=1,
            ),
        )
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=0),
            parent_timestamp_ms=0,
        )

        result = None
        for timestamp_ms in range(1, 6):
            result = runtime.update(
                _message(
                    VisionWorkerStatus.READY,
                    timestamp_ms=timestamp_ms,
                ),
                parent_timestamp_ms=timestamp_ms,
            )

        assert result is not None
        self.assertNotEqual(result.enemy.state, EnemyState.ATTACK)
        self.assertEqual(result.enemies[1].enemy.state, EnemyState.ATTACK)
        self.assertEqual(result.session.status, GameSessionStatus.LOST)

    def test_power_is_consumed_once_per_shared_tick(self) -> None:
        runtime = self._game(
            _entry("one", "One", activation_delay_ms=0),
            _entry("two", "Two", activation_delay_ms=0),
            power=PowerSystem(
                PowerConfig(
                    capacity=10.0,
                    passive_drain_per_second=1.0,
                    closed_door_drain_per_second=0.0,
                )
            ),
        )
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=0,
        )
        result = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1100),
            parent_timestamp_ms=100,
        )

        self.assertAlmostEqual(result.power.remaining, 9.9)

    def test_closed_door_blocks_every_enemy_at_door_without_rng(self) -> None:
        runtime = self._game(
            _entry(
                "one",
                "One",
                activation_delay_ms=0,
                interval_ms=1,
            ),
            _entry(
                "two",
                "Two",
                activation_delay_ms=0,
                interval_ms=1,
            ),
        )
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=0),
            parent_timestamp_ms=0,
        )
        for timestamp_ms in range(1, 5):
            runtime.update(
                _message(
                    VisionWorkerStatus.READY,
                    timestamp_ms=timestamp_ms,
                ),
                parent_timestamp_ms=timestamp_ms,
            )
        closed = runtime.toggle_door()

        result = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=5),
            parent_timestamp_ms=5,
        )

        self.assertEqual(closed.snapshot.state, DoorState.CLOSED)
        self.assertTrue(
            all(
                item.enemy.state is EnemyState.DOOR
                and item.enemy.last_outcome
                is EnemyMoveOutcome.BLOCKED_BY_DOOR
                and item.enemy.last_roll is None
                for item in result.enemies
            )
        )
        self.assertEqual(result.session.status, GameSessionStatus.PLAYING)

    def test_game_reset_restores_roster_and_delays(self) -> None:
        runtime = self._game(
            _entry("primary", "Primary", activation_delay_ms=0),
            _entry("late", "Late", activation_delay_ms=100),
            night_duration_ms=100,
        )
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=0),
            parent_timestamp_ms=0,
        )
        terminal = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=100),
            parent_timestamp_ms=100,
        )
        self.assertEqual(terminal.session.status, GameSessionStatus.WON)

        reset = runtime.reset()

        self.assertEqual(reset.session.status, GameSessionStatus.WAITING)
        self.assertEqual(reset.enemy, reset.enemies[0].enemy)
        self.assertTrue(all(not item.active for item in reset.enemies))
        self.assertEqual(reset.enemies[1].activation_remaining_ms, 100)


if __name__ == "__main__":
    unittest.main()
