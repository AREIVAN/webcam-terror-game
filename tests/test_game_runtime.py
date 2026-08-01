from __future__ import annotations

import unittest
from dataclasses import replace

from src.application.attention_state import (
    VisionWorkerMessage,
    VisionWorkerStatus,
    inactive_attention_snapshot,
)
from src.application.enemy_runtime import EnemyRuntime
from src.application.game_runtime import GameRuntime
from src.game.enemy import EnemyState
from src.game.enemy_ai import EnemyAI, EnemyAIConfig
from src.game.door import DoorState
from src.game.game_session import (
    GameSession,
    GameSessionConfig,
    GameSessionStatus,
)
from src.game.power import PowerConfig, PowerSystem


def _message(
    status: VisionWorkerStatus,
    *,
    timestamp_ms: int = 0,
    face_detected: bool = False,
    eyes_open: bool = False,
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
        face_detected=face_detected,
        eyes_open=eyes_open,
    )
    return VisionWorkerMessage(VisionWorkerStatus.READY, snapshot=snapshot)


def _runtime(
    *,
    night_duration_ms: int = 1000,
    enemy_interval_ms: int = 10_000,
    enemy_probability: float = 0.0,
    seed: int | None = 42,
    power_config: PowerConfig | None = None,
) -> GameRuntime:
    return GameRuntime(
        EnemyRuntime(
            EnemyAI(
                EnemyAIConfig(
                    movement_check_interval_ms=enemy_interval_ms,
                    movement_probability=enemy_probability,
                    seed=seed,
                )
            ),
            freshness_timeout_ms=250,
        ),
        GameSession(
            GameSessionConfig(night_duration_ms=night_duration_ms)
        ),
        power=PowerSystem(power_config),
    )


class GameRuntimeTests(unittest.TestCase):
    def test_first_fresh_snapshot_starts_playing_at_zero(self) -> None:
        runtime = _runtime()

        waiting = runtime.update(
            _message(VisionWorkerStatus.LOADING),
            parent_timestamp_ms=0,
        )
        playing = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=100,
        )

        self.assertEqual(waiting.session.status, GameSessionStatus.WAITING)
        self.assertEqual(playing.session.status, GameSessionStatus.PLAYING)
        self.assertEqual(playing.session.active_elapsed_ms, 0)

    def test_first_ready_never_depletes_tiny_positive_capacity(self) -> None:
        runtime = _runtime(
            power_config=PowerConfig(
                capacity=1e-13,
                passive_drain_per_second=1.0,
                closed_door_drain_per_second=1.0,
            )
        )

        first = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=0,
        )

        self.assertEqual(first.session.status, GameSessionStatus.PLAYING)
        self.assertEqual(first.power.remaining, 1e-13)
        self.assertFalse(first.power.depleted)

    def test_technical_states_duplicates_and_gaps_do_not_advance_night(
        self,
    ) -> None:
        runtime = _runtime()
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=0,
        )
        charged = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1050),
            parent_timestamp_ms=50,
        )
        duplicate = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1050),
            parent_timestamp_ms=500,
        )
        stale = runtime.update(
            _message(VisionWorkerStatus.STALE),
            parent_timestamp_ms=1000,
        )
        recovered = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=5000),
            parent_timestamp_ms=2000,
        )

        self.assertEqual(charged.session.active_elapsed_ms, 50)
        self.assertEqual(duplicate.session.active_elapsed_ms, 50)
        self.assertEqual(stale.session.active_elapsed_ms, 50)
        self.assertEqual(recovered.session.active_elapsed_ms, 50)

    def test_fresh_no_face_and_closed_eyes_advance_night(self) -> None:
        runtime = _runtime(night_duration_ms=100)
        runtime.update(
            _message(
                VisionWorkerStatus.READY,
                timestamp_ms=1000,
                face_detected=False,
                eyes_open=False,
            ),
            parent_timestamp_ms=0,
        )
        won = runtime.update(
            _message(
                VisionWorkerStatus.READY,
                timestamp_ms=1100,
                face_detected=True,
                eyes_open=False,
            ),
            parent_timestamp_ms=100,
        )

        self.assertEqual(won.session.status, GameSessionStatus.WON)
        self.assertEqual(won.session.active_elapsed_ms, 100)

    def test_attack_loses_and_freezes_enemy_and_night(self) -> None:
        runtime = _runtime(
            night_duration_ms=1000,
            enemy_interval_ms=1,
            enemy_probability=1.0,
        )
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=0),
            parent_timestamp_ms=0,
        )
        lost = None
        for timestamp_ms in range(1, 6):
            lost = runtime.update(
                _message(
                    VisionWorkerStatus.READY,
                    timestamp_ms=timestamp_ms,
                ),
                parent_timestamp_ms=timestamp_ms,
            )

        assert lost is not None
        frozen = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=500),
            parent_timestamp_ms=500,
        )

        self.assertEqual(lost.enemy.state, EnemyState.ATTACK)
        self.assertEqual(lost.session.status, GameSessionStatus.LOST)
        self.assertEqual(frozen.enemy, lost.enemy)
        self.assertEqual(frozen.session, lost.session)

    def test_restart_clears_attack_and_waits_for_new_producer_timestamp(
        self,
    ) -> None:
        runtime = _runtime(
            night_duration_ms=1000,
            enemy_interval_ms=1,
            enemy_probability=1.0,
        )
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=0),
            parent_timestamp_ms=0,
        )
        for timestamp_ms in range(1, 6):
            runtime.update(
                _message(
                    VisionWorkerStatus.READY,
                    timestamp_ms=timestamp_ms,
                ),
                parent_timestamp_ms=timestamp_ms,
            )
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=20),
            parent_timestamp_ms=20,
        )

        reset = runtime.reset()
        repeated = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=20),
            parent_timestamp_ms=100,
        )
        restarted = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=21),
            parent_timestamp_ms=101,
        )

        self.assertEqual(reset.session.status, GameSessionStatus.WAITING)
        self.assertEqual(reset.enemy.state, EnemyState.SPAWN)
        self.assertFalse(reset.enemy.started)
        self.assertEqual(repeated.session.status, GameSessionStatus.WAITING)
        self.assertFalse(repeated.enemy.started)
        self.assertEqual(restarted.session.status, GameSessionStatus.PLAYING)
        self.assertTrue(restarted.enemy.started)
        self.assertEqual(restarted.session.active_elapsed_ms, 0)

    def test_invalid_producer_timestamp_has_no_runtime_partial_mutation(
        self,
    ) -> None:
        runtime = _runtime()
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=100),
            parent_timestamp_ms=10,
        )
        invalid = _message(VisionWorkerStatus.READY, timestamp_ms=101)
        assert invalid.snapshot is not None
        invalid = VisionWorkerMessage(
            VisionWorkerStatus.READY,
            snapshot=replace(invalid.snapshot, timestamp_ms=-1),
        )

        with self.assertRaises(ValueError):
            runtime.update(invalid, parent_timestamp_ms=20)

        recovered = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=101),
            parent_timestamp_ms=15,
        )
        self.assertTrue(recovered.consumed_fresh_snapshot)
        self.assertEqual(recovered.session.active_elapsed_ms, 1)

    def test_explicit_seed_replays_same_rolls_after_restart(self) -> None:
        runtime = _runtime(
            night_duration_ms=1000,
            enemy_interval_ms=1,
            enemy_probability=1.0,
            seed=1234,
        )
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=0),
            parent_timestamp_ms=0,
        )
        first_rolls: list[float | None] = []
        for timestamp_ms in range(1, 6):
            update = runtime.update(
                _message(
                    VisionWorkerStatus.READY,
                    timestamp_ms=timestamp_ms,
                ),
                parent_timestamp_ms=timestamp_ms,
            )
            first_rolls.append(update.enemy.last_roll)

        runtime.reset()
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=5),
            parent_timestamp_ms=100,
        )
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=100),
            parent_timestamp_ms=101,
        )
        repeated_rolls: list[float | None] = []
        for offset in range(1, 6):
            update = runtime.update(
                _message(
                    VisionWorkerStatus.READY,
                    timestamp_ms=100 + offset,
                ),
                parent_timestamp_ms=101 + offset,
            )
            repeated_rolls.append(update.enemy.last_roll)

        self.assertEqual(repeated_rolls, first_rolls)

    def test_technical_pause_does_not_drain_but_fresh_closed_eyes_does(
        self,
    ) -> None:
        runtime = _runtime(
            night_duration_ms=10_000,
            power_config=PowerConfig(
                capacity=10.0,
                passive_drain_per_second=1.0,
                closed_door_drain_per_second=0.0,
            ),
        )
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=0,
        )
        paused = runtime.update(
            _message(VisionWorkerStatus.STALE),
            parent_timestamp_ms=100,
        )
        recovered = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=2000),
            parent_timestamp_ms=200,
        )
        drained = runtime.update(
            _message(
                VisionWorkerStatus.READY,
                timestamp_ms=2100,
                face_detected=True,
                eyes_open=False,
            ),
            parent_timestamp_ms=300,
        )

        self.assertEqual(paused.power.remaining, 10.0)
        self.assertEqual(recovered.power.remaining, 10.0)
        self.assertAlmostEqual(drained.power.remaining, 9.9)

    def test_depletion_opens_door_before_coincident_enemy_check(self) -> None:
        runtime = _runtime(
            night_duration_ms=1000,
            enemy_interval_ms=1,
            enemy_probability=1.0,
            power_config=PowerConfig(
                capacity=0.001,
                passive_drain_per_second=0.0,
                closed_door_drain_per_second=1.0,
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
        self.assertTrue(result.power.depleted)
        self.assertEqual(result.door.state, DoorState.OPEN)
        self.assertEqual(result.enemy.state, EnemyState.ATTACK)
        self.assertEqual(result.session.status, GameSessionStatus.LOST)

    def test_terminal_freezes_power_and_door(self) -> None:
        runtime = _runtime(
            night_duration_ms=100,
            enemy_interval_ms=10_000,
            power_config=PowerConfig(
                capacity=10.0,
                passive_drain_per_second=1.0,
                closed_door_drain_per_second=2.0,
            ),
        )
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=0),
            parent_timestamp_ms=0,
        )
        runtime.toggle_door()
        won = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=100),
            parent_timestamp_ms=100,
        )
        frozen = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=200),
            parent_timestamp_ms=200,
        )
        ignored = runtime.toggle_door()

        self.assertEqual(won.session.status, GameSessionStatus.WON)
        self.assertEqual(frozen.power, won.power)
        self.assertEqual(frozen.door, won.door)
        self.assertIsNone(ignored.event)

    def test_restart_restores_full_power_and_open_door(self) -> None:
        runtime = _runtime(
            night_duration_ms=100,
            enemy_interval_ms=10_000,
            power_config=PowerConfig(
                capacity=8.0,
                passive_drain_per_second=1.0,
                closed_door_drain_per_second=2.0,
            ),
        )
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=0),
            parent_timestamp_ms=0,
        )
        runtime.toggle_door()
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=100),
            parent_timestamp_ms=100,
        )

        reset = runtime.reset()

        self.assertEqual(reset.session.status, GameSessionStatus.WAITING)
        self.assertEqual(reset.door.state, DoorState.OPEN)
        self.assertEqual(reset.power.remaining, 8.0)
        self.assertFalse(reset.power.depleted)

    def test_door_toggle_is_playing_only_and_power_out_disables_it(
        self,
    ) -> None:
        runtime = _runtime(
            night_duration_ms=10_000,
            enemy_interval_ms=10_000,
            power_config=PowerConfig(
                capacity=0.001,
                passive_drain_per_second=1.0,
                closed_door_drain_per_second=0.0,
            ),
        )
        waiting = runtime.toggle_door()
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=0),
            parent_timestamp_ms=0,
        )
        closed = runtime.toggle_door()
        opened = runtime.toggle_door()
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1),
            parent_timestamp_ms=1,
        )
        denied = runtime.toggle_door()

        self.assertIsNone(waiting.event)
        self.assertEqual(closed.snapshot.state, DoorState.CLOSED)
        self.assertEqual(opened.snapshot.state, DoorState.OPEN)
        self.assertTrue(runtime.snapshot.power.depleted)
        self.assertEqual(denied.snapshot.state, DoorState.OPEN)
        self.assertIsNone(denied.event)


if __name__ == "__main__":
    unittest.main()
