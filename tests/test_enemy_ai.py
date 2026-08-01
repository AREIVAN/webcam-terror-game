from __future__ import annotations

import ast
import unittest
from pathlib import Path

from src.game.camera_observation import CameraId
from src.game.enemy import (
    ENEMY_ROUTE,
    EnemyMoveOutcome,
    EnemyPattern,
    EnemyState,
    watchable_camera_for_state,
)
from src.game.enemy_ai import EnemyAI, EnemyAIConfig


class _SequenceRng:
    def __init__(self, *values: float) -> None:
        self._values = iter(values)
        self.calls = 0

    def random(self) -> float:
        self.calls += 1
        return next(self._values)


class EnemyAITests(unittest.TestCase):
    def test_enemy_state_enum_has_exact_phase_6_contract(self) -> None:
        self.assertEqual(
            tuple(state.value for state in EnemyState),
            (
                "SPAWN",
                "CAMERA_1",
                "CAMERA_2",
                "HALLWAY",
                "DOOR",
                "ATTACK",
            ),
        )

    def test_route_advances_exactly_one_state_and_attack_is_terminal(self) -> None:
        ai = EnemyAI(
            EnemyAIConfig(
                movement_check_interval_ms=10,
                movement_probability=1.0,
            ),
            rng=_SequenceRng(*([0.0] * 5)),
        )
        states = [ai.start(0).state]

        for timestamp_ms in range(10, 60, 10):
            states.append(
                ai.update(None, timestamp_ms=timestamp_ms).snapshot.state
            )

        terminal = ai.update(None, timestamp_ms=1000).snapshot
        self.assertEqual(tuple(states), ENEMY_ROUTE)
        self.assertEqual(terminal.state, EnemyState.ATTACK)
        self.assertEqual(terminal.last_outcome, EnemyMoveOutcome.TERMINAL)
        self.assertIsNone(terminal.next_check_ms)

    def test_waits_at_2999_and_checks_at_3000_ms(self) -> None:
        ai = EnemyAI(rng=_SequenceRng(0.0))
        ai.start(0)

        waiting = ai.update(None, timestamp_ms=2999)
        advanced = ai.update(None, timestamp_ms=3000)

        self.assertIsNone(waiting.event)
        self.assertEqual(waiting.snapshot.state, EnemyState.SPAWN)
        self.assertEqual(waiting.snapshot.remaining_ms, 1)
        self.assertEqual(advanced.snapshot.state, EnemyState.CAMERA_1)
        self.assertEqual(
            advanced.snapshot.last_outcome,
            EnemyMoveOutcome.ADVANCED,
        )

    def test_watched_camera_blocks_without_consuming_rng(self) -> None:
        rng = _SequenceRng(0.0, 0.0)
        ai = EnemyAI(
            EnemyAIConfig(movement_probability=1.0),
            rng=rng,
        )
        ai.start(0)
        ai.update(None, timestamp_ms=3000)

        blocked = ai.update(CameraId.CAMERA_1, timestamp_ms=6000)

        self.assertEqual(blocked.snapshot.state, EnemyState.CAMERA_1)
        self.assertEqual(
            blocked.snapshot.last_outcome,
            EnemyMoveOutcome.BLOCKED,
        )
        self.assertIsNone(blocked.snapshot.last_roll)
        self.assertEqual(rng.calls, 1)

    def test_unobserved_roll_can_fail_or_advance(self) -> None:
        failed_ai = EnemyAI(
            EnemyAIConfig(movement_probability=0.35),
            rng=_SequenceRng(0.80),
        )
        failed_ai.start(0)
        failed = failed_ai.update(None, timestamp_ms=3000).snapshot

        advanced_ai = EnemyAI(
            EnemyAIConfig(movement_probability=0.35),
            rng=_SequenceRng(0.20),
        )
        advanced_ai.start(0)
        advanced = advanced_ai.update(None, timestamp_ms=3000).snapshot

        self.assertEqual(failed.state, EnemyState.SPAWN)
        self.assertEqual(failed.last_outcome, EnemyMoveOutcome.ROLL_FAILED)
        self.assertEqual(failed.last_roll, 0.80)
        self.assertEqual(advanced.state, EnemyState.CAMERA_1)
        self.assertEqual(advanced.last_outcome, EnemyMoveOutcome.ADVANCED)

    def test_lurker_requires_consecutive_unobserved_checks_before_rolling(self) -> None:
        rng = _SequenceRng(0.0)
        ai = EnemyAI(
            EnemyAIConfig(
                movement_check_interval_ms=1,
                movement_probability=1.0,
                pattern=EnemyPattern.LURKER,
                unobserved_checks_required=2,
            ),
            rng=rng,
        )
        ai.start(0)

        waiting = ai.update(None, timestamp_ms=1)
        advanced = ai.update(None, timestamp_ms=2)

        self.assertEqual(waiting.snapshot.state, EnemyState.SPAWN)
        self.assertEqual(
            waiting.snapshot.last_outcome,
            EnemyMoveOutcome.PATTERN_WAITING,
        )
        self.assertEqual(waiting.snapshot.unobserved_streak, 1)
        self.assertEqual(advanced.snapshot.state, EnemyState.CAMERA_1)
        self.assertEqual(advanced.snapshot.pattern, EnemyPattern.LURKER)
        self.assertEqual(advanced.snapshot.unobserved_streak, 0)
        self.assertEqual(rng.calls, 1)

    def test_lurker_observation_breaks_the_unobserved_streak(self) -> None:
        ai = EnemyAI(
            EnemyAIConfig(
                movement_check_interval_ms=1,
                movement_probability=1.0,
                pattern=EnemyPattern.LURKER,
                unobserved_checks_required=2,
            ),
            rng=_SequenceRng(0.0),
        )
        ai.start(0)
        ai.update(None, timestamp_ms=1)
        ai.update(None, timestamp_ms=2)
        blocked = ai.update(CameraId.CAMERA_1, timestamp_ms=3)
        next_unobserved = ai.update(None, timestamp_ms=4)

        self.assertEqual(blocked.snapshot.last_outcome, EnemyMoveOutcome.BLOCKED)
        self.assertEqual(blocked.snapshot.unobserved_streak, 0)
        self.assertEqual(
            next_unobserved.snapshot.last_outcome,
            EnemyMoveOutcome.PATTERN_WAITING,
        )

    def test_pattern_configuration_boundaries(self) -> None:
        with self.assertRaises(TypeError):
            EnemyAIConfig(pattern="LURKER")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            EnemyAIConfig(unobserved_checks_required=0)

    def test_hallway_is_blocked_by_camera_3(self) -> None:
        rng = _SequenceRng(0.0, 0.0, 0.0, 0.0)
        ai = EnemyAI(
            EnemyAIConfig(
                movement_check_interval_ms=1,
                movement_probability=1.0,
            ),
            rng=rng,
        )
        ai.start(0)
        ai.update(None, timestamp_ms=1)
        ai.update(None, timestamp_ms=2)
        hallway = ai.update(None, timestamp_ms=3).snapshot

        blocked = ai.update(CameraId.CAMERA_3, timestamp_ms=4).snapshot

        self.assertEqual(hallway.state, EnemyState.HALLWAY)
        self.assertEqual(blocked.state, EnemyState.HALLWAY)
        self.assertEqual(blocked.last_outcome, EnemyMoveOutcome.BLOCKED)
        self.assertEqual(rng.calls, 3)

    def test_door_is_not_watchable_and_cannot_be_blocked(self) -> None:
        ai = EnemyAI(
            EnemyAIConfig(
                movement_check_interval_ms=1,
                movement_probability=1.0,
            ),
            rng=_SequenceRng(*([0.0] * 5)),
        )
        ai.start(0)
        for timestamp_ms in range(1, 5):
            door = ai.update(None, timestamp_ms=timestamp_ms).snapshot

        attack = ai.update(CameraId.CAMERA_1, timestamp_ms=5).snapshot

        self.assertEqual(door.state, EnemyState.DOOR)
        self.assertIsNone(door.watchable_camera)
        self.assertEqual(attack.state, EnemyState.ATTACK)
        self.assertEqual(attack.last_outcome, EnemyMoveOutcome.ADVANCED)

    def test_closed_door_blocks_door_state_without_consuming_rng(self) -> None:
        rng = _SequenceRng(*([0.0] * 5))
        ai = EnemyAI(
            EnemyAIConfig(
                movement_check_interval_ms=1,
                movement_probability=1.0,
            ),
            rng=rng,
        )
        ai.start(0)
        for timestamp_ms in range(1, 5):
            ai.update(None, timestamp_ms=timestamp_ms)

        blocked = ai.update(
            None,
            timestamp_ms=5,
            door_closed=True,
        ).snapshot

        self.assertEqual(blocked.state, EnemyState.DOOR)
        self.assertEqual(
            blocked.last_outcome,
            EnemyMoveOutcome.BLOCKED_BY_DOOR,
        )
        self.assertIsNone(blocked.last_roll)
        self.assertEqual(rng.calls, 4)

    def test_open_door_can_fail_or_advance_to_attack(self) -> None:
        for roll, expected_state, expected_outcome in (
            (0.8, EnemyState.DOOR, EnemyMoveOutcome.ROLL_FAILED),
            (0.1, EnemyState.ATTACK, EnemyMoveOutcome.ADVANCED),
        ):
            with self.subTest(roll=roll):
                rng = _SequenceRng(0.0, 0.0, 0.0, 0.0, roll)
                ai = EnemyAI(
                    EnemyAIConfig(
                        movement_check_interval_ms=1,
                        movement_probability=0.5,
                    ),
                    rng=rng,
                )
                ai.start(0)
                for timestamp_ms in range(1, 5):
                    ai.update(None, timestamp_ms=timestamp_ms)

                result = ai.update(
                    None,
                    timestamp_ms=5,
                    door_closed=False,
                ).snapshot

                self.assertEqual(result.state, expected_state)
                self.assertEqual(result.last_outcome, expected_outcome)

    def test_closed_door_does_not_affect_non_door_states(self) -> None:
        ai = EnemyAI(
            EnemyAIConfig(
                movement_check_interval_ms=1,
                movement_probability=1.0,
            ),
            rng=_SequenceRng(0.0),
        )
        ai.start(0)

        result = ai.update(
            None,
            timestamp_ms=1,
            door_closed=True,
        ).snapshot

        self.assertEqual(result.state, EnemyState.CAMERA_1)

    def test_long_stall_processes_at_most_one_check_from_now(self) -> None:
        ai = EnemyAI(rng=_SequenceRng(0.0, 0.0))
        ai.start(0)

        after_stall = ai.update(None, timestamp_ms=30_000).snapshot

        self.assertEqual(after_stall.state, EnemyState.CAMERA_1)
        self.assertEqual(after_stall.next_check_ms, 33_000)

    def test_regressive_timestamp_rejects_without_partial_mutation(self) -> None:
        ai = EnemyAI(rng=_SequenceRng(0.0))
        ai.start(100)
        ai.update(None, timestamp_ms=200)
        before = ai.snapshot

        with self.assertRaisesRegex(ValueError, "monotonic"):
            ai.update(None, timestamp_ms=199)

        self.assertEqual(ai.snapshot, before)

    def test_reset_replays_seeded_rng_sequence(self) -> None:
        ai = EnemyAI(
            EnemyAIConfig(
                movement_check_interval_ms=1,
                movement_probability=0.5,
                seed=1234,
            )
        )
        ai.start(0)
        first = ai.update(None, timestamp_ms=1).snapshot

        reset = ai.reset()
        ai.start(0)
        repeated = ai.update(None, timestamp_ms=1).snapshot

        self.assertFalse(reset.started)
        self.assertEqual(first.last_roll, repeated.last_roll)
        self.assertEqual(first.state, repeated.state)

    def test_state_to_camera_mapping_is_explicit(self) -> None:
        expected = {
            EnemyState.SPAWN: None,
            EnemyState.CAMERA_1: CameraId.CAMERA_1,
            EnemyState.CAMERA_2: CameraId.CAMERA_2,
            EnemyState.HALLWAY: CameraId.CAMERA_3,
            EnemyState.DOOR: None,
            EnemyState.ATTACK: None,
        }
        self.assertEqual(
            {state: watchable_camera_for_state(state) for state in EnemyState},
            expected,
        )

    def test_config_boundaries(self) -> None:
        EnemyAIConfig(movement_check_interval_ms=1, movement_probability=0.0)
        EnemyAIConfig(movement_check_interval_ms=1, movement_probability=1.0)
        for interval in (0, -1, True, 1.5):
            with self.subTest(interval=interval):
                with self.assertRaises(ValueError):
                    EnemyAIConfig(  # type: ignore[arg-type]
                        movement_check_interval_ms=interval
                    )
        for probability in (-0.1, 1.1, float("nan"), True):
            with self.subTest(probability=probability):
                with self.assertRaises(ValueError):
                    EnemyAIConfig(movement_probability=probability)
        with self.assertRaises(ValueError):
            EnemyAIConfig(seed=True)

    def test_game_modules_do_not_import_infrastructure_or_ui(self) -> None:
        game_dir = Path(__file__).resolve().parents[1] / "src" / "game"
        forbidden = {"cv2", "mediapipe", "pygame"}

        for path in game_dir.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            modules: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules.append(node.module)

            with self.subTest(path=path.name):
                self.assertFalse(
                    any(
                        module.split(".", 1)[0] in forbidden
                        or module.startswith("src.vision")
                        or module.startswith("src.integration")
                        or module.startswith("src.ui")
                        or module.startswith("src.application")
                        for module in modules
                    ),
                    modules,
                )


if __name__ == "__main__":
    unittest.main()
