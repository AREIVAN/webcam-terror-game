from __future__ import annotations

import ast
import unittest
from pathlib import Path

from src.game.enemy import EnemyState
from src.game.game_session import (
    GameSession,
    GameSessionConfig,
    GameSessionEventType,
    GameSessionStatus,
)


class GameSessionTests(unittest.TestCase):
    def test_waiting_starts_playing_on_first_update(self) -> None:
        session = GameSession(GameSessionConfig(night_duration_ms=1000))

        started = session.update(
            EnemyState.SPAWN,
            active_elapsed_ms=0,
        )

        self.assertEqual(started.snapshot.status, GameSessionStatus.PLAYING)
        self.assertEqual(started.event.type, GameSessionEventType.STARTED)
        self.assertEqual(started.snapshot.active_elapsed_ms, 0)

    def test_wins_at_exact_duration_but_not_one_ms_before(self) -> None:
        session = GameSession(GameSessionConfig(night_duration_ms=1000))
        session.update(EnemyState.SPAWN, active_elapsed_ms=0)

        before = session.update(
            EnemyState.CAMERA_1,
            active_elapsed_ms=999,
        )
        won = session.update(
            EnemyState.CAMERA_1,
            active_elapsed_ms=1000,
        )

        self.assertEqual(before.snapshot.status, GameSessionStatus.PLAYING)
        self.assertEqual(before.snapshot.remaining_ms, 1)
        self.assertEqual(won.snapshot.status, GameSessionStatus.WON)
        self.assertEqual(won.snapshot.progress, 1.0)
        self.assertEqual(won.event.type, GameSessionEventType.WON)

    def test_attack_causes_loss(self) -> None:
        session = GameSession()
        session.update(EnemyState.SPAWN, active_elapsed_ms=0)

        lost = session.update(
            EnemyState.ATTACK,
            active_elapsed_ms=1234,
        )

        self.assertEqual(lost.snapshot.status, GameSessionStatus.LOST)
        self.assertEqual(lost.event.type, GameSessionEventType.LOST)

    def test_attack_wins_precedence_over_duration(self) -> None:
        session = GameSession(GameSessionConfig(night_duration_ms=1000))
        session.update(EnemyState.SPAWN, active_elapsed_ms=0)

        simultaneous = session.update(
            EnemyState.ATTACK,
            active_elapsed_ms=1000,
        )

        self.assertEqual(simultaneous.snapshot.status, GameSessionStatus.LOST)
        self.assertEqual(simultaneous.event.type, GameSessionEventType.LOST)

    def test_terminal_states_freeze_until_reset(self) -> None:
        session = GameSession(GameSessionConfig(night_duration_ms=100))
        terminal = session.update(
            EnemyState.CAMERA_1,
            active_elapsed_ms=100,
        ).snapshot

        frozen = session.update(
            EnemyState.ATTACK,
            active_elapsed_ms=999,
        ).snapshot
        reset = session.reset()

        self.assertEqual(terminal.status, GameSessionStatus.WON)
        self.assertEqual(frozen, terminal)
        self.assertEqual(reset.status, GameSessionStatus.WAITING)
        self.assertEqual(reset.active_elapsed_ms, 0)
        self.assertEqual(reset.remaining_ms, 100)

    def test_config_and_elapsed_contracts_are_strict(self) -> None:
        for duration in (0, -1, True, 1.5):
            with self.subTest(duration=duration):
                with self.assertRaises(ValueError):
                    GameSessionConfig(  # type: ignore[arg-type]
                        night_duration_ms=duration
                    )

        session = GameSession()
        for elapsed in (-1, True, 1.5, float("nan")):
            with self.subTest(elapsed=elapsed):
                with self.assertRaises(ValueError):
                    session.update(  # type: ignore[arg-type]
                        EnemyState.SPAWN,
                        active_elapsed_ms=elapsed,
                    )

        session.update(EnemyState.SPAWN, active_elapsed_ms=10)
        before = session.snapshot
        with self.assertRaisesRegex(ValueError, "monotonic"):
            session.update(EnemyState.SPAWN, active_elapsed_ms=9)
        self.assertEqual(session.snapshot, before)

    def test_game_session_module_has_no_infrastructure_dependencies(self) -> None:
        path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "game"
            / "game_session.py"
        )
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)

        self.assertFalse(
            any(
                module.split(".", 1)[0] in {"pygame", "cv2", "mediapipe"}
                or module.startswith("src.vision")
                or module.startswith("src.integration")
                or module.startswith("src.application")
                for module in modules
            ),
            modules,
        )


if __name__ == "__main__":
    unittest.main()
