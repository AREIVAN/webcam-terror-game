from __future__ import annotations

import ast
import math
import unittest
from pathlib import Path

from src.game.difficulty import (
    DIFFICULTY_PRESETS,
    DifficultyLevel,
    DifficultyPreset,
    all_difficulty_presets,
    get_difficulty_preset,
)


class DifficultyPresetTests(unittest.TestCase):
    def test_authored_levels_are_complete_and_immutable(self) -> None:
        self.assertEqual(
            tuple(DIFFICULTY_PRESETS),
            (DifficultyLevel.EASY, DifficultyLevel.NORMAL, DifficultyLevel.HARD),
        )
        self.assertEqual(
            tuple(preset.level for preset in all_difficulty_presets()),
            (DifficultyLevel.EASY, DifficultyLevel.NORMAL, DifficultyLevel.HARD),
        )
        with self.assertRaises(AttributeError):
            get_difficulty_preset(DifficultyLevel.NORMAL).power_capacity = 1.0  # type: ignore[misc]

    def test_harder_presets_increase_pressure_coherently(self) -> None:
        easy = get_difficulty_preset("easy")
        normal = get_difficulty_preset(DifficultyLevel.NORMAL)
        hard = get_difficulty_preset("HARD")

        self.assertLess(easy.enemy_check_interval_ms, easy.night_duration_ms)
        self.assertLess(easy.second_enemy_activation_ms, easy.night_duration_ms)
        self.assertGreaterEqual(easy.second_enemy_activation_ms, normal.second_enemy_activation_ms)
        self.assertGreaterEqual(normal.second_enemy_activation_ms, hard.second_enemy_activation_ms)
        self.assertLessEqual(easy.enemy_move_probability, normal.enemy_move_probability)
        self.assertLessEqual(normal.enemy_move_probability, hard.enemy_move_probability)
        self.assertGreaterEqual(easy.power_capacity, normal.power_capacity)
        self.assertGreaterEqual(normal.power_capacity, hard.power_capacity)
        self.assertGreaterEqual(
            easy.lurker_unobserved_checks_required,
            normal.lurker_unobserved_checks_required,
        )
        self.assertGreaterEqual(
            normal.lurker_unobserved_checks_required,
            hard.lurker_unobserved_checks_required,
        )

    def test_alias_names_and_invalid_values_are_handled(self) -> None:
        preset = DifficultyPreset(
            level=DifficultyLevel.NORMAL,
            movement_check_interval_ms=1,
            movement_probability=0.1,
            second_enemy_activation_ms=1,
            second_enemy_check_interval_ms=1,
            second_enemy_movement_probability=0.1,
            power_capacity=1.0,
            passive_drain_per_second=0.1,
            closed_door_drain_per_second=0.1,
            lurker_unobserved_checks_required=1,
        )
        self.assertEqual(preset.enemy_check_interval_ms, 1)
        self.assertEqual(preset.enemy_move_probability, 0.1)
        with self.assertRaises(ValueError):
            DifficultyPreset(level=DifficultyLevel.NORMAL, movement_probability=math.nan)
        with self.assertRaises(ValueError):
            get_difficulty_preset("nightmare")
        with self.assertRaises(TypeError):
            get_difficulty_preset(1)  # type: ignore[arg-type]

    def test_module_has_no_visual_infrastructure_dependency(self) -> None:
        path = Path(__file__).resolve().parents[1] / "src" / "game" / "difficulty.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
        self.assertFalse(
            any(module.split(".", 1)[0] in {"pygame", "cv2", "mediapipe"} for module in modules),
            modules,
        )


if __name__ == "__main__":
    unittest.main()
