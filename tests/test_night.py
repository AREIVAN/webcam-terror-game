from __future__ import annotations

import unittest

from src.game.difficulty import DifficultyLevel
from src.game.night import (
    NIGHT_DEFINITIONS,
    NightDefinition,
    NightNumber,
    get_night_definition,
    is_night_unlocked,
    next_night_number,
    unlocked_night_numbers,
    unlocked_nights,
)


class NightDefinitionTests(unittest.TestCase):
    def test_nights_one_to_three_are_authored_in_order(self) -> None:
        self.assertEqual(tuple(night.number for night in NIGHT_DEFINITIONS), (1, 2, 3))
        self.assertEqual(
            tuple(night.difficulty for night in NIGHT_DEFINITIONS),
            (DifficultyLevel.EASY, DifficultyLevel.NORMAL, DifficultyLevel.HARD),
        )
        self.assertEqual(NIGHT_DEFINITIONS[0].enemy_ids, ("watcher",))
        self.assertEqual(NIGHT_DEFINITIONS[1].enemy_ids, ("watcher", "lurker"))
        self.assertEqual(NIGHT_DEFINITIONS[2].enemy_ids, ("watcher", "lurker"))
        self.assertIs(get_night_definition(NightNumber.NIGHT_1), NIGHT_DEFINITIONS[0])

    def test_unlocks_are_sequential_and_deterministic(self) -> None:
        cases = (
            (frozenset(), (1,)),
            (frozenset({1}), (1, 2)),
            (frozenset({1, 2}), (1, 2, 3)),
            (frozenset({1, 3}), (1, 2)),
        )
        for completed, expected in cases:
            with self.subTest(completed=completed):
                self.assertEqual(unlocked_night_numbers(completed), expected)
                self.assertEqual(
                    tuple(night.number for night in unlocked_nights(completed)),
                    expected,
                )
        self.assertTrue(is_night_unlocked(1, ()))
        self.assertTrue(is_night_unlocked(2, (1,)))
        self.assertFalse(is_night_unlocked(3, (1,)))

    def test_next_night_is_sequential_and_stops_after_final_night(self) -> None:
        self.assertEqual(next_night_number(1), 2)
        self.assertEqual(next_night_number(NightNumber.NIGHT_2), 3)
        self.assertIsNone(next_night_number(3))

        with self.assertRaises(ValueError):
            next_night_number(4)

    def test_definition_and_lookup_validate_api_inputs(self) -> None:
        with self.assertRaises(ValueError):
            get_night_definition(4)
        with self.assertRaises(TypeError):
            get_night_definition(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            NightDefinition(
                number=2,
                title="Broken",
                difficulty=DifficultyLevel.NORMAL,
                enemy_ids=("watcher",),
                unlock_after_night=None,
            )
        with self.assertRaises(TypeError):
            is_night_unlocked(1, "1")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
