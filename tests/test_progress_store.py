from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.application.progress_store import (
    PROGRESS_SCHEMA_VERSION,
    ProgressState,
    ProgressStore,
    ProgressStoreError,
)
from src.game.difficulty import DifficultyLevel


class ProgressStoreTests(unittest.TestCase):
    def test_progress_is_sequential_and_completion_is_idempotent(self) -> None:
        progress = ProgressState()
        self.assertEqual(progress.highest_completed_night, 0)
        self.assertEqual(progress.unlocked_night_numbers, (1,))

        first = progress.complete_night(1)
        second = first.complete_night(2)
        repeated = second.complete_night(2)

        self.assertEqual(first.completed_nights, frozenset({1}))
        self.assertEqual(second.completed_nights, frozenset({1, 2}))
        self.assertEqual(repeated, second)
        with self.assertRaises(ValueError):
            progress.complete_night(2)
        with self.assertRaises(ValueError):
            ProgressState(frozenset({1, 3}))

    def test_round_trip_is_atomic_and_preserves_difficulty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "progress.json"
            store = ProgressStore(path)
            expected = ProgressState(frozenset({1, 2}), DifficultyLevel.HARD)

            store.save(expected)

            self.assertEqual(store.load(), expected)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(
                payload,
                {
                    "completed_nights": [1, 2],
                    "difficulty": "HARD",
                    "version": PROGRESS_SCHEMA_VERSION,
                },
            )
            self.assertEqual(tuple(path.parent.glob("*.tmp")), ())

    def test_missing_or_corrupt_json_recovers_to_fresh_progress(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.json"
            store = ProgressStore(path)
            self.assertEqual(store.load(), ProgressState())

            corrupt_payloads = (
                "{not json",
                json.dumps({"version": 999, "completed_nights": [1]}),
                json.dumps({"version": 1, "completed_nights": [2]}),
                json.dumps({"version": 1, "completed_nights": [1, 3]}),
                json.dumps({"version": 1, "completed_nights": [True]}),
                "{\"version\": 1, \"completed_nights\": [], \"difficulty\": NaN}",
            )
            for payload in corrupt_payloads:
                with self.subTest(payload=payload):
                    path.write_text(payload, encoding="utf-8")
                    self.assertEqual(store.load(), ProgressState())

    def test_store_completion_persists_and_unlocks_next_night(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.json"
            store = ProgressStore(path)

            first = store.complete_night(1)
            second = store.mark_night_completed(2)

            self.assertEqual(first.completed_nights, frozenset({1}))
            self.assertEqual(second.completed_nights, frozenset({1, 2}))
            self.assertEqual(second.unlocked_night_numbers, (1, 2, 3))
            self.assertEqual(store.load(), second)
            with self.assertRaises(ValueError):
                ProgressStore(path.parent / "other.json").complete_night(2)

    def test_save_validates_progress_type_and_surfaces_write_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.json"
            store = ProgressStore(path)
            with self.assertRaises(TypeError):
                store.save({1})  # type: ignore[arg-type]

            directory_path = Path(directory) / "directory"
            directory_path.mkdir()
            with self.assertRaises(ProgressStoreError):
                ProgressStore(directory_path).save(ProgressState())


if __name__ == "__main__":
    unittest.main()
