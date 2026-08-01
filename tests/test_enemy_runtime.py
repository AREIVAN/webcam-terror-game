from __future__ import annotations

import unittest
from pathlib import Path
from dataclasses import replace

from src.application.attention_state import (
    VisionWorkerMessage,
    VisionWorkerStatus,
    inactive_attention_snapshot,
)
from src.application.enemy_runtime import EnemyRuntime
from src.game.camera_observation import CameraId
from src.game.enemy import EnemyState
from src.game.enemy_ai import EnemyAI, EnemyAIConfig


class _ZeroRng:
    def random(self) -> float:
        return 0.0


def _message(
    status: VisionWorkerStatus,
    *,
    timestamp_ms: int = 0,
    current: CameraId | None = None,
    with_snapshot: bool = True,
    face_detected: bool = False,
    eyes_open: bool = False,
) -> VisionWorkerMessage:
    snapshot = inactive_attention_snapshot(
        confirmation_ms=250,
        calibration_status="PROFILE",
        profile_version=2,
        profile_mirror=True,
        left_threshold=0.45,
        right_threshold=0.51,
    )
    if with_snapshot:
        snapshot = replace(
            snapshot,
            timestamp_ms=timestamp_ms,
            current_watched_camera=current,
            observable=current is not None,
            face_detected=face_detected,
            eyes_open=eyes_open,
        )
    return VisionWorkerMessage(
        status,
        snapshot=snapshot if with_snapshot else None,
    )


class EnemyRuntimeTests(unittest.TestCase):
    def _runtime(self) -> EnemyRuntime:
        return EnemyRuntime(
            EnemyAI(
                EnemyAIConfig(
                    movement_check_interval_ms=100,
                    movement_probability=1.0,
                ),
                rng=_ZeroRng(),
            )
        )

    def test_loading_and_error_do_not_start_enemy(self) -> None:
        runtime = self._runtime()

        loading = runtime.update(
            _message(VisionWorkerStatus.LOADING, with_snapshot=False),
            parent_timestamp_ms=0,
        )
        error = runtime.update(
            _message(VisionWorkerStatus.ERROR, with_snapshot=False),
            parent_timestamp_ms=10_000,
        )

        self.assertFalse(loading.started)
        self.assertFalse(error.started)
        self.assertEqual(error.state, EnemyState.SPAWN)

    def test_first_valid_ready_starts_and_none_camera_allows_roll(self) -> None:
        runtime = self._runtime()
        runtime.update(
            _message(VisionWorkerStatus.LOADING, with_snapshot=False),
            parent_timestamp_ms=10_000,
        )

        started = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000, current=None),
            parent_timestamp_ms=20_000,
        )
        waiting = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1099, current=None),
            parent_timestamp_ms=20_099,
        )
        advanced = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1100, current=None),
            parent_timestamp_ms=20_100,
        )

        self.assertTrue(started.started)
        self.assertEqual(started.state, EnemyState.SPAWN)
        self.assertEqual(waiting.state, EnemyState.SPAWN)
        self.assertEqual(advanced.state, EnemyState.CAMERA_1)

    def test_error_and_stopped_pause_active_enemy_clock(self) -> None:
        runtime = self._runtime()
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=100,
        )
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1050),
            parent_timestamp_ms=150,
        )
        paused = runtime.update(
            _message(VisionWorkerStatus.ERROR, with_snapshot=False),
            parent_timestamp_ms=10_000,
        )
        still_paused = runtime.update(
            _message(VisionWorkerStatus.STOPPED, with_snapshot=False),
            parent_timestamp_ms=20_000,
        )
        resumed = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=5000),
            parent_timestamp_ms=30_000,
        )
        advanced = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=5050),
            parent_timestamp_ms=30_050,
        )

        self.assertEqual(paused.remaining_ms, 50)
        self.assertEqual(still_paused.remaining_ms, 50)
        self.assertEqual(resumed.remaining_ms, 50)
        self.assertEqual(advanced.state, EnemyState.CAMERA_1)

    def test_ready_without_snapshot_is_a_technical_pause(self) -> None:
        runtime = self._runtime()
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=0,
        )
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1050),
            parent_timestamp_ms=50,
        )
        paused = runtime.update(
            _message(VisionWorkerStatus.READY, with_snapshot=False),
            parent_timestamp_ms=10_000,
        )
        resumed = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=5000),
            parent_timestamp_ms=20_000,
        )

        self.assertEqual(paused.remaining_ms, 50)
        self.assertEqual(resumed.remaining_ms, 50)

    def test_regressive_parent_timestamp_has_no_partial_mutation(self) -> None:
        runtime = self._runtime()
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=100,
        )
        before = runtime.snapshot

        with self.assertRaisesRegex(ValueError, "monotonic"):
            runtime.update(
                _message(VisionWorkerStatus.READY),
                parent_timestamp_ms=99,
            )

        self.assertEqual(runtime.snapshot, before)

    def test_duplicate_snapshot_for_three_seconds_never_advances_or_blocks(
        self,
    ) -> None:
        runtime = self._runtime()
        confirmed = _message(
            VisionWorkerStatus.READY,
            timestamp_ms=1000,
            current=CameraId.CAMERA_1,
        )
        started = runtime.update(confirmed, parent_timestamp_ms=0)

        for parent_timestamp_ms in (50, 100, 250, 1000, 3001):
            repeated = runtime.update(
                confirmed,
                parent_timestamp_ms=parent_timestamp_ms,
            )

        self.assertEqual(started, repeated)
        self.assertEqual(repeated.state, EnemyState.SPAWN)
        self.assertEqual(repeated.remaining_ms, 100)

    def test_fresh_recovery_does_not_charge_gap_or_trigger_immediately(
        self,
    ) -> None:
        runtime = self._runtime()
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=0,
        )
        before_pause = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1050),
            parent_timestamp_ms=50,
        )
        runtime.update(
            _message(VisionWorkerStatus.STALE, with_snapshot=False),
            parent_timestamp_ms=1000,
        )

        recovered = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=5000),
            parent_timestamp_ms=2000,
        )
        advanced = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=5050),
            parent_timestamp_ms=2050,
        )

        self.assertEqual(before_pause.remaining_ms, 50)
        self.assertEqual(recovered.remaining_ms, 50)
        self.assertEqual(recovered.state, EnemyState.SPAWN)
        self.assertEqual(advanced.state, EnemyState.CAMERA_1)

    def test_producer_regression_and_large_jump_cut_continuity(self) -> None:
        runtime = self._runtime()
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=0,
        )
        charged = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1050),
            parent_timestamp_ms=50,
        )
        regressed = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=900),
            parent_timestamp_ms=60,
        )
        jumped = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=5000),
            parent_timestamp_ms=70,
        )
        recovered = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=5050),
            parent_timestamp_ms=120,
        )

        self.assertEqual(charged.remaining_ms, 50)
        self.assertEqual(regressed.remaining_ms, 50)
        self.assertEqual(jumped.remaining_ms, 50)
        self.assertEqual(recovered.state, EnemyState.CAMERA_1)

    def test_fresh_no_face_and_closed_eyes_still_allow_checks(self) -> None:
        runtime = self._runtime()
        runtime.update(
            _message(
                VisionWorkerStatus.READY,
                timestamp_ms=1000,
                face_detected=False,
                eyes_open=False,
            ),
            parent_timestamp_ms=0,
        )
        advanced = runtime.update(
            _message(
                VisionWorkerStatus.READY,
                timestamp_ms=1100,
                face_detected=True,
                eyes_open=False,
            ),
            parent_timestamp_ms=100,
        )

        self.assertEqual(advanced.state, EnemyState.CAMERA_1)

    def test_stale_old_confirmed_camera_cannot_block_later_check(self) -> None:
        runtime = self._runtime()
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1000),
            parent_timestamp_ms=0,
        )
        at_camera_one = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=1100),
            parent_timestamp_ms=100,
        )
        runtime.update(
            _message(
                VisionWorkerStatus.READY,
                timestamp_ms=1150,
                current=CameraId.CAMERA_1,
            ),
            parent_timestamp_ms=150,
        )
        runtime.update(
            _message(VisionWorkerStatus.STALE, with_snapshot=False),
            parent_timestamp_ms=1000,
        )
        runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=5000),
            parent_timestamp_ms=2000,
        )
        moved = runtime.update(
            _message(VisionWorkerStatus.READY, timestamp_ms=5050),
            parent_timestamp_ms=2050,
        )

        self.assertEqual(at_camera_one.state, EnemyState.CAMERA_1)
        self.assertEqual(moved.state, EnemyState.CAMERA_2)

    def test_vision_worker_never_constructs_enemy_domain(self) -> None:
        worker_path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "integration"
            / "vision_worker.py"
        )
        worker_source = worker_path.read_text(encoding="utf-8")

        self.assertNotIn("EnemyAI", worker_source)
        self.assertNotIn("EnemyRuntime", worker_source)


if __name__ == "__main__":
    unittest.main()
