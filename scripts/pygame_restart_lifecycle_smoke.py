from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pygame

from src.application.attention_state import (
    VisionWorkerMessage,
    VisionWorkerStatus,
    inactive_attention_snapshot,
)
from src.application.enemy_runtime import EnemyRuntime
from src.application.game_runtime import GameRuntime
from src.game.enemy import EnemyState
from src.game.enemy_ai import EnemyAI, EnemyAIConfig
from src.game.game_session import (
    GameSession,
    GameSessionConfig,
    GameSessionStatus,
)
from src.pygame_main import _parse_args, _run_shell


class SyntheticAttentionSource:
    def __init__(self) -> None:
        self.start_count = 0
        self.poll_count = 0
        self.reacquire_count = 0
        self.close_count = 0
        self.alive = False

    def start(self) -> None:
        self.start_count += 1
        self.alive = True

    def poll_latest(self) -> VisionWorkerMessage:
        self.poll_count += 1
        if self.poll_count == 1:
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r))
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r))
            pygame.event.post(pygame.event.Event(pygame.QUIT))
        return VisionWorkerMessage(VisionWorkerStatus.LOADING)

    def request_observation_reacquisition(self) -> None:
        assert self.alive
        self.reacquire_count += 1

    def close(self) -> None:
        self.close_count += 1
        self.alive = False


class ObservedGameRuntime:
    def __init__(
        self,
        delegate: GameRuntime,
        source: SyntheticAttentionSource,
    ) -> None:
        self._delegate = delegate
        self._source = source
        self.reset_count = 0
        self.worker_alive_during_reset = False

    @property
    def snapshot(self) -> object:
        return self._delegate.snapshot

    def update(self, *args: object, **kwargs: object) -> object:
        return self._delegate.update(*args, **kwargs)  # type: ignore[arg-type]

    def reset(self) -> object:
        self.reset_count += 1
        self.worker_alive_during_reset = self._source.alive
        return self._delegate.reset()


def main() -> None:
    if "cv2" in sys.modules or "mediapipe" in sys.modules:
        raise AssertionError("Pygame lifecycle smoke imported vision natives")

    source = SyntheticAttentionSource()
    runtime = _terminal_runtime()
    observed_runtime = ObservedGameRuntime(runtime, source)
    worker_config = SimpleNamespace(
        watch=SimpleNamespace(confirmation_ms=250),
        calibration_status="PROFILE",
        profile_version=2,
        profile_mirror=True,
        gaze=SimpleNamespace(
            left_threshold=0.45,
            right_threshold=0.51,
        ),
    )

    _run_shell(
        _parse_args([]),
        worker_config,  # type: ignore[arg-type]
        pygame,
        attention_source=source,
        game_runtime=observed_runtime,  # type: ignore[arg-type]
    )

    assert source.start_count == 1
    assert source.reacquire_count == 1
    assert source.close_count == 1
    assert observed_runtime.reset_count == 1
    assert observed_runtime.worker_alive_during_reset
    assert runtime.snapshot.session.status is GameSessionStatus.WAITING
    assert runtime.snapshot.enemy.state is EnemyState.SPAWN
    assert not runtime.snapshot.enemy.started
    assert runtime.snapshot.door.state.value == "OPEN"
    assert runtime.snapshot.power.remaining == runtime.snapshot.power.capacity
    assert "cv2" not in sys.modules
    assert "mediapipe" not in sys.modules
    print("restart lifecycle smoke ok start=1 reacquire=1 close=1")


def _terminal_runtime() -> GameRuntime:
    runtime = GameRuntime(
        EnemyRuntime(
            EnemyAI(
                EnemyAIConfig(
                    movement_check_interval_ms=1,
                    movement_probability=1.0,
                    seed=42,
                )
            ),
            freshness_timeout_ms=250,
        ),
        GameSession(GameSessionConfig(night_duration_ms=10_000)),
    )
    base = inactive_attention_snapshot(
        confirmation_ms=250,
        calibration_status="PROFILE",
        profile_version=2,
        profile_mirror=True,
        left_threshold=0.45,
        right_threshold=0.51,
    )
    for timestamp_ms in range(6):
        runtime.update(
            VisionWorkerMessage(
                VisionWorkerStatus.READY,
                snapshot=replace(base, timestamp_ms=timestamp_ms),
            ),
            parent_timestamp_ms=timestamp_ms,
        )
    if runtime.snapshot.session.status is not GameSessionStatus.LOST:
        raise AssertionError("synthetic runtime did not reach LOST")
    return runtime


if __name__ == "__main__":
    main()
