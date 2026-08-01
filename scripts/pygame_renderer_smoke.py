from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pygame

from src.application.attention_state import (
    VisionWorkerStatus,
    inactive_attention_snapshot,
)
from src.game.camera_observation import CameraId
from src.game.door import DoorSnapshot, DoorState
from src.game.enemy import (
    EnemyMoveOutcome,
    EnemyState,
    inactive_enemy_snapshot,
)
from src.game.game_session import (
    GameSessionStatus,
    inactive_game_session_snapshot,
)
from src.game.power import PowerConfig, PowerSystem
from src.ui.pygame_renderer import PygameRenderer
from src.ui.pygame_renderer import (
    _enemy_banner,
    _power_hud_label,
    _worker_status_text,
)


def main() -> None:
    assert "LOADING" in _worker_status_text(
        VisionWorkerStatus.LOADING,
        None,
    )[0]
    assert "synthetic worker failure" in _worker_status_text(
        VisionWorkerStatus.ERROR,
        "synthetic worker failure",
    )[0]
    assert "STALE" in _worker_status_text(
        VisionWorkerStatus.STALE,
        None,
    )[0]
    pygame.init()
    try:
        surface = pygame.display.set_mode((1280, 720), pygame.RESIZABLE)
        renderer = PygameRenderer(surface)
        none = inactive_attention_snapshot(
            confirmation_ms=250,
            calibration_status="PROFILE",
            profile_version=2,
            profile_mirror=True,
            left_threshold=0.45,
            right_threshold=0.51,
        )
        candidate = _snapshot(
            none,
            candidate=CameraId.CAMERA_2,
            progress=0.5,
        )
        confirmed = _snapshot(
            none,
            candidate=CameraId.CAMERA_3,
            current=CameraId.CAMERA_3,
            progress=1.0,
        )
        playing = _session(GameSessionStatus.PLAYING, elapsed_ms=5000)
        won = _session(GameSessionStatus.WON, elapsed_ms=10_000)
        lost = _session(GameSessionStatus.LOST, elapsed_ms=4000)
        open_door = DoorSnapshot(DoorState.OPEN)
        closed_door = DoorSnapshot(DoorState.CLOSED)
        power = PowerSystem(
            PowerConfig(
                capacity=8.0,
                passive_drain_per_second=0.5,
                closed_door_drain_per_second=4.0,
            )
        )
        power_out = PowerSystem(
            PowerConfig(
                capacity=1.0,
                passive_drain_per_second=1.0,
                closed_door_drain_per_second=0.0,
            )
        )
        power_out.consume(1000, door_closed=False)
        assert "DOOR CLOSED" in _power_hud_label(
            power.snapshot,
            closed_door,
            compact=False,
        )
        assert "POWER OUT" in _power_hud_label(
            power_out.snapshot,
            open_door,
            compact=True,
        )
        blocked_door_enemy = _enemy(EnemyState.DOOR)
        blocked_door_enemy = replace(
            blocked_door_enemy,
            last_outcome=EnemyMoveOutcome.BLOCKED_BY_DOOR,
        )
        assert _enemy_banner(blocked_door_enemy)[0] == "ENEMY AT DOOR"

        renderer.render(
            none,
            enemy=_enemy(EnemyState.SPAWN),
            session=playing,
            door=open_door,
            power=power.snapshot,
            fps=60.0,
            debug_visible=True,
            worker_status=VisionWorkerStatus.LOADING,
        )
        renderer.render(
            candidate,
            enemy=_enemy(EnemyState.CAMERA_1),
            session=playing,
            door=closed_door,
            power=power.snapshot,
            fps=60.0,
            debug_visible=True,
            worker_status=VisionWorkerStatus.READY,
        )
        renderer.render(
            confirmed,
            enemy=_enemy(EnemyState.HALLWAY),
            session=playing,
            door=closed_door,
            power=power.snapshot,
            fps=60.0,
            debug_visible=True,
            worker_status=VisionWorkerStatus.READY,
        )
        renderer.render(
            confirmed,
            enemy=_enemy(EnemyState.HALLWAY),
            session=won,
            door=closed_door,
            power=power.snapshot,
            fps=60.0,
            debug_visible=True,
            worker_status=VisionWorkerStatus.READY,
        )
        renderer.render(
            confirmed,
            enemy=_enemy(EnemyState.ATTACK),
            session=lost,
            door=open_door,
            power=power_out.snapshot,
            fps=60.0,
            debug_visible=True,
            worker_status=VisionWorkerStatus.READY,
        )
        surface = pygame.display.set_mode((800, 500), pygame.RESIZABLE)
        renderer.set_surface(surface)
        renderer.render(
            none,
            enemy=_enemy(EnemyState.DOOR),
            session=playing,
            door=open_door,
            power=power_out.snapshot,
            fps=60.0,
            debug_visible=True,
            worker_status=VisionWorkerStatus.STALE,
        )
        renderer.render(
            none,
            enemy=_enemy(EnemyState.DOOR),
            session=won,
            door=open_door,
            power=power_out.snapshot,
            fps=60.0,
            debug_visible=True,
            worker_status=VisionWorkerStatus.READY,
        )
        renderer.render(
            none,
            enemy=_enemy(EnemyState.ATTACK),
            session=lost,
            door=open_door,
            power=power_out.snapshot,
            fps=60.0,
            debug_visible=True,
            worker_status=VisionWorkerStatus.READY,
        )
        print(f"renderer smoke ok final_size={surface.get_size()}")
    finally:
        pygame.quit()


def _snapshot(
    base: object,
    *,
    candidate: CameraId,
    progress: float,
    current: CameraId | None = None,
) -> object:
    from dataclasses import replace

    return replace(
        base,
        candidate_camera=candidate,
        current_watched_camera=current,
        hold_elapsed_ms=int(progress * 250),
        hold_progress=progress,
        observable=True,
        face_detected=True,
        eyes_open=True,
        gaze_direction="RIGHT",
        gaze_x=0.7,
        confidence=0.9,
        vision_fps=30.0,
    )


def _enemy(state: EnemyState) -> object:
    from dataclasses import replace

    from src.game.enemy import watchable_camera_for_state

    return replace(
        inactive_enemy_snapshot(),
        state=state,
        watchable_camera=watchable_camera_for_state(state),
        next_check_ms=3000,
        remaining_ms=1500,
        started=True,
        timestamp_ms=1500,
    )


def _session(
    status: GameSessionStatus,
    *,
    elapsed_ms: int,
) -> object:
    from dataclasses import replace

    base = inactive_game_session_snapshot(night_duration_ms=10_000)
    return replace(
        base,
        status=status,
        active_elapsed_ms=elapsed_ms,
        remaining_ms=max(0, 10_000 - elapsed_ms),
        progress=min(1.0, elapsed_ms / 10_000),
    )


if __name__ == "__main__":
    main()
