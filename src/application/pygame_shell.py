from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Protocol

from src.application.attention_state import VisionWorkerMessage
from src.game.game_session import GameSessionStatus


class ShellAction(str, Enum):
    NONE = "NONE"
    QUIT = "QUIT"
    START = "START"
    RESTART = "RESTART"
    TOGGLE_DOOR = "TOGGLE_DOOR"
    TOGGLE_PAUSE = "TOGGLE_PAUSE"


class ShellScreen(str, Enum):
    READY = "READY"
    GAMEPLAY = "GAMEPLAY"
    PAUSED = "PAUSED"


@dataclass(frozen=True)
class ShellState:
    running: bool = True
    screen: ShellScreen = ShellScreen.READY
    room_ready: bool = False

    @property
    def ready(self) -> bool:
        return self.screen is ShellScreen.READY

    @property
    def paused(self) -> bool:
        return self.screen is ShellScreen.PAUSED

    @property
    def playable(self) -> bool:
        return self.screen is ShellScreen.GAMEPLAY


class AttentionSource(Protocol):
    def start(self) -> None: ...

    def poll_latest(self) -> VisionWorkerMessage: ...

    def request_observation_reacquisition(self) -> None: ...

    def close(self) -> None: ...


def reduce_shell_state(
    state: ShellState,
    action: ShellAction,
    *,
    room_ready: bool | None = None,
) -> ShellState:
    if room_ready is not None and room_ready is not state.room_ready:
        state = replace(state, room_ready=room_ready)
    if action is ShellAction.QUIT:
        return replace(state, running=False)
    if action is ShellAction.START and state.ready and state.room_ready:
        return replace(state, screen=ShellScreen.GAMEPLAY)
    if action is ShellAction.TOGGLE_PAUSE:
        if state.playable:
            return replace(state, screen=ShellScreen.PAUSED)
        if state.paused:
            return replace(state, screen=ShellScreen.GAMEPLAY)
    return state


def should_restart(
    action: ShellAction,
    session_status: GameSessionStatus,
) -> bool:
    return (
        action is ShellAction.RESTART
        and session_status in (GameSessionStatus.WON, GameSessionStatus.LOST)
    )
