from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class DoorState(str, Enum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"


class DoorEventType(str, Enum):
    TOGGLED = "TOGGLED"
    FORCED_OPEN = "FORCED_OPEN"


@dataclass(frozen=True, slots=True)
class DoorSnapshot:
    state: DoorState

    @property
    def closed(self) -> bool:
        return self.state is DoorState.CLOSED


@dataclass(frozen=True, slots=True)
class DoorEvent:
    type: DoorEventType
    previous_state: DoorState
    state: DoorState


@dataclass(frozen=True, slots=True)
class DoorUpdate:
    snapshot: DoorSnapshot
    event: DoorEvent | None


class Door:
    """Pure single-door state machine with an explicit power constraint."""

    def __init__(self) -> None:
        self._state = DoorState.OPEN

    @property
    def snapshot(self) -> DoorSnapshot:
        return DoorSnapshot(self._state)

    def toggle(self, *, power_available: bool) -> DoorUpdate:
        if not isinstance(power_available, bool):
            raise TypeError("power_available must be bool")
        if not power_available:
            return self.force_open()
        previous = self._state
        self._state = (
            DoorState.OPEN
            if self._state is DoorState.CLOSED
            else DoorState.CLOSED
        )
        return DoorUpdate(
            self.snapshot,
            DoorEvent(DoorEventType.TOGGLED, previous, self._state),
        )

    def force_open(self) -> DoorUpdate:
        if self._state is DoorState.OPEN:
            return DoorUpdate(self.snapshot, None)
        previous = self._state
        self._state = DoorState.OPEN
        return DoorUpdate(
            self.snapshot,
            DoorEvent(
                DoorEventType.FORCED_OPEN,
                previous,
                self._state,
            ),
        )

    def reset(self) -> DoorSnapshot:
        self._state = DoorState.OPEN
        return self.snapshot
