from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum


class PowerEventType(str, Enum):
    DEPLETED = "DEPLETED"


@dataclass(frozen=True, slots=True)
class PowerConfig:
    capacity: float = 100.0
    passive_drain_per_second: float = 0.20
    closed_door_drain_per_second: float = 2.0

    def __post_init__(self) -> None:
        _validate_finite(self.capacity, "capacity", minimum=0.0, strict=True)
        _validate_finite(
            self.passive_drain_per_second,
            "passive_drain_per_second",
            minimum=0.0,
        )
        _validate_finite(
            self.closed_door_drain_per_second,
            "closed_door_drain_per_second",
            minimum=0.0,
        )


@dataclass(frozen=True, slots=True)
class PowerSnapshot:
    capacity: float
    remaining: float
    normalized: float
    depleted: bool
    passive_drain_per_second: float
    closed_door_drain_per_second: float

    def drain_per_second(self, *, door_closed: bool) -> float:
        return self.passive_drain_per_second + (
            self.closed_door_drain_per_second if door_closed else 0.0
        )


@dataclass(frozen=True, slots=True)
class PowerEvent:
    type: PowerEventType
    previous_remaining: float
    remaining: float


@dataclass(frozen=True, slots=True)
class PowerUpdate:
    """`consumed` is accepted energy for this update, clipped to availability."""

    snapshot: PowerSnapshot
    event: PowerEvent | None
    consumed: float


class PowerSystem:
    """Consume finite power from the shared active gameplay delta."""

    def __init__(self, config: PowerConfig | None = None) -> None:
        self._config = config or PowerConfig()
        self._capacity = _decimal(self._config.capacity)
        self._passive_drain = _decimal(
            self._config.passive_drain_per_second
        )
        self._closed_door_drain = _decimal(
            self._config.closed_door_drain_per_second
        )
        self._consumed_total = Decimal(0)
        self._depleted_emitted = False

    @property
    def snapshot(self) -> PowerSnapshot:
        remaining_decimal = max(
            Decimal(0),
            self._capacity - self._consumed_total,
        )
        remaining = float(remaining_decimal)
        normalized = float(remaining_decimal / self._capacity)
        return PowerSnapshot(
            capacity=float(self._config.capacity),
            remaining=max(0.0, remaining),
            normalized=min(1.0, max(0.0, normalized)),
            depleted=remaining_decimal == 0,
            passive_drain_per_second=float(
                self._config.passive_drain_per_second
            ),
            closed_door_drain_per_second=float(
                self._config.closed_door_drain_per_second
            ),
        )

    def consume(
        self,
        active_delta_ms: int,
        *,
        door_closed: bool,
    ) -> PowerUpdate:
        if (
            not isinstance(active_delta_ms, int)
            or isinstance(active_delta_ms, bool)
            or active_delta_ms < 0
        ):
            raise ValueError("active_delta_ms must be a non-negative integer")
        if not isinstance(door_closed, bool):
            raise TypeError("door_closed must be bool")

        previous_snapshot = self.snapshot
        drain = self._passive_drain + (
            self._closed_door_drain if door_closed else Decimal(0)
        )
        requested = drain * Decimal(active_delta_ms) / Decimal(1000)
        if requested == 0 or previous_snapshot.depleted:
            return PowerUpdate(previous_snapshot, None, 0.0)

        available = self._capacity - self._consumed_total
        accepted = min(requested, available)
        self._consumed_total += accepted
        snapshot = self.snapshot
        event = None
        if (
            snapshot.depleted
            and not self._depleted_emitted
        ):
            self._depleted_emitted = True
            event = PowerEvent(
                PowerEventType.DEPLETED,
                previous_snapshot.remaining,
                snapshot.remaining,
            )
        return PowerUpdate(snapshot, event, float(accepted))

    def reset(self) -> PowerSnapshot:
        self._consumed_total = Decimal(0)
        self._depleted_emitted = False
        return self.snapshot


def _validate_finite(
    value: float,
    name: str,
    *,
    minimum: float,
    strict: bool = False,
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or (float(value) <= minimum if strict else float(value) < minimum)
    ):
        relation = "greater than" if strict else "at least"
        raise ValueError(f"{name} must be finite and {relation} {minimum}")


def _decimal(value: float) -> Decimal:
    return Decimal(str(float(value)))
