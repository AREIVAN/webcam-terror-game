from __future__ import annotations

import unittest

from src.game.door import Door, DoorEventType, DoorState
from src.game.power import PowerConfig, PowerEventType, PowerSystem


class DoorTests(unittest.TestCase):
    def test_toggle_and_reset_contract(self) -> None:
        door = Door()

        closed = door.toggle(power_available=True)
        opened = door.toggle(power_available=True)
        door.toggle(power_available=True)
        reset = door.reset()

        self.assertEqual(closed.snapshot.state, DoorState.CLOSED)
        self.assertEqual(closed.event.type, DoorEventType.TOGGLED)
        self.assertEqual(opened.snapshot.state, DoorState.OPEN)
        self.assertEqual(reset.state, DoorState.OPEN)

    def test_power_out_forces_open_and_prevents_closing(self) -> None:
        door = Door()
        door.toggle(power_available=True)

        forced = door.force_open()
        denied = door.toggle(power_available=False)

        self.assertEqual(forced.snapshot.state, DoorState.OPEN)
        self.assertEqual(forced.event.type, DoorEventType.FORCED_OPEN)
        self.assertEqual(denied.snapshot.state, DoorState.OPEN)
        self.assertIsNone(denied.event)


class PowerSystemTests(unittest.TestCase):
    def test_exact_drain_rates_and_normalization(self) -> None:
        power = PowerSystem(
            PowerConfig(
                capacity=10.0,
                passive_drain_per_second=0.5,
                closed_door_drain_per_second=2.0,
            )
        )

        open_update = power.consume(1000, door_closed=False)
        closed_update = power.consume(2000, door_closed=True)

        self.assertAlmostEqual(open_update.snapshot.remaining, 9.5)
        self.assertAlmostEqual(closed_update.consumed, 5.0)
        self.assertAlmostEqual(closed_update.snapshot.remaining, 4.5)
        self.assertAlmostEqual(closed_update.snapshot.normalized, 0.45)
        self.assertAlmostEqual(
            closed_update.snapshot.drain_per_second(door_closed=True),
            2.5,
        )

    def test_depletion_clamps_to_zero_emits_once_and_resets_full(self) -> None:
        power = PowerSystem(
            PowerConfig(
                capacity=1.0,
                passive_drain_per_second=1.0,
                closed_door_drain_per_second=0.0,
            )
        )

        depleted = power.consume(1500, door_closed=False)
        repeated = power.consume(1000, door_closed=False)
        reset = power.reset()
        depleted_again = power.consume(1000, door_closed=False)

        self.assertEqual(depleted.snapshot.remaining, 0.0)
        self.assertTrue(depleted.snapshot.depleted)
        self.assertEqual(depleted.event.type, PowerEventType.DEPLETED)
        self.assertEqual(repeated.consumed, 0.0)
        self.assertIsNone(repeated.event)
        self.assertEqual(reset.remaining, 1.0)
        self.assertEqual(
            depleted_again.event.type,
            PowerEventType.DEPLETED,
        )

    def test_zero_request_never_depletes_tiny_capacity(self) -> None:
        zero_delta = PowerSystem(
            PowerConfig(
                capacity=1e-13,
                passive_drain_per_second=1.0,
                closed_door_drain_per_second=1.0,
            )
        )
        zero_drains = PowerSystem(
            PowerConfig(
                capacity=1e-13,
                passive_drain_per_second=0.0,
                closed_door_drain_per_second=0.0,
            )
        )

        delta_update = zero_delta.consume(0, door_closed=True)
        drains_update = zero_drains.consume(
            1_000_000,
            door_closed=True,
        )

        for update in (delta_update, drains_update):
            self.assertEqual(update.snapshot.remaining, 1e-13)
            self.assertFalse(update.snapshot.depleted)
            self.assertEqual(update.consumed, 0.0)
            self.assertIsNone(update.event)

    def test_tiny_positive_drain_consumes_then_depletes_once(self) -> None:
        power = PowerSystem(
            PowerConfig(
                capacity=1e-13,
                passive_drain_per_second=1e-14,
                closed_door_drain_per_second=0.0,
            )
        )

        partial = power.consume(1000, door_closed=False)
        depleted = power.consume(10_000, door_closed=False)
        repeated = power.consume(10_000, door_closed=False)

        self.assertAlmostEqual(partial.snapshot.remaining, 9e-14)
        self.assertFalse(partial.snapshot.depleted)
        self.assertIsNone(partial.event)
        self.assertEqual(depleted.snapshot.remaining, 0.0)
        self.assertEqual(depleted.event.type, PowerEventType.DEPLETED)
        self.assertIsNone(repeated.event)

    def test_sub_ulp_drain_accumulates_independently_from_remaining(self) -> None:
        power = PowerSystem(
            PowerConfig(
                capacity=100.0,
                passive_drain_per_second=1e-14,
                closed_door_drain_per_second=0.0,
            )
        )

        total_consumed = 0.0
        for _ in range(1000):
            total_consumed += power.consume(
                250,
                door_closed=False,
            ).consumed

        self.assertAlmostEqual(total_consumed, 2.5e-12, places=24)
        self.assertLess(power.snapshot.remaining, 100.0)
        self.assertAlmostEqual(
            100.0 - power.snapshot.remaining,
            2.5e-12,
            delta=2e-14,
        )
        self.assertGreaterEqual(power.snapshot.normalized, 0.0)
        self.assertLessEqual(power.snapshot.normalized, 1.0)

    def test_mixed_magnitudes_preserve_tiny_accumulation(self) -> None:
        power = PowerSystem(
            PowerConfig(
                capacity=100.0,
                passive_drain_per_second=1e-14,
                closed_door_drain_per_second=2.0,
            )
        )

        tiny = power.consume(250, door_closed=False)
        large = power.consume(1000, door_closed=True)

        self.assertEqual(tiny.consumed, 2.5e-15)
        self.assertAlmostEqual(large.consumed, 2.0 + 1e-14)
        self.assertLess(power.snapshot.remaining, 98.0)

    def test_overshoot_consumed_is_clipped_to_available_energy(self) -> None:
        power = PowerSystem(
            PowerConfig(
                capacity=1.0,
                passive_drain_per_second=0.6,
                closed_door_drain_per_second=0.0,
            )
        )

        first = power.consume(1000, door_closed=False)
        final = power.consume(1000, door_closed=False)
        repeated = power.consume(1000, door_closed=False)

        self.assertEqual(first.consumed, 0.6)
        self.assertEqual(final.consumed, 0.4)
        self.assertEqual(final.snapshot.remaining, 0.0)
        self.assertEqual(final.event.type, PowerEventType.DEPLETED)
        self.assertEqual(repeated.consumed, 0.0)
        self.assertIsNone(repeated.event)

    def test_reset_clears_accumulated_tiny_consumption(self) -> None:
        power = PowerSystem(
            PowerConfig(
                capacity=100.0,
                passive_drain_per_second=1e-14,
                closed_door_drain_per_second=0.0,
            )
        )
        for _ in range(1000):
            power.consume(250, door_closed=False)

        reset = power.reset()
        first_after_reset = power.consume(250, door_closed=False)

        self.assertEqual(reset.remaining, 100.0)
        self.assertEqual(reset.normalized, 1.0)
        self.assertFalse(reset.depleted)
        self.assertEqual(first_after_reset.consumed, 2.5e-15)

    def test_partition_invariance_and_defaults_regression(self) -> None:
        config = PowerConfig(
            capacity=100.0,
            passive_drain_per_second=1e-14,
            closed_door_drain_per_second=0.0,
        )
        one_tick = PowerSystem(config)
        many_ticks = PowerSystem(config)

        one_tick.consume(250_000, door_closed=False)
        for _ in range(1000):
            many_ticks.consume(250, door_closed=False)

        self.assertEqual(
            one_tick.snapshot.remaining,
            many_ticks.snapshot.remaining,
        )

        defaults = PowerSystem()
        after_open = defaults.consume(1000, door_closed=False)
        after_closed = defaults.consume(1000, door_closed=True)
        self.assertAlmostEqual(after_open.snapshot.remaining, 99.8)
        self.assertAlmostEqual(after_closed.snapshot.remaining, 97.6)

    def test_invalid_config_and_update_inputs_are_rejected(self) -> None:
        for capacity in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.subTest(capacity=capacity):
                with self.assertRaises(ValueError):
                    PowerConfig(capacity=capacity)  # type: ignore[arg-type]
        for drain in (-0.1, float("nan"), float("inf"), True):
            with self.subTest(drain=drain):
                with self.assertRaises(ValueError):
                    PowerConfig(
                        passive_drain_per_second=drain,  # type: ignore[arg-type]
                    )
                with self.assertRaises(ValueError):
                    PowerConfig(
                        closed_door_drain_per_second=drain,  # type: ignore[arg-type]
                    )

        power = PowerSystem()
        for delta in (-1, 1.5, True):
            with self.subTest(delta=delta):
                with self.assertRaises(ValueError):
                    power.consume(  # type: ignore[arg-type]
                        delta,
                        door_closed=False,
                    )
        with self.assertRaises(TypeError):
            power.consume(1, door_closed=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
