from __future__ import annotations

import os
import unittest
from dataclasses import replace
from enum import Enum
from typing import cast
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from src.application.attention_state import inactive_attention_snapshot
from src.game.camera_observation import CameraId
from src.game.door import DoorSnapshot, DoorState
from src.game.enemy import EnemyState, inactive_enemy_snapshot
from src.game.game_session import (
    GameSessionSnapshot,
    GameSessionStatus,
    inactive_game_session_snapshot,
)
from src.game.power import PowerSystem
from src.ui.pygame_renderer import (
    PygameRenderer,
    _door_hud_label,
    _header_texts,
    _power_hud_label,
    _ready_overlay_lines,
    _ready_title,
)


class _ExtraCameraId(str, Enum):
    CAMERA_4 = "CAMERA_4"
    CAMERA_5 = "CAMERA_5"
    CAMERA_6 = "CAMERA_6"


def _six_camera_ids() -> tuple[CameraId, ...]:
    available = tuple(CameraId)
    if len(available) >= 6:
        return available[:6]
    extras = cast(tuple[CameraId, ...], tuple(_ExtraCameraId))
    return available[:3] + extras


class PygameRendererTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        pygame.init()

    @classmethod
    def tearDownClass(cls) -> None:
        pygame.quit()

    def setUp(self) -> None:
        self.surface = pygame.Surface((800, 500))
        self.renderer = PygameRenderer(self.surface)
        self.attention = inactive_attention_snapshot(
            confirmation_ms=250,
            calibration_status="PROFILE",
            profile_version=2,
            profile_mirror=True,
            left_threshold=0.45,
            right_threshold=0.51,
        )

    def test_ready_overlay_is_player_facing_and_lists_controls(self) -> None:
        lines = _ready_overlay_lines()

        self.assertTrue(any("WATCH" in line for line in lines))
        self.assertTrue(any("SPACE" in line and "DOOR" in line for line in lines))
        self.assertTrue(any("6 AM" in line for line in lines))
        self.assertTrue(any("ENTER" in line and "BEGIN" in line for line in lines))
        self.assertFalse(any("DEBUG" in line for line in lines))

        waiting_lines = _ready_overlay_lines(False)
        self.assertTrue(any("WAKING" in line for line in waiting_lines))

        self.renderer.render(
            self.attention,
            show_ready_overlay=True,
            animation_timestamp_ms=100,
        )

    def test_player_copy_never_reports_technical_mode(self) -> None:
        public_copy = " ".join((*_header_texts(), _ready_title()))

        self.assertIn("NIGHT WATCH", public_copy)
        for technical_label in (
            "DEBUG",
            "FPS",
            "CALIBRATION",
            "THRESHOLD",
            "PHASE",
            "PROTOTYPE",
            "EXTENDED 2D",
            "WORKER",
        ):
            self.assertNotIn(technical_label, public_copy.upper())

    def test_legacy_diagnostics_never_change_player_surface(self) -> None:
        self.renderer.render(
            self.attention,
            animation_timestamp_ms=100,
        )
        public_surface = pygame.image.tobytes(self.surface, "RGB")

        self.renderer.render(
            self.attention,
            animation_timestamp_ms=100,
            fps=60.0,
            debug_visible=True,
            worker_status="ERROR",
            worker_error="synthetic internal failure",
        )

        self.assertEqual(
            public_surface,
            pygame.image.tobytes(self.surface, "RGB"),
        )

    def test_public_hud_labels_hide_costs_and_keep_door_state(self) -> None:
        power = PowerSystem().snapshot
        door = DoorSnapshot(DoorState.CLOSED)

        self.assertIn("ENERGY", _power_hud_label(power))
        self.assertIn("DOOR CLOSED", _power_hud_label(power, door))
        self.assertEqual(_door_hud_label(door, power), "DOOR CLOSED")
        self.assertNotIn("/s", _power_hud_label(power, door))

    def test_pause_overlay_is_distinct_from_gameplay(self) -> None:
        self.renderer.render(
            self.attention,
            animation_timestamp_ms=100,
        )
        gameplay = pygame.image.tobytes(self.surface, "RGB")

        self.renderer.render(
            self.attention,
            show_pause_overlay=True,
            animation_timestamp_ms=100,
        )

        self.assertNotEqual(gameplay, pygame.image.tobytes(self.surface, "RGB"))

    def test_night_intro_overlay_is_player_facing(self) -> None:
        self.renderer.render(
            self.attention,
            night_number=2,
            show_night_intro_overlay=True,
            animation_timestamp_ms=100,
        )

        pixels = pygame.image.tobytes(self.surface, "RGB")
        self.assertTrue(pixels)

    def test_default_render_keeps_three_camera_panels(self) -> None:
        with patch.object(
            self.renderer,
            "_draw_camera_panel",
            wraps=self.renderer._draw_camera_panel,
        ) as draw_panel:
            self.renderer.render(
                self.attention,
                animation_timestamp_ms=0,
            )

        self.assertEqual(draw_panel.call_count, 3)
        self.assertEqual(
            tuple(call.args[0] for call in draw_panel.call_args_list),
            tuple(CameraId)[:3],
        )

    def test_extended_render_draws_six_panels_and_enemy_normally(self) -> None:
        camera_ids = _six_camera_ids()
        enemy = replace(
            inactive_enemy_snapshot(),
            state=EnemyState.CAMERA_1,
            started=True,
        )

        with (
            patch.object(
                self.renderer,
                "_draw_camera_panel",
                wraps=self.renderer._draw_camera_panel,
            ) as draw_panel,
            patch.object(
                self.renderer,
                "_draw_enemy_silhouette",
                wraps=self.renderer._draw_enemy_silhouette,
            ) as draw_enemy,
        ):
            self.renderer.render(
                self.attention,
                enemy=enemy,
                show_ready_overlay=True,
                animation_timestamp_ms=100,
                camera_ids=camera_ids,
            )

        self.assertEqual(draw_panel.call_count, 6)
        self.assertEqual(
            tuple(call.args[0] for call in draw_panel.call_args_list),
            camera_ids,
        )
        self.assertEqual(draw_enemy.call_count, 1)

    def test_legacy_enemy_and_enemy_sequence_both_draw_silhouettes(self) -> None:
        first = replace(
            inactive_enemy_snapshot(),
            state=EnemyState.CAMERA_1,
            started=True,
        )
        second = replace(
            inactive_enemy_snapshot(),
            state=EnemyState.CAMERA_1,
            started=True,
        )

        with patch.object(
            self.renderer,
            "_draw_enemy_silhouette",
            wraps=self.renderer._draw_enemy_silhouette,
        ) as draw:
            self.renderer.render(
                self.attention,
                enemy=first,
                animation_timestamp_ms=0,
            )
            self.assertEqual(draw.call_count, 1)
            self.assertEqual(draw.call_args.args[1], 0)

        with patch.object(
            self.renderer,
            "_draw_enemy_silhouette",
            wraps=self.renderer._draw_enemy_silhouette,
        ) as draw:
            self.renderer.render(
                self.attention,
                enemies=(first, second),
                animation_timestamp_ms=0,
            )
            self.assertEqual(draw.call_count, 2)
            self.assertEqual(
                tuple(call.args[1] for call in draw.call_args_list),
                (0, 1),
            )

    def test_explicit_enemy_sequence_is_authoritative(self) -> None:
        legacy = replace(
            inactive_enemy_snapshot(),
            state=EnemyState.CAMERA_1,
            started=True,
        )

        with patch.object(
            self.renderer,
            "_draw_enemy_silhouette",
        ) as draw:
            self.renderer.render(
                self.attention,
                enemy=legacy,
                enemies=(),
                animation_timestamp_ms=0,
            )

        draw.assert_not_called()

    def test_terminal_animation_is_deterministic_for_timestamp(self) -> None:
        lost = replace(
            inactive_game_session_snapshot(),
            status=GameSessionStatus.LOST,
        )

        first = self._render_terminal(lost, timestamp_ms=0)
        repeated = self._render_terminal(lost, timestamp_ms=0)
        animated = self._render_terminal(lost, timestamp_ms=170)

        self.assertEqual(first, repeated)
        self.assertNotEqual(first, animated)

    def test_win_terminal_animation_changes_with_timestamp(self) -> None:
        won = replace(
            inactive_game_session_snapshot(),
            status=GameSessionStatus.WON,
        )

        first = self._render_terminal(won, timestamp_ms=0)
        animated = self._render_terminal(won, timestamp_ms=240)

        self.assertNotEqual(first, animated)

    def test_reduced_motion_keeps_terminal_render_static(self) -> None:
        lost = replace(
            inactive_game_session_snapshot(),
            status=GameSessionStatus.LOST,
        )

        self.renderer.render(
            self.attention,
            session=lost,
            fps=60.0,
            debug_visible=False,
            reduced_motion=True,
            animation_timestamp_ms=0,
        )
        first = pygame.image.tobytes(self.surface, "RGB")
        self.renderer.render(
            self.attention,
            session=lost,
            fps=60.0,
            debug_visible=False,
            reduced_motion=True,
            animation_timestamp_ms=999,
        )

        self.assertEqual(first, pygame.image.tobytes(self.surface, "RGB"))

    def test_terminal_overlay_has_precedence_over_ready_overlay(self) -> None:
        lost = replace(
            inactive_game_session_snapshot(),
            status=GameSessionStatus.LOST,
        )

        terminal_only = self._render_terminal(lost, timestamp_ms=90)
        self.renderer.render(
            self.attention,
            session=lost,
            show_ready_overlay=True,
            animation_timestamp_ms=90,
        )

        self.assertEqual(
            terminal_only,
            pygame.image.tobytes(self.surface, "RGB"),
        )

    def test_animation_timestamp_must_be_finite_and_non_negative(self) -> None:
        for invalid in (-1, float("nan"), float("inf"), True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.renderer.render(
                    self.attention,
                    animation_timestamp_ms=invalid,
                )

    def _render_terminal(
        self,
        session: GameSessionSnapshot,
        *,
        timestamp_ms: int,
    ) -> bytes:
        self.renderer.render(
            self.attention,
            session=session,
            animation_timestamp_ms=timestamp_ms,
        )
        return pygame.image.tobytes(self.surface, "RGB")


if __name__ == "__main__":
    unittest.main()
