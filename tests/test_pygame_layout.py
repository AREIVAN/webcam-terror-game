from __future__ import annotations

import unittest
from dataclasses import replace
from enum import Enum
from itertools import combinations
from typing import cast

from src.application.attention_state import PlayerAttentionSnapshot
from src.game.camera_observation import CameraId
from src.game.enemy import EnemyState, inactive_enemy_snapshot
from src.ui.pygame_layout import (
    MIN_WINDOW_HEIGHT,
    MIN_WINDOW_WIDTH,
    PanelVisualState,
    compute_enemy_silhouette_slots,
    compute_shell_layout,
    enemies_present_in_camera,
    enemy_present_in_camera,
    resolve_panel_visual,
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


def _snapshot(
    *,
    candidate: CameraId | None = None,
    current: CameraId | None = None,
    progress: float = 0.0,
    observable: bool = False,
) -> PlayerAttentionSnapshot:
    return PlayerAttentionSnapshot(
        candidate_camera=candidate,
        current_watched_camera=current,
        hold_elapsed_ms=int(progress * 250),
        hold_progress=progress,
        confirmation_ms=250,
        observable=observable,
        face_detected=observable,
        eyes_open=observable,
        gaze_direction="CENTER" if observable else "UNKNOWN",
        gaze_x=0.5 if observable else None,
        confidence=0.9 if observable else 0.0,
        vision_fps=30.0 if observable else 0.0,
        timestamp_ms=1000,
        calibration_status="PROFILE",
        profile_version=2,
        profile_mirror=True,
        left_threshold=0.45,
        right_threshold=0.51,
    )


class PygameLayoutTests(unittest.TestCase):
    def test_camera_panels_are_ordered_left_center_right(self) -> None:
        layout = compute_shell_layout(1280, 720)

        self.assertEqual(
            tuple(panel.camera_id for panel in layout.camera_panels),
            (
                CameraId.CAMERA_1,
                CameraId.CAMERA_2,
                CameraId.CAMERA_3,
            ),
        )
        self.assertLess(
            layout.camera_panels[0].rect.x,
            layout.camera_panels[1].rect.x,
        )
        self.assertLess(
            layout.camera_panels[1].rect.x,
            layout.camera_panels[2].rect.x,
        )

    def test_layout_does_not_overlap_at_supported_sizes(self) -> None:
        sizes = (
            (MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT),
            (1024, 576),
            (1280, 720),
            (1600, 900),
        )

        for width, height in sizes:
            with self.subTest(size=(width, height)):
                layout = compute_shell_layout(width, height)
                rects = [panel.rect for panel in layout.camera_panels]
                for left, right in combinations(rects, 2):
                    self.assertFalse(left.overlaps(right))
                for rect in rects:
                    self.assertLessEqual(rect.right, width)
                    self.assertLessEqual(rect.bottom, height)
                    self.assertFalse(rect.overlaps(layout.debug_rect))
                    self.assertFalse(rect.overlaps(layout.hud_rect))
                self.assertFalse(layout.hud_rect.overlaps(layout.debug_rect))
                ready = layout.ready_overlay_rect
                self.assertGreater(ready.width, 0)
                self.assertGreater(ready.height, 0)
                self.assertGreaterEqual(ready.x, 0)
                self.assertGreaterEqual(ready.y, 0)
                self.assertLessEqual(ready.right, width)
                self.assertLessEqual(ready.bottom, height)

    def test_six_cameras_use_non_overlapping_two_by_three_grid(self) -> None:
        camera_ids = _six_camera_ids()
        sizes = (
            (MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT),
            (1024, 576),
            (1280, 720),
            (1600, 900),
        )

        for width, height in sizes:
            with self.subTest(size=(width, height)):
                layout = compute_shell_layout(
                    width,
                    height,
                    camera_ids=camera_ids,
                )
                panels = layout.camera_panels
                rects = tuple(panel.rect for panel in panels)

                self.assertEqual(
                    tuple(panel.camera_id for panel in panels),
                    camera_ids,
                )
                self.assertEqual(len(panels), 6)
                self.assertEqual(
                    tuple(rect.x for rect in rects[:3]),
                    tuple(rect.x for rect in rects[3:]),
                )
                self.assertEqual(len({rect.y for rect in rects[:3]}), 1)
                self.assertEqual(len({rect.y for rect in rects[3:]}), 1)
                self.assertLess(rects[0].y, rects[3].y)

                for left, right in combinations(rects, 2):
                    self.assertFalse(left.overlaps(right))
                for rect in rects:
                    self.assertGreater(rect.width, 0)
                    self.assertGreater(rect.height, 0)
                    self.assertLessEqual(rect.right, width)
                    self.assertLessEqual(rect.bottom, height)
                    self.assertFalse(rect.overlaps(layout.hud_rect))
                    self.assertFalse(rect.overlaps(layout.debug_rect))

                ready = layout.ready_overlay_rect
                self.assertGreater(ready.width, 0)
                self.assertGreater(ready.height, 0)
                self.assertGreaterEqual(ready.x, 0)
                self.assertGreaterEqual(ready.y, 0)
                self.assertLessEqual(ready.right, width)
                self.assertLessEqual(ready.bottom, height)

    def test_explicit_camera_ids_require_three_or_six_unique_values(self) -> None:
        camera_ids = _six_camera_ids()

        for invalid in (
            camera_ids[:2],
            camera_ids[:4],
            camera_ids[:5],
            camera_ids + camera_ids[:1],
            camera_ids[:5] + camera_ids[:1],
        ):
            with self.subTest(count=len(invalid), values=invalid):
                with self.assertRaises(ValueError):
                    compute_shell_layout(
                        1280,
                        720,
                        camera_ids=invalid,
                    )

    def test_layout_rejects_windows_below_minimum(self) -> None:
        with self.assertRaises(ValueError):
            compute_shell_layout(MIN_WINDOW_WIDTH - 1, MIN_WINDOW_HEIGHT)
        with self.assertRaises(ValueError):
            compute_shell_layout(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT - 1)

    def test_panel_visual_states_cover_none_candidate_and_confirmed(self) -> None:
        none = resolve_panel_visual(_snapshot(), CameraId.CAMERA_1)
        candidate = resolve_panel_visual(
            _snapshot(
                candidate=CameraId.CAMERA_1,
                progress=0.6,
                observable=True,
            ),
            CameraId.CAMERA_1,
        )
        confirmed = resolve_panel_visual(
            _snapshot(
                candidate=CameraId.CAMERA_1,
                current=CameraId.CAMERA_1,
                progress=1.0,
                observable=True,
            ),
            CameraId.CAMERA_1,
        )

        self.assertEqual(none.state, PanelVisualState.NONE)
        self.assertEqual(candidate.state, PanelVisualState.CANDIDATE)
        self.assertAlmostEqual(candidate.hold_progress, 0.6)
        self.assertEqual(confirmed.state, PanelVisualState.CONFIRMED)
        self.assertEqual(confirmed.hold_progress, 1.0)

    def test_enemy_silhouette_maps_only_to_watchable_panel_states(self) -> None:
        expected = {
            EnemyState.SPAWN: None,
            EnemyState.CAMERA_1: CameraId.CAMERA_1,
            EnemyState.CAMERA_2: CameraId.CAMERA_2,
            EnemyState.HALLWAY: CameraId.CAMERA_3,
            EnemyState.DOOR: None,
            EnemyState.ATTACK: None,
        }

        for state, expected_camera in expected.items():
            enemy = replace(
                inactive_enemy_snapshot(),
                state=state,
                started=True,
            )
            visible = tuple(
                camera
                for camera in CameraId
                if enemy_present_in_camera(enemy, camera)
            )
            with self.subTest(state=state):
                self.assertEqual(
                    visible,
                    () if expected_camera is None else (expected_camera,),
                )

    def test_multiple_enemies_are_filtered_in_sequence_order(self) -> None:
        first = replace(
            inactive_enemy_snapshot(),
            state=EnemyState.CAMERA_1,
            started=True,
        )
        second = replace(
            inactive_enemy_snapshot(),
            state=EnemyState.CAMERA_2,
            started=True,
        )
        third = replace(
            inactive_enemy_snapshot(),
            state=EnemyState.CAMERA_1,
            started=True,
        )

        visible = enemies_present_in_camera(
            (first, second, third),
            CameraId.CAMERA_1,
        )

        self.assertEqual(visible, (first, third))

    def test_silhouette_slots_are_stable_and_inside_camera_panel(self) -> None:
        panel = compute_shell_layout(800, 500).camera_panels[0].rect

        slots = compute_enemy_silhouette_slots(panel, 5)

        self.assertEqual(len(slots), 5)
        self.assertEqual(
            tuple(slot.x for slot in slots),
            tuple(sorted(slot.x for slot in slots)),
        )
        for slot in slots:
            self.assertGreater(slot.width, 0)
            self.assertGreater(slot.height, 0)
            self.assertGreaterEqual(slot.x, panel.x)
            self.assertGreaterEqual(slot.y, panel.y)
            self.assertLessEqual(slot.right, panel.right)
            self.assertLessEqual(slot.bottom, panel.bottom)

    def test_silhouette_slots_validate_count_and_allow_empty(self) -> None:
        panel = compute_shell_layout(800, 500).camera_panels[0].rect

        self.assertEqual(compute_enemy_silhouette_slots(panel, 0), ())
        for invalid in (-1, 1.5, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                compute_enemy_silhouette_slots(panel, invalid)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
