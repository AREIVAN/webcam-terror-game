from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from src.application.attention_state import PlayerAttentionSnapshot
from src.game.camera_observation import CameraId
from src.game.enemy import EnemySnapshot, watchable_camera_for_state

MIN_WINDOW_WIDTH = 800
MIN_WINDOW_HEIGHT = 500


@dataclass(frozen=True)
class LayoutRect:
    x: int
    y: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    def overlaps(self, other: LayoutRect) -> bool:
        return (
            self.x < other.right
            and self.right > other.x
            and self.y < other.bottom
            and self.bottom > other.y
        )


@dataclass(frozen=True)
class CameraPanelLayout:
    camera_id: CameraId
    rect: LayoutRect


@dataclass(frozen=True)
class PygameShellLayout:
    width: int
    height: int
    camera_panels: tuple[CameraPanelLayout, ...]
    hud_rect: LayoutRect
    debug_rect: LayoutRect
    ready_overlay_rect: LayoutRect


class PanelVisualState(str, Enum):
    NONE = "NONE"
    CANDIDATE = "CANDIDATE"
    CONFIRMED = "CONFIRMED"


@dataclass(frozen=True)
class PanelVisual:
    state: PanelVisualState
    hold_progress: float


def compute_shell_layout(
    width: int,
    height: int,
    camera_ids: Sequence[CameraId] | None = None,
) -> PygameShellLayout:
    if width < MIN_WINDOW_WIDTH or height < MIN_WINDOW_HEIGHT:
        raise ValueError(
            f"window must be at least {MIN_WINDOW_WIDTH}x{MIN_WINDOW_HEIGHT}"
        )

    resolved_camera_ids = (
        tuple(CameraId)[:3]
        if camera_ids is None
        else tuple(camera_ids)
    )
    if len(resolved_camera_ids) not in (3, 6):
        raise ValueError("camera_ids must contain exactly 3 or 6 cameras")
    if len(set(resolved_camera_ids)) != len(resolved_camera_ids):
        raise ValueError("camera_ids must not contain duplicates")

    margin = max(20, width // 40)
    gap = max(16, width // 64)
    hud_rect = LayoutRect(
        x=margin,
        y=100,
        width=width - margin * 2,
        height=34,
    )
    panel_top = max(145, height // 5)
    footer_height = max(190, height // 4)
    panel_bottom = height - footer_height - 18
    row_count = len(resolved_camera_ids) // 3
    row_gap = max(10, height // 90) if row_count == 2 else 0
    panel_height = (
        panel_bottom - panel_top - row_gap * (row_count - 1)
    ) // row_count
    panel_width = (width - margin * 2 - gap * 2) // 3

    panels = tuple(
        CameraPanelLayout(
            camera_id=camera_id,
            rect=LayoutRect(
                x=margin + (index % 3) * (panel_width + gap),
                y=panel_top + (index // 3) * (panel_height + row_gap),
                width=panel_width,
                height=panel_height,
            ),
        )
        for index, camera_id in enumerate(resolved_camera_ids)
    )
    debug_rect = LayoutRect(
        x=margin,
        y=height - footer_height,
        width=width - margin * 2,
        height=footer_height - 14,
    )
    ready_width = min(680, width - margin * 4)
    ready_height = min(350, height - margin * 4)
    ready_overlay_rect = LayoutRect(
        x=(width - ready_width) // 2,
        y=(height - ready_height) // 2,
        width=ready_width,
        height=ready_height,
    )
    return PygameShellLayout(
        width=width,
        height=height,
        camera_panels=panels,
        hud_rect=hud_rect,
        debug_rect=debug_rect,
        ready_overlay_rect=ready_overlay_rect,
    )


def resolve_panel_visual(
    snapshot: PlayerAttentionSnapshot,
    camera_id: CameraId,
) -> PanelVisual:
    if snapshot.current_watched_camera is camera_id:
        return PanelVisual(PanelVisualState.CONFIRMED, 1.0)
    if snapshot.observable and snapshot.candidate_camera is camera_id:
        return PanelVisual(
            PanelVisualState.CANDIDATE,
            min(1.0, max(0.0, snapshot.hold_progress)),
        )
    return PanelVisual(PanelVisualState.NONE, 0.0)


def enemy_present_in_camera(
    enemy: EnemySnapshot,
    camera_id: CameraId,
) -> bool:
    return (
        enemy.started
        and watchable_camera_for_state(enemy.state) is camera_id
    )


def enemies_present_in_camera(
    enemies: Sequence[EnemySnapshot],
    camera_id: CameraId,
) -> tuple[EnemySnapshot, ...]:
    return tuple(
        enemy
        for enemy in enemies
        if enemy_present_in_camera(enemy, camera_id)
    )


def compute_enemy_silhouette_slots(
    rect: LayoutRect,
    count: int,
) -> tuple[LayoutRect, ...]:
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("count must be a non-negative integer")
    if count == 0:
        return ()

    horizontal_padding = max(8, rect.width // 24)
    top_padding = min(
        max(18, rect.height // 6),
        max(4, rect.height // 3),
    )
    bottom_padding = min(
        max(18, rect.height // 5),
        max(4, rect.height // 3),
    )
    usable_width = max(1, rect.width - horizontal_padding * 2)
    slot_height = max(1, rect.height - top_padding - bottom_padding)
    return tuple(
        LayoutRect(
            x=(
                rect.x
                + horizontal_padding
                + (index * usable_width) // count
            ),
            y=rect.y + top_padding,
            width=max(
                1,
                ((index + 1) * usable_width) // count
                - (index * usable_width) // count,
            ),
            height=slot_height,
        )
        for index in range(count)
    )
