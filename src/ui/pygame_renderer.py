from __future__ import annotations

import math
from collections.abc import Sequence

import pygame

from src.application.attention_state import (
    PlayerAttentionSnapshot,
    VisionWorkerStatus,
)
from src.game.camera_observation import CameraId
from src.game.door import DoorSnapshot, DoorState
from src.game.enemy import (
    EnemyMoveOutcome,
    EnemySnapshot,
    EnemyState,
)
from src.game.game_session import (
    GameSessionSnapshot,
    GameSessionStatus,
    inactive_game_session_snapshot,
)
from src.game.power import PowerSnapshot
from src.ui.pygame_layout import (
    LayoutRect,
    PanelVisualState,
    compute_enemy_silhouette_slots,
    compute_shell_layout,
    enemy_present_in_camera,
    resolve_panel_visual,
)

BACKGROUND = (7, 9, 14)
WALL = (17, 21, 29)
FLOOR = (10, 13, 18)
PANEL_FILL = (12, 19, 24)
PANEL_BORDER = (52, 65, 72)
TEXT = (221, 228, 224)
MUTED = (122, 137, 139)
AMBER = (236, 170, 65)
CYAN_GREEN = (63, 226, 184)
RED = (210, 76, 76)
ENEMY_EYE_COLORS = (
    (190, 205, 166),
    (236, 170, 65),
    (120, 192, 232),
    (200, 112, 180),
    (136, 218, 126),
)
MAX_VISIBLE_ENEMIES_PER_CAMERA = 5


class PygameRenderer:
    """Render the atmospheric office shell from an abstract attention snapshot."""

    def __init__(self, surface: pygame.Surface) -> None:
        self._surface = surface
        self._title_font = pygame.font.Font(None, 34)
        self._panel_font = pygame.font.Font(None, 28)
        self._small_font = pygame.font.Font(None, 22)
        self._terminal_font = pygame.font.Font(None, 86)
        self._terminal_subtitle_font = pygame.font.Font(None, 46)

    def set_surface(self, surface: pygame.Surface) -> None:
        self._surface = surface

    def render(
        self,
        snapshot: PlayerAttentionSnapshot,
        *,
        enemy: EnemySnapshot | None = None,
        enemies: Sequence[EnemySnapshot] | None = None,
        session: GameSessionSnapshot | None = None,
        door: DoorSnapshot | None = None,
        power: PowerSnapshot | None = None,
        show_ready_overlay: bool = False,
        show_pause_overlay: bool = False,
        room_ready: bool = True,
        reduced_motion: bool = False,
        night_number: int = 1,
        show_night_intro_overlay: bool = False,
        animation_timestamp_ms: int | float | None = None,
        camera_ids: Sequence[CameraId] | None = None,
        **_legacy_options: object,
    ) -> None:
        # Older smoke tools still pass diagnostic options. They are deliberately
        # ignored so no technical state can reach the player-facing surface.
        enemy_snapshots = _normalize_enemies(enemy, enemies)
        session_snapshot = session or inactive_game_session_snapshot()
        door_snapshot = door or DoorSnapshot(DoorState.OPEN)
        power_snapshot = power or _default_power_snapshot()
        if not isinstance(reduced_motion, bool):
            raise TypeError("reduced_motion must be bool")
        if (
            not isinstance(night_number, int)
            or isinstance(night_number, bool)
            or not 1 <= night_number <= 3
        ):
            raise ValueError("night_number must be between 1 and 3")
        resolved_timestamp_ms = _resolve_animation_timestamp_ms(animation_timestamp_ms)
        timestamp_ms = 0 if reduced_motion else resolved_timestamp_ms
        width, height = self._surface.get_size()
        layout = compute_shell_layout(
            width,
            height,
            camera_ids=camera_ids,
        )
        self._draw_office(width, height)
        self._draw_header(night_number)
        self._draw_power_hud(
            layout.hud_rect,
            power_snapshot,
            door_snapshot,
            session_snapshot,
        )

        for panel_index, panel in enumerate(layout.camera_panels):
            self._draw_camera_panel(
                panel.camera_id,
                panel.rect,
                snapshot,
                enemy_snapshots,
                texture_seed=panel_index + 1,
            )

        self._draw_enemy_banner(
            enemy_snapshots,
            width,
            layout.camera_panels[0].rect.y,
        )
        if session_snapshot.terminal:
            self._draw_terminal_overlay(
                session_snapshot,
                timestamp_ms,
                reduced_motion=reduced_motion,
            )
        elif show_ready_overlay:
            self._draw_ready_overlay(
                layout.ready_overlay_rect,
                timestamp_ms,
                room_ready=room_ready,
                reduced_motion=reduced_motion,
            )
        elif show_pause_overlay:
            self._draw_pause_overlay(layout.ready_overlay_rect)
        elif show_night_intro_overlay:
            self._draw_night_intro_overlay(night_number)

    def _draw_office(self, width: int, height: int) -> None:
        self._surface.fill(BACKGROUND)
        wall_bottom = int(height * 0.72)
        pygame.draw.rect(self._surface, WALL, (0, 0, width, wall_bottom))
        pygame.draw.polygon(
            self._surface,
            FLOOR,
            ((0, wall_bottom), (width, wall_bottom), (width, height), (0, height)),
        )
        pygame.draw.line(
            self._surface,
            (35, 40, 43),
            (0, wall_bottom),
            (width, wall_bottom),
            2,
        )
        for y in range(0, wall_bottom, 10):
            shade = 15 + (y % 30) // 10
            pygame.draw.line(
                self._surface,
                (shade, shade + 3, shade + 5),
                (0, y),
                (width, y),
            )

        desk_width = int(width * 0.44)
        desk_rect = pygame.Rect(
            (width - desk_width) // 2,
            int(height * 0.78),
            desk_width,
            max(24, height // 14),
        )
        pygame.draw.rect(self._surface, (24, 25, 27), desk_rect)
        pygame.draw.line(
            self._surface,
            (57, 55, 51),
            desk_rect.topleft,
            desk_rect.topright,
            2,
        )

    def _draw_header(self, night_number: int) -> None:
        title_text, subtitle_text = _header_texts()
        title = self._title_font.render(
            f"{title_text}  ·  NIGHT {night_number}",
            True,
            TEXT,
        )
        subtitle = self._small_font.render(
            subtitle_text,
            True,
            MUTED,
        )
        self._surface.blit(title, (28, 22))
        self._surface.blit(subtitle, (30, 58))

    def _draw_camera_panel(
        self,
        camera_id: CameraId,
        rect: LayoutRect,
        snapshot: PlayerAttentionSnapshot,
        enemies: tuple[EnemySnapshot, ...],
        *,
        texture_seed: int,
    ) -> None:
        compact = rect.height < 120
        visual = resolve_panel_visual(snapshot, camera_id)
        pygame_rect = pygame.Rect(rect.x, rect.y, rect.width, rect.height)
        pygame.draw.rect(self._surface, PANEL_FILL, pygame_rect)
        self._draw_camera_texture(pygame_rect, texture_seed=texture_seed)
        camera_enemies = tuple(
            (sequence_index, enemy)
            for sequence_index, enemy in enumerate(enemies)
            if enemy_present_in_camera(enemy, camera_id)
        )
        visible_enemies = camera_enemies[:MAX_VISIBLE_ENEMIES_PER_CAMERA]
        slots = compute_enemy_silhouette_slots(rect, len(visible_enemies))
        for (sequence_index, _enemy), slot in zip(
            visible_enemies,
            slots,
        ):
            self._draw_enemy_silhouette(slot, sequence_index)
        if len(camera_enemies) > len(visible_enemies):
            hidden_count = len(camera_enemies) - len(visible_enemies)
            hidden = self._small_font.render(
                f"+{hidden_count}",
                True,
                AMBER,
            )
            self._surface.blit(
                hidden,
                (rect.right - hidden.get_width() - 12, rect.y + 14),
            )

        border_color = PANEL_BORDER
        border_width = 2
        if visual.state is PanelVisualState.CANDIDATE:
            border_color = AMBER
            border_width = 4
        elif visual.state is PanelVisualState.CONFIRMED:
            border_color = CYAN_GREEN
            border_width = 5
        pygame.draw.rect(
            self._surface,
            border_color,
            pygame_rect,
            border_width,
        )

        label_font = self._small_font if compact else self._panel_font
        label = label_font.render(_camera_label(camera_id), True, TEXT)
        self._surface.blit(
            label,
            (rect.x + (9 if compact else 16), rect.y + (7 if compact else 14)),
        )

        if visual.state is PanelVisualState.CANDIDATE:
            self._draw_hold_bar(rect, visual.hold_progress)
        elif visual.state is PanelVisualState.CONFIRMED:
            watching = self._small_font.render(
                "WATCHING" if compact else "CURRENTLY WATCHING",
                True,
                CYAN_GREEN,
            )
            self._surface.blit(
                watching,
                (
                    rect.x + (rect.width - watching.get_width()) // 2,
                    rect.bottom - (21 if compact else 34),
                ),
            )

    def _draw_enemy_silhouette(
        self,
        slot: LayoutRect,
        identity_index: int,
    ) -> None:
        center_x = slot.x + slot.width // 2
        floor_y = slot.bottom
        body_width = max(12, min(42, slot.width * 2 // 3))
        body_height = max(18, min(88, slot.height * 2 // 3))
        body = pygame.Rect(
            center_x - body_width // 2,
            floor_y - body_height,
            body_width,
            body_height,
        )
        pygame.draw.ellipse(self._surface, (2, 3, 4), body)
        head_radius = max(6, body_width // 2)
        head_center = (center_x, body.top - head_radius // 2)
        pygame.draw.circle(self._surface, (1, 2, 3), head_center, head_radius)
        eye_offset = max(5, head_radius // 3)
        eye_y = head_center[1] - 2
        eye_color = ENEMY_EYE_COLORS[
            identity_index % len(ENEMY_EYE_COLORS)
        ]
        pygame.draw.circle(
            self._surface,
            eye_color,
            (center_x - eye_offset, eye_y),
            2,
        )
        pygame.draw.circle(
            self._surface,
            eye_color,
            (center_x + eye_offset, eye_y),
            2,
        )
        identity = self._small_font.render(
            f"THREAT {identity_index + 1}",
            True,
            eye_color,
        )
        self._surface.blit(
            identity,
            (
                center_x - identity.get_width() // 2,
                min(slot.bottom - identity.get_height(), body.bottom + 3),
            ),
        )

    def _draw_camera_texture(
        self,
        rect: pygame.Rect,
        *,
        texture_seed: int,
    ) -> None:
        top_inset = min(48, max(24, rect.height // 3))
        bottom_inset = min(24, max(8, rect.height // 6))
        texture_top = rect.top + top_inset
        texture_bottom = rect.bottom - bottom_inset
        for y in range(texture_top, texture_bottom, 7):
            pygame.draw.line(
                self._surface,
                (18, 30, 33),
                (rect.left + 3, y),
                (rect.right - 3, y),
            )
        for index in range(32):
            x = rect.left + 8 + (
                (index * 53 + texture_seed * 97) % max(1, rect.width - 16)
            )
            y = texture_top + (
                (index * 31 + texture_seed * 43)
                % max(1, texture_bottom - texture_top)
            )
            shade = 45 + (index * 11 + texture_seed * 7) % 35
            pygame.draw.circle(
                self._surface,
                (shade, shade + 3, shade + 1),
                (x, y),
                1,
            )

        center_x = rect.centerx
        floor_y = rect.bottom - min(68, max(16, rect.height // 4))
        fixture_height = min(72, max(16, rect.height // 2))
        fixture_width = min(68, max(32, rect.width // 4))
        pygame.draw.line(
            self._surface,
            (41, 51, 51),
            (rect.left + 22, floor_y),
            (rect.right - 22, floor_y),
            2,
        )
        pygame.draw.rect(
            self._surface,
            (22, 31, 33),
            (
                center_x - fixture_width // 2,
                floor_y - fixture_height,
                fixture_width,
                fixture_height,
            ),
            2,
        )

    def _draw_hold_bar(self, rect: LayoutRect, progress: float) -> None:
        compact = rect.height < 120
        bar_rect = pygame.Rect(
            rect.x + (10 if compact else 18),
            rect.bottom - (13 if compact else 30),
            rect.width - (20 if compact else 36),
            6 if compact else 10,
        )
        pygame.draw.rect(self._surface, (40, 35, 26), bar_rect)
        filled = bar_rect.copy()
        filled.width = int(bar_rect.width * progress)
        if filled.width > 0:
            pygame.draw.rect(self._surface, AMBER, filled)

    def _draw_power_hud(
        self,
        rect: LayoutRect,
        power: PowerSnapshot,
        door: DoorSnapshot,
        session: GameSessionSnapshot,
    ) -> None:
        background = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        background.fill((4, 7, 10, 230))
        self._surface.blit(background, (rect.x, rect.y))
        compact = rect.width < 900
        bar_width = min(180 if compact else 220, max(110, rect.width // 5))
        bar = pygame.Rect(rect.x + 12, rect.y + 11, bar_width, 12)
        pygame.draw.rect(self._surface, (39, 42, 43), bar)
        filled = bar.copy()
        filled.width = int(bar.width * power.normalized)
        power_color = RED if power.depleted else CYAN_GREEN
        if filled.width:
            pygame.draw.rect(self._surface, power_color, filled)
        pygame.draw.rect(self._surface, PANEL_BORDER, bar, 1)

        power_label = _power_hud_label(power)
        power_color = RED if power.depleted else TEXT
        rendered = self._small_font.render(power_label, True, power_color)
        self._surface.blit(
            rendered,
            (bar.right + 14, rect.y + 8),
        )

        door_label = _door_hud_label(door, power)
        door_rendered = self._small_font.render(
            door_label,
            True,
            RED if door.closed and not power.depleted else TEXT,
        )
        door_x = rect.x + rect.width // 2
        self._surface.blit(door_rendered, (door_x, rect.y + 8))

        progress = int(round(session.progress * 100.0))
        clock_label = f"{_night_clock_label(session)}  {progress:02d}% TO 6 AM"
        clock_rendered = self._small_font.render(clock_label, True, CYAN_GREEN)
        self._surface.blit(
            clock_rendered,
            (rect.right - clock_rendered.get_width() - 12, rect.y + 8),
        )

    def _draw_enemy_banner(
        self,
        enemies: tuple[EnemySnapshot, ...],
        width: int,
        panel_top: int,
    ) -> None:
        banner = _enemy_banner_for_sequence(enemies)
        if banner is None:
            return
        text, color = banner
        rendered = self._small_font.render(text, True, color)
        background = pygame.Surface(
            (rendered.get_width() + 24, rendered.get_height() + 12),
            pygame.SRCALPHA,
        )
        background.fill((4, 5, 7, 220))
        x = (width - background.get_width()) // 2
        y = panel_top + 52
        self._surface.blit(background, (x, y))
        self._surface.blit(rendered, (x + 12, y + 6))

    def _draw_terminal_overlay(
        self,
        session: GameSessionSnapshot,
        timestamp_ms: int,
        *,
        reduced_motion: bool,
    ) -> None:
        width, height = self._surface.get_size()
        if session.status is GameSessionStatus.LOST:
            self._surface.fill((3, 0, 2))
            phase = 0.0 if reduced_motion else timestamp_ms / 85.0
            jitter_x = 0 if reduced_motion else int(round(math.sin(phase * 1.7) * 5))
            jitter_y = 0 if reduced_motion else int(round(math.cos(phase * 2.3) * 3))
            pulse = 0.5 if reduced_motion else (math.sin(phase) + 1.0) / 2.0
            accent = (
                min(255, RED[0] + int(35 * pulse)),
                RED[1],
                RED[2],
            )
            center_x = width // 2 + jitter_x
            center_y = height // 2 - 40
            if not reduced_motion:
                scan_offset = timestamp_ms // 14 % 11
                for y in range(scan_offset, height, 11):
                    pygame.draw.line(
                        self._surface,
                        (15, 1, 5),
                        (0, y),
                        (width, y),
                    )
            pygame.draw.ellipse(
                self._surface,
                (12, 2, 5),
                (
                    center_x - 90,
                    center_y - 130 + jitter_y,
                    180,
                    280,
                ),
            )
            pygame.draw.circle(
                self._surface,
                (2, 1, 2),
                (center_x, center_y - 130 + jitter_y),
                78 + int(3 * pulse),
            )
            pygame.draw.circle(
                self._surface,
                accent,
                (center_x - 28, center_y - 142 + jitter_y),
                5 + int(3 * pulse),
            )
            pygame.draw.circle(
                self._surface,
                accent,
                (center_x + 28, center_y - 142 + jitter_y),
                5 + int(3 * pulse),
            )
            title = "GAME OVER"
            subtitle = "THE NIGHT FOUND YOU"
        else:
            self._surface.fill((1, 10, 14))
            phase = 0.0 if reduced_motion else timestamp_ms / 420.0
            pulse = 0.5 if reduced_motion else (math.sin(phase) + 1.0) / 2.0
            accent = (
                CYAN_GREEN[0],
                min(255, CYAN_GREEN[1] + int(22 * pulse)),
                min(255, CYAN_GREEN[2] + int(25 * pulse)),
            )
            if not reduced_motion:
                scan_offset = timestamp_ms // 24 % 18
                for offset in range(scan_offset, height, 18):
                    pygame.draw.line(
                        self._surface,
                        (3, 24, 28),
                        (0, offset),
                        (width, offset),
                    )
            title = "6 AM"
            subtitle = "YOU MADE IT THROUGH THE NIGHT"

        self._blit_centered(
            self._terminal_font.render(title, True, accent),
            height // 2 - 52,
        )
        self._blit_centered(
            self._terminal_subtitle_font.render(subtitle, True, TEXT),
            height // 2 + 22,
        )
        controls = self._panel_font.render(
            "R — TRY AGAIN    Q — LEAVE",
            True,
            MUTED,
        )
        self._blit_centered(controls, height // 2 + 82)

    def _draw_ready_overlay(
        self,
        rect: LayoutRect,
        timestamp_ms: int,
        *,
        room_ready: bool,
        reduced_motion: bool,
    ) -> None:
        dimmer = pygame.Surface(self._surface.get_size(), pygame.SRCALPHA)
        dimmer.fill((0, 0, 0, 205))
        self._surface.blit(dimmer, (0, 0))

        card = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        card.fill((6, 11, 15, 242))
        self._surface.blit(card, (rect.x, rect.y))
        pulse = 0.5 if reduced_motion else (math.sin(timestamp_ms / 360.0) + 1.0) / 2.0
        border = (
            CYAN_GREEN[0],
            min(255, CYAN_GREEN[1] + int(20 * pulse)),
            CYAN_GREEN[2],
        )
        pygame.draw.rect(
            self._surface,
            border,
            pygame.Rect(rect.x, rect.y, rect.width, rect.height),
            3,
        )

        title = self._terminal_subtitle_font.render(
            _ready_title(),
            True,
            border,
        )
        self._surface.blit(
            title,
            (
                rect.x + (rect.width - title.get_width()) // 2,
                rect.y + 28,
            ),
        )
        for index, line in enumerate(_ready_overlay_lines(room_ready)):
            rendered = self._panel_font.render(line, True, TEXT)
            self._surface.blit(
                rendered,
                (
                    rect.x + (rect.width - rendered.get_width()) // 2,
                    rect.y + 98 + index * 46,
                ),
            )

    def _draw_pause_overlay(self, rect: LayoutRect) -> None:
        dimmer = pygame.Surface(self._surface.get_size(), pygame.SRCALPHA)
        dimmer.fill((0, 0, 0, 195))
        self._surface.blit(dimmer, (0, 0))

        card = pygame.Rect(rect.x, rect.y, rect.width, rect.height)
        pygame.draw.rect(self._surface, (6, 11, 15), card)
        pygame.draw.rect(self._surface, AMBER, card, 3)

        title = self._terminal_subtitle_font.render("PAUSED", True, AMBER)
        self._surface.blit(
            title,
            (card.x + (card.width - title.get_width()) // 2, card.y + 42),
        )
        lines = (
            "P / ESC — CONTINUE",
            "Q — LEAVE THE NIGHT",
        )
        for index, line in enumerate(lines):
            rendered = self._panel_font.render(line, True, TEXT)
            self._surface.blit(
                rendered,
                (
                    card.x + (card.width - rendered.get_width()) // 2,
                    card.y + 128 + index * 48,
                ),
            )

    def _draw_night_intro_overlay(self, night_number: int) -> None:
        width, height = self._surface.get_size()
        dimmer = pygame.Surface(self._surface.get_size(), pygame.SRCALPHA)
        dimmer.fill((0, 0, 0, 185))
        self._surface.blit(dimmer, (0, 0))

        title = self._terminal_font.render(
            f"NIGHT {night_number}",
            True,
            CYAN_GREEN,
        )
        subtitle = self._terminal_subtitle_font.render(
            "THE SHIFT CONTINUES",
            True,
            TEXT,
        )
        prompt = self._panel_font.render(
            "STAY ALERT",
            True,
            MUTED,
        )
        self._surface.blit(
            title,
            ((width - title.get_width()) // 2, height // 2 - 110),
        )
        self._surface.blit(
            subtitle,
            ((width - subtitle.get_width()) // 2, height // 2 - 20),
        )
        self._surface.blit(
            prompt,
            ((width - prompt.get_width()) // 2, height // 2 + 62),
        )

    def _blit_centered(self, rendered: pygame.Surface, y: int) -> None:
        width = self._surface.get_width()
        self._surface.blit(rendered, ((width - rendered.get_width()) // 2, y))


def _header_texts() -> tuple[str, str]:
    return (
        "NIGHT WATCH",
        "WATCH THE CAMERAS. SURVIVE UNTIL 6 AM.",
    )


def _ready_title() -> str:
    return "THE NIGHT BEGINS"


def _normalize_enemies(
    enemy: EnemySnapshot | None,
    enemies: Sequence[EnemySnapshot] | None,
) -> tuple[EnemySnapshot, ...]:
    normalized = (
        tuple(enemies)
        if enemies is not None
        else () if enemy is None else (enemy,)
    )
    if any(not isinstance(item, EnemySnapshot) for item in normalized):
        raise TypeError("enemies must contain only EnemySnapshot values")
    return normalized


def _resolve_animation_timestamp_ms(
    timestamp_ms: int | float | None,
) -> int:
    if timestamp_ms is None:
        return pygame.time.get_ticks()
    if (
        isinstance(timestamp_ms, bool)
        or not isinstance(timestamp_ms, (int, float))
        or not math.isfinite(timestamp_ms)
        or timestamp_ms < 0
    ):
        raise ValueError(
            "animation_timestamp_ms must be a finite non-negative number"
        )
    return int(timestamp_ms)


def _ready_overlay_lines(room_ready: bool = True) -> tuple[str, ...]:
    if not room_ready:
        return (
            "THE ROOM IS WAKING...",
            "THE NIGHT WILL BEGIN SOON",
            "PLEASE WAIT",
        )
    return (
        "WATCH LEFT, CENTER, OR RIGHT",
        "KEEP THE THREAT BACK",
        "SPACE — OPEN / CLOSE THE DOOR",
        "SURVIVE UNTIL 6 AM",
        "ENTER — BEGIN THE NIGHT",
    )


def _power_hud_label(
    power: PowerSnapshot,
    door: DoorSnapshot | None = None,
    *,
    compact: bool | None = None,
) -> str:
    if power.depleted:
        label = "POWER OUT"
        return (
            f"{label} — DOOR FORCED OPEN"
            if door is not None
            else "ENERGY EMPTY"
        )
    label = f"ENERGY {power.normalized * 100.0:.0f}%"
    if door is None:
        return label
    return f"{label} · {_door_hud_label(door, power)}"


def _default_power_snapshot() -> PowerSnapshot:
    """Return a neutral render fallback without constructing a domain service."""

    return PowerSnapshot(
        capacity=100.0,
        remaining=100.0,
        normalized=1.0,
        depleted=False,
        passive_drain_per_second=0.20,
        closed_door_drain_per_second=2.0,
    )


def _door_hud_label(door: DoorSnapshot, power: PowerSnapshot) -> str:
    if power.depleted:
        return "DOOR FORCED OPEN"
    return "DOOR CLOSED" if door.closed else "DOOR OPEN"


def _night_clock_label(session: GameSessionSnapshot) -> str:
    hour = min(6, int(round(session.progress * 6.0)))
    return f"{hour} AM"


def _camera_label(camera_id: CameraId) -> str:
    suffix = camera_id.value.rsplit("_", 1)[-1]
    return f"CAM {suffix}"


def _worker_status_text(
    status: VisionWorkerStatus,
    error: str | None,
) -> tuple[str, tuple[int, int, int]]:
    """Compatibility helper for diagnostics smoke checks; never rendered."""
    if status is VisionWorkerStatus.READY:
        return ("VISION WORKER: READY", CYAN_GREEN)
    if status is VisionWorkerStatus.STALE:
        return ("VISION WORKER: STALE — WAITING FOR FRESH FRAMES", RED)
    if status is VisionWorkerStatus.ERROR:
        detail = (error or "unknown error").replace("\n", " ")
        return (f"VISION WORKER ERROR: {detail[:88]}", RED)
    if status is VisionWorkerStatus.STOPPED:
        return ("VISION WORKER: STOPPED", RED)
    return ("VISION WORKER: LOADING...", AMBER)


def _enemy_banner(
    enemy: EnemySnapshot,
) -> tuple[str, tuple[int, int, int]] | None:
    if enemy.state is EnemyState.DOOR:
        color = (
            RED
            if enemy.last_outcome is EnemyMoveOutcome.BLOCKED_BY_DOOR
            else AMBER
        )
        return ("ENEMY AT DOOR", color)
    if enemy.state is EnemyState.ATTACK:
        return ("ENEMY STATE: ATTACK", RED)
    return None


def _player_enemy_banner(text: str) -> str:
    if text == "ENEMY AT DOOR":
        return "THREAT AT THE DOOR"
    if text == "ENEMY STATE: ATTACK":
        return "THE NIGHT FOUND YOU"
    return text


def _enemy_banner_for_sequence(
    enemies: tuple[EnemySnapshot, ...],
) -> tuple[str, tuple[int, int, int]] | None:
    if len(enemies) == 1:
        banner = _enemy_banner(enemies[0])
        if banner is None:
            return None
        text, color = banner
        return (_player_enemy_banner(text), color)

    for target_state in (EnemyState.ATTACK, EnemyState.DOOR):
        for index, enemy in enumerate(enemies):
            if enemy.state is not target_state:
                continue
            banner = _enemy_banner(enemy)
            if banner is None:
                continue
            text, color = banner
            return (f"THREAT {index + 1}: {_player_enemy_banner(text)}", color)
    return None
