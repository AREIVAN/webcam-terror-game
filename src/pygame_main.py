from __future__ import annotations

import argparse
import importlib
import importlib.util
import math
import multiprocessing
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

from src.application.attention_state import (
    PlayerAttentionSnapshot,
    VisionWorkerMessage,
    VisionWorkerStatus,
    inactive_attention_snapshot,
)
from src.application.pygame_shell import (
    AttentionSource,
    ShellAction,
    ShellState,
    reduce_shell_state,
    should_restart,
)
from src.application.enemy_runtime import EnemyRuntime, EnemyRuntimeEntry
from src.application.game_runtime import GameRuntime
from src.application.progress_store import (
    DEFAULT_PROGRESS_PATH,
    ProgressStore,
    ProgressStoreError,
)
from src.config.settings import (
    DEFAULT_GAZE_CALIBRATION_FILE,
    CameraSettings,
    CameraWatchSettings,
    FaceTrackerSettings,
    GazeTrackerSettings,
)
from src.ui.pygame_layout import MIN_WINDOW_HEIGHT, MIN_WINDOW_WIDTH
from src.integration.vision_worker import (
    VisionWorkerClient,
    VisionWorkerConfig,
)
from src.game.enemy import EnemyDefinition, EnemyPattern, EnemyState
from src.game.enemy_ai import EnemyAI, EnemyAIConfig
from src.game.difficulty import DifficultyPreset
from src.game.night import get_night_definition, next_night_number
from src.game.camera_observation import CameraId
from src.game.power import PowerConfig, PowerSystem
from src.game.game_session import (
    GameSession,
    GameSessionConfig,
    GameSessionStatus,
)
from src.vision.calibration import (
    CalibrationError,
    CalibrationProfile,
    apply_profile_to_gaze_settings,
)
from src.integration.gaze_camera_mapper import build_camera_grid_2d_config
from src.vision.calibration_store import load_calibration_profile


class PygameStartupError(RuntimeError):
    pass


VICTORY_HOLD_MS = 2_000
NIGHT_INTRO_MS = 1_500


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    try:
        _validate_window_size(args.width, args.height)
        progress = ProgressStore(args.progress_file).load()
        if not progress.is_unlocked(args.night):
            raise PygameStartupError(
                f"La noche {args.night} está bloqueada. "
                "Completá las noches anteriores para desbloquearla."
            )
        profile = _load_required_profile(args.calibration_file)
        camera_mirror = _resolve_profile_mirror(profile, args.mirror)
        worker_config = _build_worker_config(
            args,
            profile,
            mirror=camera_mirror,
        )
        pygame_api = _load_pygame()
        _run_shell(args, worker_config, pygame_api)
    except PygameStartupError as error:
        print(f"NIGHT WATCH no pudo iniciar: {error}", file=sys.stderr)
        raise SystemExit(2) from error


def _run_shell(
    args: argparse.Namespace,
    worker_config: VisionWorkerConfig,
    pygame_api: ModuleType,
    *,
    attention_source: AttentionSource | None = None,
    game_runtime: GameRuntime | None = None,
) -> None:
    source = attention_source or VisionWorkerClient(
        worker_config,
        freshness_timeout_ms=args.vision_stale_timeout_ms,
    )
    game_audio = None
    try:
        pygame_api.init()
        if hasattr(pygame_api, "mixer"):
            from src.ui.game_audio import GameAudio

            game_audio = GameAudio(enabled=not args.no_audio)
        source.start()
        _run_initialized_shell(
            args,
            worker_config,
            pygame_api,
            source,
            game_runtime=game_runtime,
            game_audio=game_audio,
        )
    finally:
        if game_audio is not None:
            game_audio.close()
        _finalize_shell_resources(
            source,
            pygame_api,
            original_error=sys.exception(),
        )


def _finalize_shell_resources(
    source: AttentionSource,
    pygame_api: ModuleType,
    *,
    original_error: BaseException | None,
) -> None:
    cleanup_errors: list[BaseException] = []
    try:
        source.close()
    except BaseException as error:
        cleanup_errors.append(error)
    try:
        pygame_api.quit()
    except BaseException as error:
        cleanup_errors.append(error)

    if original_error is not None:
        for cleanup_error in cleanup_errors:
            original_error.add_note(
                "shell cleanup also failed: "
                f"{type(cleanup_error).__name__}: {cleanup_error}"
            )
        return
    if cleanup_errors:
        primary = cleanup_errors[0]
        for secondary in cleanup_errors[1:]:
            primary.add_note(
                "additional shell cleanup failure: "
                f"{type(secondary).__name__}: {secondary}"
            )
        raise primary


def _run_initialized_shell(
    args: argparse.Namespace,
    worker_config: VisionWorkerConfig,
    pygame_api: ModuleType,
    attention_source: AttentionSource,
    *,
    game_runtime: GameRuntime | None = None,
    game_audio: object | None = None,
) -> None:
    from src.ui.pygame_renderer import PygameRenderer

    surface = pygame_api.display.set_mode(
        (args.width, args.height),
        pygame_api.RESIZABLE,
    )
    pygame_api.display.set_caption(
        _window_caption()
    )
    renderer = PygameRenderer(surface)
    clock = pygame_api.time.Clock()
    shell_state = ShellState()
    current_night_number = args.night
    runtime = game_runtime or _build_game_runtime(
        args,
        night_number=current_night_number,
    )
    progress_store = ProgressStore(args.progress_file)
    progress_saved = False
    progress_save_failed = False
    victory_hold_remaining_ms: int | None = None
    night_intro_remaining_ms = 0
    last_transition_timestamp_ms = time.monotonic_ns() // 1_000_000
    previous_session_status = runtime.snapshot.session.status
    previous_threat_at_door = False
    inactive_snapshot = inactive_attention_snapshot(
        confirmation_ms=worker_config.watch.confirmation_ms,
        calibration_status=worker_config.calibration_status,
        profile_version=worker_config.profile_version,
        profile_mirror=worker_config.profile_mirror,
        left_threshold=worker_config.gaze.left_threshold,
        right_threshold=worker_config.gaze.right_threshold,
    )
    worker_message = VisionWorkerMessage(VisionWorkerStatus.LOADING)

    while shell_state.running:
        transition_timestamp_ms = time.monotonic_ns() // 1_000_000
        transition_delta_ms = max(
            0,
            transition_timestamp_ms - last_transition_timestamp_ms,
        )
        last_transition_timestamp_ms = transition_timestamp_ms
        if shell_state.paused:
            transition_delta_ms = 0
        if victory_hold_remaining_ms is not None:
            victory_hold_remaining_ms = max(
                0,
                victory_hold_remaining_ms - transition_delta_ms,
            )
        elif night_intro_remaining_ms > 0:
            night_intro_remaining_ms = max(
                0,
                night_intro_remaining_ms - transition_delta_ms,
            )

        worker_message = attention_source.poll_latest()
        room_ready = worker_message.status is VisionWorkerStatus.READY
        shell_state = reduce_shell_state(
            shell_state,
            ShellAction.NONE,
            room_ready=room_ready,
        )
        next_night = _resolve_next_night_transition(
            current_night_number,
            victory_hold_remaining_ms=victory_hold_remaining_ms,
            progress_save_failed=progress_save_failed,
        )
        if next_night is not None:
            attention_source.request_observation_reacquisition()
            runtime = _build_game_runtime(args, night_number=next_night)
            current_night_number = next_night
            progress_saved = False
            progress_save_failed = False
            victory_hold_remaining_ms = None
            night_intro_remaining_ms = NIGHT_INTRO_MS
            previous_session_status = GameSessionStatus.WAITING
            previous_threat_at_door = False
            shell_state = ShellState(
                running=shell_state.running,
                screen=shell_state.screen,
                room_ready=room_ready,
            )
        for event in pygame_api.event.get():
            action = _event_to_action(event, pygame_api)
            if (
                action is ShellAction.TOGGLE_PAUSE
                and runtime.snapshot.session.terminal
            ):
                action = ShellAction.NONE
            restarted = _restart_if_allowed(
                action,
                runtime,
                attention_source,
                allow_restart=not (
                    runtime.snapshot.session.status is GameSessionStatus.WON
                    and victory_hold_remaining_ms is not None
                ),
            )
            if restarted:
                progress_saved = False
                progress_save_failed = False
                victory_hold_remaining_ms = None
                night_intro_remaining_ms = 0
                previous_session_status = GameSessionStatus.WAITING
                previous_threat_at_door = False
            shell_state = reduce_shell_state(
                shell_state,
                action,
                room_ready=room_ready,
            )
            _toggle_door_if_allowed(
                action,
                runtime,
                game_active=shell_state.playable,
                game_audio=game_audio,
            )
            if event.type == pygame_api.VIDEORESIZE:
                width = max(MIN_WINDOW_WIDTH, int(event.w))
                height = max(MIN_WINDOW_HEIGHT, int(event.h))
                surface = pygame_api.display.set_mode(
                    (width, height),
                    pygame_api.RESIZABLE,
                )
                renderer.set_surface(surface)

        if not shell_state.running:
            break

        if shell_state.ready or shell_state.paused:
            game_snapshot = runtime.snapshot
        else:
            game_snapshot = runtime.update(
                worker_message,
                parent_timestamp_ms=time.monotonic_ns() // 1_000_000,
            )
        if game_snapshot.session.status is GameSessionStatus.WON and not progress_saved:
            try:
                progress_store.complete_night(current_night_number)
                progress_save_failed = False
            except ProgressStoreError:
                # A failed save must never corrupt or interrupt a completed run.
                progress_save_failed = True
            finally:
                # Avoid retrying filesystem work every frame; the next launch
                # can safely attempt persistence again if this run failed.
                progress_saved = True
            if (
                not progress_save_failed
                and next_night_number(current_night_number) is not None
            ):
                victory_hold_remaining_ms = VICTORY_HOLD_MS
        if game_audio is not None:
            if (
                game_snapshot.session.status is GameSessionStatus.WON
                and previous_session_status is not GameSessionStatus.WON
            ):
                game_audio.play("victory")  # type: ignore[attr-defined]
            elif (
                game_snapshot.session.status is GameSessionStatus.LOST
                and previous_session_status is not GameSessionStatus.LOST
            ):
                game_audio.play("defeat")  # type: ignore[attr-defined]
            threat_at_door = any(
                item.enemy.state is EnemyState.DOOR
                for item in game_snapshot.enemies
            )
            if threat_at_door and not previous_threat_at_door:
                game_audio.play("warning")  # type: ignore[attr-defined]
            previous_threat_at_door = threat_at_door
        previous_session_status = game_snapshot.session.status
        snapshot = _attention_snapshot_for_render(
            worker_message,
            session_status=game_snapshot.session.status,
            inactive_snapshot=inactive_snapshot,
        )
        renderer.render(
            snapshot,
            enemy=game_snapshot.enemy,
            enemies=tuple(item.enemy for item in game_snapshot.enemies),
            session=game_snapshot.session,
            door=game_snapshot.door,
            power=game_snapshot.power,
            show_ready_overlay=shell_state.ready,
            show_pause_overlay=shell_state.paused,
            room_ready=room_ready,
            reduced_motion=args.reduced_motion,
            animation_timestamp_ms=pygame_api.time.get_ticks(),
            camera_ids=tuple(CameraId) if args.extended_cameras else None,
            night_number=current_night_number,
            show_night_intro_overlay=night_intro_remaining_ms > 0,
        )
        pygame_api.display.flip()
        clock.tick(args.fps)


def _restart_if_allowed(
    action: ShellAction,
    runtime: GameRuntime,
    attention_source: AttentionSource,
    *,
    allow_restart: bool = True,
) -> bool:
    if not allow_restart or not should_restart(
        action,
        runtime.snapshot.session.status,
    ):
        return False
    attention_source.request_observation_reacquisition()
    runtime.reset()
    return True


def _build_game_runtime(
    args: argparse.Namespace,
    *,
    night_number: int,
) -> GameRuntime:
    night = get_night_definition(night_number)
    preset = night.preset
    return GameRuntime(
        EnemyRuntime(
            enemies=_build_enemy_roster(args, preset=preset),
            freshness_timeout_ms=args.vision_stale_timeout_ms,
        ),
        GameSession(
            GameSessionConfig(night_duration_ms=preset.night_duration_ms)
        ),
        power=PowerSystem(_build_power_config(args, preset=preset)),
    )


def _resolve_next_night_transition(
    current_night_number: int,
    *,
    victory_hold_remaining_ms: int | None,
    progress_save_failed: bool,
) -> int | None:
    """Resolve the next campaign night only after persistence and the hold."""

    if progress_save_failed or victory_hold_remaining_ms != 0:
        return None
    return next_night_number(current_night_number)


def _toggle_door_if_allowed(
    action: ShellAction,
    runtime: GameRuntime,
    *,
    game_active: bool,
    game_audio: object | None = None,
) -> bool:
    if action is not ShellAction.TOGGLE_DOOR or not game_active:
        return False
    update = runtime.toggle_door()
    if update.event is not None and game_audio is not None:
        game_audio.play("door")  # type: ignore[attr-defined]
    return update.event is not None


def _attention_snapshot_for_render(
    worker_message: VisionWorkerMessage,
    *,
    session_status: GameSessionStatus,
    inactive_snapshot: PlayerAttentionSnapshot,
) -> PlayerAttentionSnapshot:
    if session_status is GameSessionStatus.WAITING:
        return inactive_snapshot
    if (
        worker_message.status is VisionWorkerStatus.READY
        and worker_message.snapshot is not None
    ):
        return worker_message.snapshot
    return inactive_snapshot


def _build_camera_settings(
    args: argparse.Namespace,
    *,
    mirror: bool,
) -> CameraSettings:
    return CameraSettings(
        index=args.camera_index,
        width=CameraSettings.width,
        height=CameraSettings.height,
        fps=args.camera_fps,
        mirror=mirror,
    )


def _build_worker_config(
    args: argparse.Namespace,
    profile: CalibrationProfile,
    *,
    mirror: bool,
) -> VisionWorkerConfig:
    camera_settings = _build_camera_settings(args, mirror=mirror)
    face_settings = FaceTrackerSettings(input_mirrored=mirror)
    gaze_settings = apply_profile_to_gaze_settings(
        GazeTrackerSettings(input_mirrored=mirror),
        profile,
    )
    camera_mapping_2d = None
    if args.extended_cameras:
        try:
            camera_mapping_2d = build_camera_grid_2d_config(profile)
        except CalibrationError as error:
            raise PygameStartupError(
                "el modo de cámaras extendidas requiere una calibración "
                f"vertical READY: {error}. Ejecutá `python -m src.main "
                "--recalibrate`."
            ) from error
        if not camera_mapping_2d.vertical_thresholds.ready:
            raise PygameStartupError(
                "el modo de cámaras extendidas requiere calidad vertical "
                "READY. Recalibrá mirando UP, CENTER y DOWN con separación "
                "clara."
            )
    return VisionWorkerConfig(
        camera=camera_settings,
        face=face_settings,
        gaze=gaze_settings,
        watch=CameraWatchSettings(
            confirmation_ms=args.watch_confirmation_ms,
        ),
        calibration_status="PROFILE",
        profile_version=profile.version,
        profile_mirror=profile.mirror,
        debug_preview=args.vision_preview,
        debug_preview_window_name=args.vision_preview_window_name,
        camera_mapping_2d=camera_mapping_2d,
    )


def _event_to_action(event: Any, pygame_api: Any) -> ShellAction:
    if event.type == pygame_api.QUIT:
        return ShellAction.QUIT
    if event.type != pygame_api.KEYDOWN:
        return ShellAction.NONE
    if bool(getattr(event, "repeat", False)):
        return ShellAction.NONE
    if event.key == pygame_api.K_q:
        return ShellAction.QUIT
    if event.key in (pygame_api.K_p, pygame_api.K_ESCAPE):
        return ShellAction.TOGGLE_PAUSE
    if event.key in (pygame_api.K_RETURN, pygame_api.K_KP_ENTER):
        return ShellAction.START
    if event.key == pygame_api.K_r:
        return ShellAction.RESTART
    if event.key == pygame_api.K_SPACE:
        return ShellAction.TOGGLE_DOOR
    return ShellAction.NONE


def _load_required_profile(path: Path) -> CalibrationProfile:
    recalibration_command = "python -m src.main --recalibrate"
    try:
        profile = load_calibration_profile(path)
    except CalibrationError as error:
        raise PygameStartupError(
            f"el perfil de calibración es inválido: {error}. "
            f"Ejecutá `{recalibration_command}`."
        ) from error
    if profile is None:
        raise PygameStartupError(
            f"no existe un perfil válido en {path}. "
            f"Ejecutá `{recalibration_command}`."
        )
    return profile


def _load_pygame() -> ModuleType:
    install_command = "python -m pip install 'pygame>=2.6'"
    if importlib.util.find_spec("pygame") is None:
        raise PygameStartupError(
            f"Pygame no está instalado. Ejecutá `{install_command}`."
        )
    try:
        return importlib.import_module("pygame")
    except (ImportError, OSError) as error:
        raise PygameStartupError(
            "Pygame está presente pero no pudo importarse "
            f"({error}). Reinstalalo con `{install_command}`."
        ) from error


def _resolve_profile_mirror(
    profile: CalibrationProfile,
    override: bool | None,
) -> bool:
    if override is None or override is profile.mirror:
        return profile.mirror
    recalibrate_command = "python -m src.main --recalibrate"
    if override is False:
        recalibrate_command += " --no-mirror"
    raise PygameStartupError(
        f"mirror mismatch: perfil={profile.mirror}, solicitado={override}. "
        f"Ejecutá `{recalibrate_command}` para recalibrar o quitá el override."
    )


def _validate_window_size(width: int, height: int) -> None:
    if width < MIN_WINDOW_WIDTH or height < MIN_WINDOW_HEIGHT:
        raise PygameStartupError(
            f"la ventana mínima es {MIN_WINDOW_WIDTH}x{MIN_WINDOW_HEIGHT}"
        )


def _window_caption(*, extended_cameras: bool | None = None) -> str:
    del extended_cameras
    return "NIGHT WATCH"


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _night_number(value: str) -> int:
    parsed = _positive_int(value)
    if parsed > 3:
        raise argparse.ArgumentTypeError("night must be between 1 and 3")
    return parsed


def _probability(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("value must be a probability in [0, 1]")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise argparse.ArgumentTypeError(
            "value must be finite and non-negative"
        )
    return parsed


def _non_empty_string(value: str) -> str:
    parsed = value.strip()
    if not parsed or "\x00" in parsed:
        raise argparse.ArgumentTypeError(
            "value must be a non-empty string without NUL characters"
        )
    return parsed


def _build_enemy_config(
    args: argparse.Namespace,
    *,
    preset: DifficultyPreset | None = None,
) -> EnemyAIConfig:
    return EnemyAIConfig(
        movement_check_interval_ms=(
            args.enemy_check_ms if preset is None else preset.enemy_check_interval_ms
        ),
        movement_probability=(
            args.enemy_move_probability if preset is None else preset.enemy_move_probability
        ),
        seed=args.enemy_seed,
    )


def _build_enemy_roster(
    args: argparse.Namespace,
    *,
    preset: DifficultyPreset | None = None,
) -> tuple[EnemyRuntimeEntry, ...]:
    secondary_seed = (
        None if args.enemy_seed is None else args.enemy_seed + 1
    )
    return (
        EnemyRuntimeEntry(
            definition=EnemyDefinition(
                enemy_id="watcher",
                name="The Watcher",
                activation_delay_ms=0,
            ),
            enemy_ai=EnemyAI(_build_enemy_config(args, preset=preset)),
        ),
        EnemyRuntimeEntry(
            definition=EnemyDefinition(
                enemy_id="lurker",
                name="The Lurker",
                activation_delay_ms=args.second_enemy_activation_ms,
            ),
            enemy_ai=EnemyAI(
                EnemyAIConfig(
                    movement_check_interval_ms=(
                        args.second_enemy_check_ms
                        if preset is None
                        else preset.second_enemy_check_interval_ms
                    ),
                    movement_probability=(
                        args.second_enemy_move_probability
                        if preset is None
                        else preset.second_enemy_move_probability
                    ),
                    pattern=EnemyPattern.LURKER,
                    unobserved_checks_required=(
                        args.lurker_unobserved_checks
                        if preset is None
                        else preset.lurker_unobserved_checks_required
                    ),
                    seed=secondary_seed,
                )
            ),
        ),
    )


def _build_power_config(
    args: argparse.Namespace,
    *,
    preset: DifficultyPreset | None = None,
) -> PowerConfig:
    return PowerConfig(
        capacity=args.power_capacity if preset is None else preset.power_capacity,
        passive_drain_per_second=(
            args.passive_drain_per_second
            if preset is None
            else preset.passive_drain_per_second
        ),
        closed_door_drain_per_second=(
            args.door_drain_per_second
            if preset is None
            else preset.closed_door_drain_per_second
        ),
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "NIGHT WATCH — juego de supervivencia de vigilancia."
        )
    )
    parser.add_argument(
        "--calibration-file",
        type=Path,
        default=DEFAULT_GAZE_CALIBRATION_FILE,
    )
    parser.add_argument("--progress-file", type=Path, default=DEFAULT_PROGRESS_PATH)
    parser.add_argument("--night", type=_night_number, default=1)
    parser.add_argument("--camera-index", type=int, default=0)
    mirror_mode = parser.add_mutually_exclusive_group()
    mirror_mode.add_argument("--mirror", dest="mirror", action="store_true")
    mirror_mode.add_argument("--no-mirror", dest="mirror", action="store_false")
    parser.set_defaults(mirror=None)
    parser.add_argument("--watch-confirmation-ms", type=_positive_int, default=250)
    parser.add_argument("--width", type=_positive_int, default=1280)
    parser.add_argument("--height", type=_positive_int, default=720)
    parser.add_argument("--fps", type=_positive_int, default=60)
    parser.add_argument(
        "--reduced-motion",
        action="store_true",
        help="desactiva jitter, scanlines y pulsos para una experiencia estable",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="desactiva los feedbacks sonoros opcionales",
    )
    parser.add_argument("--camera-fps", type=_positive_int, default=30)
    parser.add_argument(
        "--extended-cameras",
        action="store_true",
        help=(
            "enable six cameras mapped from calibrated gaze_x/gaze_y; "
            "requires vertical calibration READY"
        ),
    )
    parser.add_argument(
        "--vision-preview",
        action="store_true",
        help=(
            "show the worker-local computer-view preview without sending "
            "frames over IPC"
        ),
    )
    parser.add_argument(
        "--vision-preview-window-name",
        type=_non_empty_string,
        default="FNAF Vision - Computer View",
        help="non-empty title for the optional vision preview window",
    )
    parser.add_argument(
        "--vision-stale-timeout-ms",
        type=_positive_int,
        default=250,
    )
    parser.add_argument("--enemy-check-ms", type=_positive_int, default=3000)
    parser.add_argument(
        "--enemy-move-probability",
        type=_probability,
        default=0.35,
    )
    parser.add_argument("--enemy-seed", type=int, default=None)
    parser.add_argument(
        "--second-enemy-activation-ms",
        type=_positive_int,
        default=30_000,
    )
    parser.add_argument(
        "--second-enemy-check-ms",
        type=_positive_int,
        default=2500,
    )
    parser.add_argument(
        "--second-enemy-move-probability",
        type=_probability,
        default=0.45,
    )
    parser.add_argument(
        "--lurker-unobserved-checks",
        type=_positive_int,
        default=2,
        help="consecutive unobserved checks required by The Lurker",
    )
    parser.add_argument("--night-duration-ms", type=_positive_int, default=60_000)
    parser.add_argument("--power-capacity", type=_positive_float, default=100.0)
    parser.add_argument(
        "--passive-drain-per-second",
        type=_non_negative_float,
        default=0.20,
    )
    parser.add_argument(
        "--door-drain-per-second",
        type=_non_negative_float,
        default=2.0,
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
