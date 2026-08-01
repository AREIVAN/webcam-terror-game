from __future__ import annotations

import ast
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.application.pygame_shell import (
    ShellAction,
    ShellScreen,
    ShellState,
    reduce_shell_state,
    should_restart,
)
from src.application.attention_state import (
    VisionWorkerMessage,
    VisionWorkerStatus,
    inactive_attention_snapshot,
)
from src.game.camera_observation import CameraId
from src.game.enemy import EnemyPattern
from src.game.game_session import GameSessionStatus
from src.pygame_main import (
    PygameStartupError,
    _attention_snapshot_for_render,
    _build_camera_settings,
    _build_enemy_config,
    _build_enemy_roster,
    _build_game_runtime,
    _build_power_config,
    _build_worker_config,
    _event_to_action,
    _load_pygame,
    _load_required_profile,
    _parse_args,
    _resolve_next_night_transition,
    _restart_if_allowed,
    _toggle_door_if_allowed,
    _window_caption,
    _resolve_profile_mirror,
    main as pygame_main,
)
from src.vision.calibration import build_calibration_profile
from src.integration.gaze_camera_mapper import map_gaze_to_camera
from src.vision.vision_state import GazeDirection
from tests.test_calibration import _face, _gaze, _target_results


class _FakePygame:
    QUIT = 1
    KEYDOWN = 2
    VIDEORESIZE = 3
    K_q = 10
    K_ESCAPE = 11
    K_p = 12
    K_r = 13
    K_SPACE = 14
    K_RETURN = 15
    K_KP_ENTER = 16


class _RestartRuntime:
    def __init__(self, status: GameSessionStatus) -> None:
        self._status = status
        self.reset_count = 0

    @property
    def snapshot(self) -> object:
        return SimpleNamespace(
            session=SimpleNamespace(status=self._status),
        )

    def reset(self) -> object:
        self.reset_count += 1
        self._status = GameSessionStatus.WAITING
        return self.snapshot

    def toggle_door(self) -> object:
        if self._status is not GameSessionStatus.PLAYING:
            return SimpleNamespace(event=None)
        return SimpleNamespace(event=object())


class _ReacquiringSource:
    def __init__(self) -> None:
        self.reacquire_count = 0

    def request_observation_reacquisition(self) -> None:
        self.reacquire_count += 1


class PygameShellStateTests(unittest.TestCase):
    def test_shell_blocks_start_until_room_is_ready(self) -> None:
        initial = ShellState()

        blocked = reduce_shell_state(initial, ShellAction.START)
        ready = reduce_shell_state(
            blocked,
            ShellAction.NONE,
            room_ready=True,
        )
        started = reduce_shell_state(ready, ShellAction.START)
        repeated = reduce_shell_state(started, ShellAction.START)

        self.assertTrue(initial.ready)
        self.assertFalse(initial.room_ready)
        self.assertIs(blocked, initial)
        self.assertTrue(ready.room_ready)
        self.assertEqual(initial.screen, ShellScreen.READY)
        self.assertFalse(started.ready)
        self.assertEqual(started.screen, ShellScreen.GAMEPLAY)
        self.assertIs(repeated, started)

    def test_pause_toggles_only_during_gameplay(self) -> None:
        initial = reduce_shell_state(
            ShellState(),
            ShellAction.NONE,
            room_ready=True,
        )
        playing = reduce_shell_state(initial, ShellAction.START)
        paused = reduce_shell_state(playing, ShellAction.TOGGLE_PAUSE)
        resumed = reduce_shell_state(paused, ShellAction.TOGGLE_PAUSE)

        self.assertEqual(paused.screen, ShellScreen.PAUSED)
        self.assertTrue(paused.paused)
        self.assertEqual(resumed.screen, ShellScreen.GAMEPLAY)
        self.assertEqual(
            reduce_shell_state(initial, ShellAction.TOGGLE_PAUSE),
            initial,
        )

    def test_restart_does_not_return_gameplay_to_ready_screen(self) -> None:
        ready = reduce_shell_state(
            ShellState(),
            ShellAction.NONE,
            room_ready=True,
        )
        playing = reduce_shell_state(ready, ShellAction.START)

        restarted = reduce_shell_state(playing, ShellAction.RESTART)

        self.assertEqual(restarted.screen, ShellScreen.GAMEPLAY)

    def test_event_mapping_handles_quit_keyboard_and_ignores_mouse(self) -> None:
        events = (
            (SimpleNamespace(type=_FakePygame.QUIT), ShellAction.QUIT),
            (
                SimpleNamespace(
                    type=_FakePygame.KEYDOWN,
                    key=_FakePygame.K_q,
                ),
                ShellAction.QUIT,
            ),
            (
                SimpleNamespace(
                    type=_FakePygame.KEYDOWN,
                    key=_FakePygame.K_ESCAPE,
                ),
                ShellAction.TOGGLE_PAUSE,
            ),
            (
                SimpleNamespace(
                    type=_FakePygame.KEYDOWN,
                    key=_FakePygame.K_p,
                ),
                ShellAction.TOGGLE_PAUSE,
            ),
            (
                SimpleNamespace(
                    type=_FakePygame.KEYDOWN,
                    key=_FakePygame.K_RETURN,
                ),
                ShellAction.START,
            ),
            (
                SimpleNamespace(
                    type=_FakePygame.KEYDOWN,
                    key=_FakePygame.K_r,
                ),
                ShellAction.RESTART,
            ),
            (
                SimpleNamespace(
                    type=_FakePygame.KEYDOWN,
                    key=_FakePygame.K_SPACE,
                ),
                ShellAction.TOGGLE_DOOR,
            ),
            (SimpleNamespace(type=99), ShellAction.NONE),
        )

        for event, expected in events:
            with self.subTest(event=event):
                self.assertEqual(
                    _event_to_action(event, _FakePygame),
                    expected,
                )

    def test_repeated_keydown_is_ignored_for_all_shell_actions(self) -> None:
        keys_and_actions = (
            (_FakePygame.K_q, ShellAction.QUIT),
            (_FakePygame.K_ESCAPE, ShellAction.TOGGLE_PAUSE),
            (_FakePygame.K_p, ShellAction.TOGGLE_PAUSE),
            (_FakePygame.K_RETURN, ShellAction.START),
            (_FakePygame.K_KP_ENTER, ShellAction.START),
            (_FakePygame.K_r, ShellAction.RESTART),
            (_FakePygame.K_SPACE, ShellAction.TOGGLE_DOOR),
        )

        for key, expected in keys_and_actions:
            with self.subTest(key=key):
                pressed = SimpleNamespace(
                    type=_FakePygame.KEYDOWN,
                    key=key,
                    repeat=False,
                )
                repeated = SimpleNamespace(
                    type=_FakePygame.KEYDOWN,
                    key=key,
                    repeat=True,
                )

                self.assertEqual(
                    _event_to_action(pressed, _FakePygame),
                    expected,
                )
                self.assertEqual(
                    _event_to_action(repeated, _FakePygame),
                    ShellAction.NONE,
                )

    def test_restart_is_allowed_only_for_terminal_sessions(self) -> None:
        self.assertFalse(
            should_restart(ShellAction.RESTART, GameSessionStatus.WAITING)
        )
        self.assertFalse(
            should_restart(ShellAction.RESTART, GameSessionStatus.PLAYING)
        )
        self.assertTrue(
            should_restart(ShellAction.RESTART, GameSessionStatus.WON)
        )
        self.assertTrue(
            should_restart(ShellAction.RESTART, GameSessionStatus.LOST)
        )
        self.assertFalse(
            should_restart(ShellAction.TOGGLE_PAUSE, GameSessionStatus.LOST)
        )

    def test_waiting_hides_cached_attention_until_new_gameplay_starts(
        self,
    ) -> None:
        inactive = inactive_attention_snapshot(
            confirmation_ms=250,
            calibration_status="PROFILE",
            profile_version=2,
            profile_mirror=True,
            left_threshold=0.45,
            right_threshold=0.51,
        )
        confirmed = replace(
            inactive,
            timestamp_ms=10,
            candidate_camera=CameraId.CAMERA_3,
            current_watched_camera=CameraId.CAMERA_3,
            hold_elapsed_ms=250,
            hold_progress=1.0,
            observable=True,
        )
        message = VisionWorkerMessage(
            VisionWorkerStatus.READY,
            snapshot=confirmed,
        )

        waiting = _attention_snapshot_for_render(
            message,
            session_status=GameSessionStatus.WAITING,
            inactive_snapshot=inactive,
        )
        playing = _attention_snapshot_for_render(
            message,
            session_status=GameSessionStatus.PLAYING,
            inactive_snapshot=inactive,
        )

        self.assertIs(waiting, inactive)
        self.assertIsNone(waiting.current_watched_camera)
        self.assertEqual(waiting.hold_elapsed_ms, 0)
        self.assertIs(playing, confirmed)

    def test_terminal_restart_reacquires_once_and_repeated_r_is_ignored(
        self,
    ) -> None:
        for terminal_status in (
            GameSessionStatus.WON,
            GameSessionStatus.LOST,
        ):
            with self.subTest(status=terminal_status):
                runtime = _RestartRuntime(terminal_status)
                source = _ReacquiringSource()

                accepted = _restart_if_allowed(
                    ShellAction.RESTART,
                    runtime,  # type: ignore[arg-type]
                    source,  # type: ignore[arg-type]
                )
                repeated = _restart_if_allowed(
                    ShellAction.RESTART,
                    runtime,  # type: ignore[arg-type]
                    source,  # type: ignore[arg-type]
                )

                self.assertTrue(accepted)
                self.assertFalse(repeated)
                self.assertEqual(runtime.reset_count, 1)
                self.assertEqual(source.reacquire_count, 1)

    def test_restart_can_be_locked_during_automatic_night_transition(self) -> None:
        runtime = _RestartRuntime(GameSessionStatus.WON)
        source = _ReacquiringSource()

        self.assertFalse(
            _restart_if_allowed(
                ShellAction.RESTART,
                runtime,  # type: ignore[arg-type]
                source,  # type: ignore[arg-type]
                allow_restart=False,
            )
        )
        self.assertEqual(runtime.reset_count, 0)
        self.assertEqual(source.reacquire_count, 0)

    def test_campaign_transition_covers_night_one_to_three(self) -> None:
        current = 1
        resolved: list[int] = []

        while True:
            next_night = _resolve_next_night_transition(
                current,
                victory_hold_remaining_ms=0,
                progress_save_failed=False,
            )
            if next_night is None:
                break
            resolved.append(next_night)
            current = next_night

        self.assertEqual(resolved, [2, 3])
        self.assertIsNone(
            _resolve_next_night_transition(
                3,
                victory_hold_remaining_ms=0,
                progress_save_failed=False,
            )
        )

    def test_failed_progress_save_blocks_automatic_transition(self) -> None:
        self.assertIsNone(
            _resolve_next_night_transition(
                1,
                victory_hold_remaining_ms=0,
                progress_save_failed=True,
            )
        )
        self.assertIsNone(
            _resolve_next_night_transition(
                1,
                victory_hold_remaining_ms=1,
                progress_save_failed=False,
            )
        )

    def test_nonterminal_r_does_not_request_reacquisition(self) -> None:
        for status in (
            GameSessionStatus.WAITING,
            GameSessionStatus.PLAYING,
        ):
            with self.subTest(status=status):
                runtime = _RestartRuntime(status)
                source = _ReacquiringSource()

                accepted = _restart_if_allowed(
                    ShellAction.RESTART,
                    runtime,  # type: ignore[arg-type]
                    source,  # type: ignore[arg-type]
                )

                self.assertFalse(accepted)
                self.assertEqual(runtime.reset_count, 0)
                self.assertEqual(source.reacquire_count, 0)

    def test_space_toggles_only_while_playing(self) -> None:
        for status, expected in (
            (GameSessionStatus.WAITING, False),
            (GameSessionStatus.PLAYING, True),
            (GameSessionStatus.WON, False),
            (GameSessionStatus.LOST, False),
        ):
            with self.subTest(status=status):
                runtime = _RestartRuntime(status)
                self.assertEqual(
                    _toggle_door_if_allowed(
                        ShellAction.TOGGLE_DOOR,
                        runtime,  # type: ignore[arg-type]
                        game_active=status is GameSessionStatus.PLAYING,
                    ),
                    expected,
                )
        runtime = _RestartRuntime(GameSessionStatus.PLAYING)
        self.assertFalse(
            _toggle_door_if_allowed(
                ShellAction.TOGGLE_PAUSE,
                runtime,  # type: ignore[arg-type]
                game_active=True,
            )
        )


class PygameStartupTests(unittest.TestCase):
    def test_window_caption_is_diegetic_for_all_camera_modes(self) -> None:
        standard = _window_caption(extended_cameras=False)
        extended = _window_caption(extended_cameras=True)

        self.assertEqual(standard, "NIGHT WATCH")
        self.assertEqual(extended, "NIGHT WATCH")
        for technical_label in (
            "Phase",
            "Prototype",
            "Extended",
            "Camera",
            "Webcam",
        ):
            self.assertNotIn(technical_label, standard)
            self.assertNotIn(technical_label, extended)

    def test_cli_defaults_match_phase_10_contract(self) -> None:
        args = _parse_args([])

        self.assertEqual((args.width, args.height), (1280, 720))
        self.assertEqual(args.fps, 60)
        self.assertEqual(args.camera_fps, 30)
        self.assertFalse(args.extended_cameras)
        self.assertFalse(args.vision_preview)
        self.assertEqual(
            args.vision_preview_window_name,
            "FNAF Vision - Computer View",
        )
        self.assertEqual(args.watch_confirmation_ms, 250)
        self.assertEqual(args.vision_stale_timeout_ms, 250)
        self.assertEqual(args.enemy_check_ms, 3000)
        self.assertEqual(args.enemy_move_probability, 0.35)
        self.assertIsNone(args.enemy_seed)
        self.assertEqual(args.second_enemy_activation_ms, 30_000)
        self.assertEqual(args.second_enemy_check_ms, 2500)
        self.assertEqual(args.second_enemy_move_probability, 0.45)
        self.assertEqual(args.night_duration_ms, 60_000)
        self.assertEqual(args.power_capacity, 100.0)
        self.assertEqual(args.passive_drain_per_second, 0.20)
        self.assertEqual(args.door_drain_per_second, 2.0)
        self.assertIsNone(args.mirror)

    def test_cli_vision_preview_supports_custom_window_name(self) -> None:
        args = _parse_args(
            [
                "--vision-preview",
                "--vision-preview-window-name",
                "  Demo Computer View  ",
            ]
        )

        self.assertTrue(args.vision_preview)
        self.assertEqual(
            args.vision_preview_window_name,
            "Demo Computer View",
        )

    def test_cli_rejects_empty_vision_preview_window_name(self) -> None:
        for value in ("", "   ", "\t", "preview\x00name"):
            with self.subTest(value=repr(value)):
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    _parse_args(
                        [
                            "--vision-preview-window-name",
                            value,
                        ]
                    )

    def test_startup_error_uses_phase_9_label(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.json"
            stderr = io.StringIO()

            with (
                contextlib.redirect_stderr(stderr),
                self.assertRaises(SystemExit),
            ):
                pygame_main(["--calibration-file", str(missing)])

        self.assertIn("NIGHT WATCH no pudo iniciar", stderr.getvalue())
        self.assertNotIn("Fase 7 no pudo iniciar", stderr.getvalue())

    def test_enemy_roster_enables_progressive_second_threat(self) -> None:
        args = _parse_args(
            [
                "--enemy-seed",
                "41",
                "--second-enemy-activation-ms",
                "20000",
            ]
        )

        roster = _build_enemy_roster(args)

        self.assertEqual(len(roster), 2)
        self.assertEqual(roster[0].definition.enemy_id, "watcher")
        self.assertEqual(roster[0].definition.activation_delay_ms, 0)
        self.assertEqual(roster[0].enemy_ai.config.seed, 41)
        self.assertEqual(roster[1].definition.enemy_id, "lurker")
        self.assertEqual(roster[1].definition.activation_delay_ms, 20_000)
        self.assertEqual(roster[1].enemy_ai.config.seed, 42)
        self.assertEqual(roster[0].enemy_ai.config.pattern, EnemyPattern.STANDARD)
        self.assertEqual(roster[1].enemy_ai.config.pattern, EnemyPattern.LURKER)
        self.assertEqual(
            roster[1].enemy_ai.config.unobserved_checks_required,
            2,
        )

    def test_runtime_rebuild_uses_the_selected_night_preset(self) -> None:
        args = _parse_args(["--vision-stale-timeout-ms", "300"])

        night_one = _build_game_runtime(args, night_number=1)
        night_two = _build_game_runtime(args, night_number=2)

        self.assertEqual(
            night_one.snapshot.session.night_duration_ms,
            60_000,
        )
        self.assertEqual(
            night_two.snapshot.session.night_duration_ms,
            60_000,
        )
        self.assertEqual(night_one.snapshot.power.capacity, 120.0)
        self.assertEqual(night_two.snapshot.power.capacity, 100.0)

    def test_cli_enemy_settings_support_reproducible_overrides(self) -> None:
        args = _parse_args(
            [
                "--enemy-check-ms",
                "1200",
                "--enemy-move-probability",
                "0.75",
                "--enemy-seed",
                "42",
            ]
        )

        config = _build_enemy_config(args)

        self.assertEqual(config.movement_check_interval_ms, 1200)
        self.assertEqual(config.movement_probability, 0.75)
        self.assertEqual(config.seed, 42)

    def test_cli_power_settings_support_finite_overrides(self) -> None:
        args = _parse_args(
            [
                "--power-capacity",
                "8",
                "--passive-drain-per-second",
                ".5",
                "--door-drain-per-second",
                "4",
            ]
        )

        config = _build_power_config(args)

        self.assertEqual(config.capacity, 8.0)
        self.assertEqual(config.passive_drain_per_second, 0.5)
        self.assertEqual(config.closed_door_drain_per_second, 4.0)

    def test_cli_rejects_invalid_enemy_timing_and_probability(self) -> None:
        invalid_arguments = (
            ["--enemy-check-ms", "0"],
            ["--vision-stale-timeout-ms", "0"],
            ["--night-duration-ms", "0"],
            ["--enemy-move-probability", "-0.1"],
            ["--enemy-move-probability", "1.1"],
            ["--enemy-move-probability", "nan"],
            ["--second-enemy-activation-ms", "0"],
            ["--second-enemy-check-ms", "0"],
            ["--second-enemy-move-probability", "-0.1"],
            ["--second-enemy-move-probability", "1.1"],
            ["--power-capacity", "0"],
            ["--power-capacity", "nan"],
            ["--power-capacity", "inf"],
            ["--passive-drain-per-second", "-0.1"],
            ["--passive-drain-per-second", "nan"],
            ["--door-drain-per-second", "-0.1"],
            ["--door-drain-per-second", "inf"],
        )

        for arguments in invalid_arguments:
            with self.subTest(arguments=arguments):
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    _parse_args(arguments)

    def test_cli_exposes_explicit_mirror_overrides(self) -> None:
        self.assertTrue(_parse_args(["--mirror"]).mirror)
        self.assertFalse(_parse_args(["--no-mirror"]).mirror)

    def test_missing_or_corrupt_profile_has_recalibration_instruction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.json"
            with self.assertRaisesRegex(
                PygameStartupError,
                r"python -m src\.main --recalibrate",
            ):
                _load_required_profile(missing)

            corrupt = Path(directory) / "corrupt.json"
            corrupt.write_text("{broken", encoding="utf-8")
            with self.assertRaisesRegex(
                PygameStartupError,
                r"python -m src\.main --recalibrate",
            ):
                _load_required_profile(corrupt)

    def test_missing_pygame_has_install_command(self) -> None:
        with patch(
            "src.pygame_main.importlib.util.find_spec",
            return_value=None,
        ):
            with self.assertRaisesRegex(
                PygameStartupError,
                r"pip install 'pygame>=2\.6'",
            ):
                _load_pygame()

    def test_broken_pygame_import_has_install_command(self) -> None:
        for error in (ImportError("broken"), OSError("missing dylib")):
            with self.subTest(error=error):
                with (
                    patch(
                        "src.pygame_main.importlib.util.find_spec",
                        return_value=object(),
                    ),
                    patch(
                        "src.pygame_main.importlib.import_module",
                        side_effect=error,
                    ),
                ):
                    with self.assertRaisesRegex(
                        PygameStartupError,
                        r"pip install 'pygame>=2\.6'",
                    ):
                        _load_pygame()

    def test_profile_mirror_drives_camera_capture_by_default(self) -> None:
        args = _parse_args([])

        for mirror in (True, False):
            with self.subTest(mirror=mirror):
                profile = build_calibration_profile(
                    _target_results(),
                    min_horizontal_separation=0.05,
                    mirror=mirror,
                )
                resolved = _resolve_profile_mirror(profile, None)
                camera_settings = _build_camera_settings(
                    args,
                    mirror=resolved,
                )

                self.assertIs(resolved, mirror)
                self.assertIs(camera_settings.mirror, mirror)

    def test_profile_mirror_is_propagated_into_pygame_gaze_tracker(self) -> None:
        args = _parse_args([])

        for mirror in (True, False):
            with self.subTest(mirror=mirror):
                profile = build_calibration_profile(
                    _target_results(),
                    min_horizontal_separation=0.05,
                    mirror=mirror,
                )
                config = _build_worker_config(
                    args,
                    profile,
                    mirror=mirror,
                )

                self.assertIs(config.camera.mirror, mirror)
                self.assertIs(config.face.input_mirrored, mirror)
                self.assertIs(config.gaze.input_mirrored, mirror)
                self.assertIs(config.profile_mirror, mirror)
                self.assertFalse(config.debug_preview)
                self.assertEqual(
                    config.debug_preview_window_name,
                    "FNAF Vision - Computer View",
                )

    def test_worker_config_receives_vision_preview_overrides(self) -> None:
        args = _parse_args(
            [
                "--vision-preview",
                "--vision-preview-window-name",
                "Recording View",
            ]
        )
        profile = build_calibration_profile(
            _target_results(),
            min_horizontal_separation=0.05,
            mirror=True,
        )

        config = _build_worker_config(args, profile, mirror=True)

        self.assertTrue(config.debug_preview)
        self.assertEqual(
            config.debug_preview_window_name,
            "Recording View",
        )

    def test_extended_cameras_require_vertical_ready_profile(self) -> None:
        args = _parse_args(["--extended-cameras"])
        profile = build_calibration_profile(
            _target_results(),
            min_horizontal_separation=0.05,
            mirror=True,
        )

        config = _build_worker_config(args, profile, mirror=True)

        self.assertTrue(args.extended_cameras)
        self.assertIsNotNone(config.camera_mapping_2d)
        assert config.camera_mapping_2d is not None
        self.assertTrue(config.camera_mapping_2d.vertical_thresholds.ready)

    def test_extended_cameras_reject_vertical_not_ready_profile(self) -> None:
        args = _parse_args(["--extended-cameras"])
        profile = build_calibration_profile(
            _target_results(up_y=0.48, center_y=0.50, down_y=0.52),
            min_horizontal_separation=0.05,
            mirror=True,
        )

        with self.assertRaisesRegex(PygameStartupError, "vertical"):
            _build_worker_config(args, profile, mirror=True)

    def test_mirror_override_mismatch_requires_recalibration(self) -> None:
        mirrored = build_calibration_profile(
            _target_results(),
            min_horizontal_separation=0.05,
            mirror=True,
        )
        unmirrored = replace(mirrored, mirror=False)

        self.assertTrue(_resolve_profile_mirror(mirrored, True))
        self.assertFalse(_resolve_profile_mirror(unmirrored, False))
        for profile, override in ((mirrored, False), (unmirrored, True)):
            with self.subTest(profile=profile.mirror, override=override):
                with self.assertRaisesRegex(
                    PygameStartupError,
                    r"mirror mismatch.*recalibrar",
                ):
                    _resolve_profile_mirror(profile, override)

    def test_matching_profile_convention_preserves_left_right_mapping(self) -> None:
        profile = build_calibration_profile(
            _target_results(),
            min_horizontal_separation=0.05,
            mirror=False,
        )
        args = _parse_args([])
        mirror = _resolve_profile_mirror(profile, args.mirror)
        camera_settings = _build_camera_settings(args, mirror=mirror)

        left = map_gaze_to_camera(
            _face(),
            replace(
                _gaze(0.3),
                direction=GazeDirection.LEFT,
            ),
            min_confidence=0.5,
        )
        right = map_gaze_to_camera(
            _face(),
            replace(
                _gaze(0.7),
                direction=GazeDirection.RIGHT,
            ),
            min_confidence=0.5,
        )

        self.assertFalse(camera_settings.mirror)
        self.assertEqual(left.candidate_camera, CameraId.CAMERA_1)
        self.assertEqual(right.candidate_camera, CameraId.CAMERA_3)

    def test_renderer_and_entrypoint_do_not_import_cv_dependencies(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        paths = (
            project_root / "src" / "ui" / "pygame_renderer.py",
            project_root / "src" / "pygame_main.py",
        )

        for path in paths:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            modules = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules.append(node.module)

            with self.subTest(path=path.name):
                self.assertNotIn("cv2", modules)
                self.assertNotIn("mediapipe", modules)
                if path.name == "pygame_renderer.py":
                    self.assertFalse(
                        any(module.startswith("src.vision") for module in modules),
                        modules,
                    )

    def test_dummy_sdl_renderer_smoke(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        environment = {
            **os.environ,
            "SDL_VIDEODRIVER": "dummy",
            "SDL_AUDIODRIVER": "dummy",
        }
        result = subprocess.run(
            [
                sys.executable,
                str(project_root / "scripts" / "pygame_renderer_smoke.py"),
            ],
            cwd=project_root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("renderer smoke ok", result.stdout)
        self.assertNotIn("implemented in both", result.stderr)


if __name__ == "__main__":
    unittest.main()
