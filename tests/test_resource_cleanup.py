from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from src.config.settings import CameraSettings
from src.main import main as opencv_main
from src.pygame_main import _parse_args, _run_shell
from src.vision.camera_capture import CameraCapture


class _ClosedCapture:
    def __init__(self) -> None:
        self.release_count = 0

    def set(self, *_: object) -> bool:
        return True

    def isOpened(self) -> bool:
        return False

    def release(self) -> None:
        self.release_count += 1


class _PygameLifecycle:
    def __init__(self, *, init_error: Exception | None = None) -> None:
        self.init_error = init_error
        self.init_count = 0
        self.quit_count = 0

    def init(self) -> None:
        self.init_count += 1
        if self.init_error is not None:
            raise self.init_error

    def quit(self) -> None:
        self.quit_count += 1


class _AttentionSource:
    def __init__(self, *, close_error: Exception | None = None) -> None:
        self.close_error = close_error
        self.start_count = 0
        self.close_count = 0

    def start(self) -> None:
        self.start_count += 1

    def poll_latest(self) -> object:
        raise AssertionError("poll_latest should not be called")

    def request_observation_reacquisition(self) -> None:
        raise AssertionError("reacquisition should not be called")

    def close(self) -> None:
        self.close_count += 1
        if self.close_error is not None:
            raise self.close_error


class ResourceCleanupTests(unittest.TestCase):
    def test_camera_capture_releases_failed_video_capture(self) -> None:
        capture = _ClosedCapture()

        with patch(
            "src.vision.camera_capture.cv2.VideoCapture",
            return_value=capture,
        ):
            with self.assertRaisesRegex(RuntimeError, "No se pudo abrir"):
                CameraCapture(CameraSettings())

        self.assertEqual(capture.release_count, 1)

    def test_pygame_quits_when_init_partially_fails(self) -> None:
        pygame_api = _PygameLifecycle(init_error=RuntimeError("init failed"))
        attention_source = _AttentionSource()

        with self.assertRaisesRegex(RuntimeError, "init failed"):
            _run_shell(
                _parse_args([]),
                object(),  # type: ignore[arg-type]
                pygame_api,  # type: ignore[arg-type]
                attention_source=attention_source,  # type: ignore[arg-type]
            )

        self.assertEqual(pygame_api.init_count, 1)
        self.assertEqual(pygame_api.quit_count, 1)
        self.assertEqual(attention_source.start_count, 0)
        self.assertEqual(attention_source.close_count, 1)

    def test_pygame_quits_when_initialized_shell_fails(self) -> None:
        pygame_api = _PygameLifecycle()
        attention_source = _AttentionSource()

        with patch(
            "src.pygame_main._run_initialized_shell",
            side_effect=RuntimeError("shell failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "shell failed"):
                _run_shell(
                    _parse_args([]),
                    object(),  # type: ignore[arg-type]
                    pygame_api,  # type: ignore[arg-type]
                    attention_source=attention_source,  # type: ignore[arg-type]
                )

        self.assertEqual(pygame_api.init_count, 1)
        self.assertEqual(pygame_api.quit_count, 1)
        self.assertEqual(attention_source.start_count, 1)
        self.assertEqual(attention_source.close_count, 1)

    def test_pygame_quits_even_when_source_close_fails(self) -> None:
        pygame_api = _PygameLifecycle()
        attention_source = _AttentionSource(
            close_error=RuntimeError("close failed")
        )

        with patch("src.pygame_main._run_initialized_shell", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "close failed"):
                _run_shell(
                    _parse_args([]),
                    object(),  # type: ignore[arg-type]
                    pygame_api,  # type: ignore[arg-type]
                    attention_source=attention_source,  # type: ignore[arg-type]
                )

        self.assertEqual(attention_source.close_count, 1)
        self.assertEqual(pygame_api.quit_count, 1)

    def test_cleanup_failure_does_not_mask_render_error(self) -> None:
        pygame_api = _PygameLifecycle()
        attention_source = _AttentionSource(
            close_error=RuntimeError("close failed")
        )

        with patch(
            "src.pygame_main._run_initialized_shell",
            side_effect=RuntimeError("render failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "render failed") as raised:
                _run_shell(
                    _parse_args([]),
                    object(),  # type: ignore[arg-type]
                    pygame_api,  # type: ignore[arg-type]
                    attention_source=attention_source,  # type: ignore[arg-type]
                )

        self.assertTrue(
            any("close failed" in note for note in raised.exception.__notes__)
        )
        self.assertEqual(pygame_api.quit_count, 1)

    def test_restart_keeps_worker_alive_and_closes_it_once_on_exit(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [
                sys.executable,
                str(
                    project_root
                    / "scripts"
                    / "pygame_restart_lifecycle_smoke.py"
                ),
            ],
            cwd=project_root,
            env={
                **os.environ,
                "SDL_VIDEODRIVER": "dummy",
                "SDL_AUDIODRIVER": "dummy",
            },
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("restart lifecycle smoke ok", result.stdout)
        self.assertNotIn("implemented in both", result.stderr)

    def test_opencv_windows_are_destroyed_after_exception(self) -> None:
        with (
            patch(
                "src.main.run_phase_4_debug",
                side_effect=RuntimeError("debug failed"),
            ),
            patch("src.main.cv2.destroyAllWindows") as destroy_windows,
        ):
            with self.assertRaisesRegex(RuntimeError, "debug failed"):
                opencv_main([])

        destroy_windows.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
