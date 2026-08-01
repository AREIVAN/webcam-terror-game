from __future__ import annotations

import ast
from collections import deque
import multiprocessing
import os
import pickle
import queue
import subprocess
import sys
import time
import unittest
from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

from src.application.attention_state import (
    PlayerAttentionSnapshot,
    VisionWorkerMessage,
    VisionWorkerStatus,
    inactive_attention_snapshot,
)
from src.application.enemy_runtime import EnemyRuntime
from src.application.game_runtime import GameRuntime
from src.config.settings import (
    CameraSettings,
    CameraWatchSettings,
    FaceTrackerSettings,
    GazeTrackerSettings,
)
from src.game.camera_observation import CameraId
from src.game.enemy_ai import EnemyAI, EnemyAIConfig
from src.game.game_session import (
    GameSession,
    GameSessionConfig,
    GameSessionStatus,
)
from src.integration.gaze_camera_mapper import build_camera_grid_2d_config
from src.integration.vision_worker import (
    _OpenCvDebugPreview,
    VisionWorkerClient,
    VisionWorkerClientState,
    VisionWorkerConfig,
    _put_latest_snapshot,
    _run_vision_loop,
    _send_control,
)
from src.vision.calibration import (
    CalibrationProfile,
    CalibrationTarget,
    TargetCalibration,
    build_calibration_profile,
)


def synthetic_ready_worker(
    config: VisionWorkerConfig,
    snapshot_queue: Any,
    control_send: Any,
    stop_event: Any,
) -> None:
    snapshot = replace(
        _snapshot(),
        candidate_camera=CameraId.CAMERA_2,
        observable=True,
        face_detected=True,
        eyes_open=True,
        gaze_direction="CENTER",
        gaze_x=0.5,
        confidence=0.9,
        vision_fps=30.0,
    )
    _put_latest_snapshot(snapshot_queue, snapshot)
    _send_control(
        control_send,
        VisionWorkerMessage(VisionWorkerStatus.READY),
    )
    stop_event.wait(5.0)


def synthetic_error_worker(
    config: VisionWorkerConfig,
    snapshot_queue: Any,
    control_send: Any,
    stop_event: Any,
) -> None:
    _put_latest_snapshot(snapshot_queue, _snapshot())
    raise RuntimeError("synthetic vision failure")


def synthetic_crash_worker(
    config: VisionWorkerConfig,
    snapshot_queue: Any,
    control_send: Any,
    stop_event: Any,
) -> None:
    os._exit(7)


def synthetic_crash_on_stop_worker(
    config: VisionWorkerConfig,
    snapshot_queue: Any,
    control_send: Any,
    stop_event: Any,
) -> None:
    _send_control(
        control_send,
        VisionWorkerMessage(VisionWorkerStatus.READY),
    )
    stop_event.wait(5.0)
    os._exit(9)


def synthetic_stopped_worker(
    config: VisionWorkerConfig,
    snapshot_queue: Any,
    control_send: Any,
    stop_event: Any,
) -> None:
    return


def synthetic_burst_worker(
    config: VisionWorkerConfig,
    snapshot_queue: Any,
    control_send: Any,
    stop_event: Any,
) -> None:
    for timestamp_ms in range(50):
        _put_latest_snapshot(
            snapshot_queue,
            replace(
                _snapshot(),
                timestamp_ms=timestamp_ms,
            ),
        )
    _send_control(
        control_send,
        VisionWorkerMessage(VisionWorkerStatus.READY),
    )
    stop_event.wait(5.0)


def synthetic_sigterm_resistant_worker(
    config: VisionWorkerConfig,
    snapshot_queue: Any,
    control_send: Any,
    stop_event: Any,
) -> None:
    import signal

    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    _send_control(
        control_send,
        VisionWorkerMessage(VisionWorkerStatus.READY),
    )
    while True:
        time.sleep(0.05)


def synthetic_silent_ready_worker(
    config: VisionWorkerConfig,
    snapshot_queue: Any,
    control_send: Any,
    stop_event: Any,
) -> None:
    _send_control(
        control_send,
        VisionWorkerMessage(VisionWorkerStatus.READY),
    )
    stop_event.wait(5.0)


def synthetic_30_fps_worker(
    config: VisionWorkerConfig,
    snapshot_queue: Any,
    control_send: Any,
    stop_event: Any,
) -> None:
    ready_sent = False
    sequence = 0
    while not stop_event.is_set():
        _put_latest_snapshot(
            snapshot_queue,
            replace(_snapshot(), timestamp_ms=sequence * 33),
        )
        if not ready_sent:
            _send_control(
                control_send,
                VisionWorkerMessage(VisionWorkerStatus.READY),
            )
            ready_sent = True
        sequence += 1
        stop_event.wait(1.0 / 30.0)


class _Unpickleable:
    def __reduce__(self) -> object:
        raise pickle.PicklingError("synthetic start pickling failure")


def _snapshot() -> PlayerAttentionSnapshot:
    return inactive_attention_snapshot(
        confirmation_ms=250,
        calibration_status="PROFILE",
        profile_version=2,
        profile_mirror=True,
        left_threshold=0.45,
        right_threshold=0.51,
    )


def _config() -> VisionWorkerConfig:
    return VisionWorkerConfig(
        camera=CameraSettings(mirror=True),
        face=FaceTrackerSettings(input_mirrored=True),
        gaze=GazeTrackerSettings(input_mirrored=True),
        watch=CameraWatchSettings(confirmation_ms=250),
        calibration_status="PROFILE",
        profile_version=2,
        profile_mirror=True,
        auto_download_model=False,
    )


def _ready_calibration_profile() -> CalibrationProfile:
    def target(
        calibration_target: CalibrationTarget,
        gaze_x: float,
        gaze_y: float,
    ) -> TargetCalibration:
        return TargetCalibration(
            target=calibration_target,
            sample_count=20,
            gaze_x_mean=gaze_x,
            gaze_x_stddev=0.01,
            gaze_y_mean=gaze_y,
            gaze_y_stddev=0.01,
            head_yaw_mean=0.0,
            head_pitch_mean=0.0,
        )

    return build_calibration_profile(
        {
            CalibrationTarget.CENTER: target(
                CalibrationTarget.CENTER,
                0.50,
                0.50,
            ),
            CalibrationTarget.LEFT: target(
                CalibrationTarget.LEFT,
                0.30,
                0.50,
            ),
            CalibrationTarget.RIGHT: target(
                CalibrationTarget.RIGHT,
                0.70,
                0.50,
            ),
            CalibrationTarget.UP: target(
                CalibrationTarget.UP,
                0.50,
                0.30,
            ),
            CalibrationTarget.DOWN: target(
                CalibrationTarget.DOWN,
                0.50,
                0.70,
            ),
        },
        min_horizontal_separation=0.05,
    )


class _PreviewCv2:
    WND_PROP_VISIBLE = 4

    def __init__(
        self,
        *,
        keys: tuple[int, ...] = (-1,),
        visible: tuple[float, ...] = (1.0,),
        destroy_error: Exception | None = None,
    ) -> None:
        self.keys = deque(keys)
        self.visible = deque(visible)
        self.destroy_error = destroy_error
        self.imshow_calls: list[tuple[str, object]] = []
        self.wait_delays: list[int] = []
        self.property_calls: list[tuple[str, int]] = []
        self.destroyed: list[str] = []

    def imshow(self, name: str, frame: object) -> None:
        self.imshow_calls.append((name, frame))

    def waitKey(self, delay: int) -> int:
        self.wait_delays.append(delay)
        return self.keys.popleft() if self.keys else -1

    def getWindowProperty(self, name: str, property_id: int) -> float:
        self.property_calls.append((name, property_id))
        return self.visible.popleft() if self.visible else 1.0

    def destroyWindow(self, name: str) -> None:
        self.destroyed.append(name)
        if self.destroy_error is not None:
            raise self.destroy_error


class _LoopStopEvent:
    def __init__(self) -> None:
        self.stopped = False

    def is_set(self) -> bool:
        return self.stopped

    def set(self) -> None:
        self.stopped = True


class _LoopSnapshotQueue:
    def __init__(self) -> None:
        self.items: list[PlayerAttentionSnapshot] = []

    def put_nowait(self, snapshot: PlayerAttentionSnapshot) -> None:
        self.items.append(snapshot)


class _LoopControl:
    def __init__(self) -> None:
        self.messages: list[VisionWorkerMessage] = []

    def send(self, message: VisionWorkerMessage) -> None:
        self.messages.append(message)


class _LoopResource:
    instances: list["_LoopResource"] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs
        self.enter_count = 0
        self.exit_count = 0
        type(self).instances.append(self)

    def __enter__(self) -> "_LoopResource":
        self.enter_count += 1
        return self

    def __exit__(
        self,
        exception_type: object,
        exception: object,
        traceback: object,
    ) -> None:
        self.exit_count += 1


class _LoopFaceTracker(_LoopResource):
    instances: list["_LoopFaceTracker"] = []


class _LoopCameraCapture(_LoopResource):
    instances: list["_LoopCameraCapture"] = []


class _LoopGazeTracker:
    def __init__(self, settings: object) -> None:
        self.settings = settings


class _LoopWatchResolver:
    def __init__(self, *, confirmation_ms: int) -> None:
        self.confirmation_ms = confirmation_ms


def _fake_module(name: str, **members: object) -> ModuleType:
    module = ModuleType(name)
    for member_name, value in members.items():
        setattr(module, member_name, value)
    return module


def _preview_cv2_module(api: _PreviewCv2) -> ModuleType:
    return _fake_module(
        "cv2",
        WND_PROP_VISIBLE=api.WND_PROP_VISIBLE,
        imshow=api.imshow,
        waitKey=api.waitKey,
        getWindowProperty=api.getWindowProperty,
        destroyWindow=api.destroyWindow,
    )


class AttentionSnapshotIpcTests(unittest.TestCase):
    def test_snapshot_is_immutable_pickleable_and_contains_no_native_payload(
        self,
    ) -> None:
        snapshot = replace(
            _snapshot(),
            candidate_camera=CameraId.CAMERA_1,
            gaze_x=0.3,
            gaze_y=0.7,
            confidence=0.8,
        )

        restored = pickle.loads(pickle.dumps(snapshot))

        self.assertEqual(restored, snapshot)
        with self.assertRaises(FrozenInstanceError):
            snapshot.gaze_x = 0.7  # type: ignore[misc]
        self.assertFalse(hasattr(snapshot, "frame"))
        self.assertFalse(hasattr(snapshot, "landmarks"))
        self.assertFalse(hasattr(snapshot, "tracker"))
        self.assertEqual(restored.gaze_y, 0.7)
        for value in snapshot.__getstate__():
            self.assertNotIn(
                type(value).__module__.split(".", 1)[0],
                {"cv2", "mediapipe", "pygame"},
            )

    def test_real_multiprocessing_queue_keeps_latest_snapshot_only(self) -> None:
        context = multiprocessing.get_context("spawn")
        snapshots = context.Queue(maxsize=1)
        try:
            for timestamp_ms in range(3):
                _put_latest_snapshot(
                    snapshots,
                    replace(_snapshot(), timestamp_ms=timestamp_ms),
                )

            latest = snapshots.get(timeout=1.0)

            self.assertEqual(latest.timestamp_ms, 2)
            with self.assertRaises(queue.Empty):
                snapshots.get(timeout=0.05)
        finally:
            snapshots.close()
            snapshots.cancel_join_thread()

    def test_worker_config_rejects_mirror_mismatch_before_start(self) -> None:
        with self.assertRaisesRegex(ValueError, "gaze tracker mirror"):
            replace(
                _config(),
                gaze=GazeTrackerSettings(input_mirrored=False),
            )

    def test_worker_config_mapping_2d_is_optional_and_pickleable(self) -> None:
        profile = _ready_calibration_profile()
        mapping = build_camera_grid_2d_config(profile)
        config = replace(_config(), camera_mapping_2d=mapping)

        restored = pickle.loads(pickle.dumps(config))

        self.assertIsNone(_config().camera_mapping_2d)
        self.assertEqual(restored.camera_mapping_2d, mapping)
        with self.assertRaises(TypeError):
            replace(
                _config(),
                camera_mapping_2d=object(),  # type: ignore[arg-type]
            )

    def test_snapshot_old_constructor_shape_defaults_gaze_y_to_none(
        self,
    ) -> None:
        snapshot = _snapshot()
        old_fields = {
            field.name: getattr(snapshot, field.name)
            for field in fields(PlayerAttentionSnapshot)
            if field.name != "gaze_y"
        }

        compatible = PlayerAttentionSnapshot(**old_fields)

        self.assertIsNone(compatible.gaze_y)


class VisionWorkerDebugPreviewTests(unittest.TestCase):
    def setUp(self) -> None:
        _LoopFaceTracker.instances.clear()
        _LoopCameraCapture.instances.clear()

    def test_config_defaults_and_preview_validation(self) -> None:
        config = _config()

        self.assertFalse(config.debug_preview)
        self.assertEqual(
            config.debug_preview_window_name,
            "FNAF Vision - Computer View",
        )
        self.assertTrue(replace(config, debug_preview=True).debug_preview)

        for invalid in (1, None, "true"):
            with self.subTest(debug_preview=invalid):
                with self.assertRaises(TypeError):
                    replace(
                        config,
                        debug_preview=invalid,  # type: ignore[arg-type]
                    )
        for invalid in ("", "   ", "bad\x00name", 123):
            with self.subTest(window_name=invalid):
                with self.assertRaises((TypeError, ValueError)):
                    replace(
                        config,
                        debug_preview_window_name=invalid,  # type: ignore[arg-type]
                    )

    def test_preview_draws_update_with_worker_thresholds_and_q_disables(
        self,
    ) -> None:
        cv2_api = _PreviewCv2(keys=(ord("q"),))
        overlay_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
        overlay_frame = object()

        def draw_overlay(
            *args: object,
            **kwargs: object,
        ) -> object:
            overlay_calls.append((args, kwargs))
            return overlay_frame

        config = replace(_config(), debug_preview=True)
        frame = object()
        face_state = object()
        gaze_state = object()
        camera_observation = object()
        update = SimpleNamespace(
            frame=frame,
            face_state=face_state,
            gaze_state=gaze_state,
            camera_observation=camera_observation,
        )
        preview = _OpenCvDebugPreview(
            cv2_api,
            draw_overlay,
            window_name=config.debug_preview_window_name,
        )

        preview.show(update, fps=29.5, config=config)
        preview.show(update, fps=30.0, config=config)

        self.assertFalse(preview.active)
        self.assertEqual(len(overlay_calls), 1)
        args, kwargs = overlay_calls[0]
        self.assertEqual(args, (frame, face_state, gaze_state))
        self.assertEqual(kwargs["fps"], 29.5)
        self.assertIs(kwargs["settings"], config.face)
        self.assertEqual(kwargs["calibration_status"], "PROFILE")
        self.assertEqual(kwargs["gaze_thresholds"], (0.42, 0.58))
        self.assertIs(
            kwargs["camera_observation"],
            camera_observation,
        )
        self.assertEqual(
            cv2_api.imshow_calls,
            [(config.debug_preview_window_name, overlay_frame)],
        )
        self.assertEqual(cv2_api.wait_delays, [1])
        self.assertEqual(
            cv2_api.destroyed,
            [config.debug_preview_window_name],
        )

    def test_closed_window_disables_preview_without_signaling_worker_stop(
        self,
    ) -> None:
        cv2_api = _PreviewCv2(keys=(-1,), visible=(0.0,))
        stop_event = _LoopStopEvent()
        preview = _OpenCvDebugPreview(
            cv2_api,
            lambda *args, **kwargs: object(),
            window_name="Preview",
        )
        update = SimpleNamespace(
            frame=object(),
            face_state=object(),
            gaze_state=object(),
            camera_observation=object(),
        )

        preview.show(update, fps=30.0, config=_config())

        self.assertFalse(preview.active)
        self.assertFalse(stop_event.is_set())
        self.assertEqual(cv2_api.property_calls, [("Preview", 4)])
        self.assertEqual(cv2_api.destroyed, ["Preview"])

    def test_escape_disables_preview(self) -> None:
        cv2_api = _PreviewCv2(keys=(27,))
        preview = _OpenCvDebugPreview(
            cv2_api,
            lambda *args, **kwargs: object(),
            window_name="Preview",
        )
        update = SimpleNamespace(
            frame=object(),
            face_state=object(),
            gaze_state=object(),
            camera_observation=object(),
        )

        preview.show(update, fps=30.0, config=_config())

        self.assertFalse(preview.active)
        self.assertEqual(cv2_api.destroyed, ["Preview"])

    def test_disabled_preview_does_not_load_or_call_preview_factory(self) -> None:
        stop_event = _LoopStopEvent()
        queue_output = _LoopSnapshotQueue()
        control = _LoopControl()
        service_type = self._service_type(stop_event, update_count=1)

        with (
            patch.dict(
                sys.modules,
                self._loop_modules(service_type),
            ),
            patch(
                "src.integration.vision_worker._create_debug_preview"
            ) as create_preview,
        ):
            _run_vision_loop(
                _config(),
                queue_output,
                control,
                stop_event,
            )

        create_preview.assert_not_called()
        self.assertEqual(len(queue_output.items), 1)
        self.assertEqual(
            [message.status for message in control.messages],
            [VisionWorkerStatus.READY],
        )

    def test_q_closes_only_preview_and_loop_keeps_publishing_snapshots(
        self,
    ) -> None:
        stop_event = _LoopStopEvent()
        queue_output = _LoopSnapshotQueue()
        control = _LoopControl()
        service_type = self._service_type(stop_event, update_count=2)
        cv2_api = _PreviewCv2(keys=(ord("q"),))
        overlay_calls: list[object] = []

        def draw_overlay(
            frame: object,
            face_state: object,
            gaze_state: object,
            **kwargs: object,
        ) -> object:
            overlay_calls.append(
                (
                    frame,
                    face_state,
                    gaze_state,
                    kwargs,
                )
            )
            return object()

        modules = self._loop_modules(
            service_type,
            cv2_api=cv2_api,
            draw_overlay=draw_overlay,
        )
        with patch.dict(sys.modules, modules):
            _run_vision_loop(
                replace(_config(), debug_preview=True),
                queue_output,
                control,
                stop_event,
            )

        self.assertEqual(service_type.calls, 2)
        self.assertEqual(len(queue_output.items), 2)
        self.assertEqual(len(overlay_calls), 1)
        self.assertEqual(len(cv2_api.imshow_calls), 1)
        self.assertEqual(
            cv2_api.destroyed,
            ["FNAF Vision - Computer View"],
        )
        self.assertEqual(len(_LoopCameraCapture.instances), 1)
        self.assertEqual(_LoopCameraCapture.instances[0].enter_count, 1)
        self.assertEqual(_LoopCameraCapture.instances[0].exit_count, 1)
        self.assertEqual(
            [message.status for message in control.messages],
            [VisionWorkerStatus.READY],
        )
        for snapshot in queue_output.items:
            self.assertIsInstance(snapshot, PlayerAttentionSnapshot)
            self.assertFalse(hasattr(snapshot, "frame"))
            self.assertFalse(hasattr(snapshot, "face_state"))

    def test_worker_passes_grid_mapping_and_gaze_y_stays_snapshot_only(
        self,
    ) -> None:
        stop_event = _LoopStopEvent()
        queue_output = _LoopSnapshotQueue()
        control = _LoopControl()
        service_type = self._service_type(
            stop_event,
            update_count=1,
            gaze_y=0.70,
        )
        mapping = build_camera_grid_2d_config(
            _ready_calibration_profile()
        )

        with patch.dict(
            sys.modules,
            self._loop_modules(service_type),
        ):
            _run_vision_loop(
                replace(_config(), camera_mapping_2d=mapping),
                queue_output,
                control,
                stop_event,
            )

        self.assertEqual(len(service_type.instances), 1)
        self.assertIs(
            service_type.instances[0].kwargs["camera_mapping_2d"],
            mapping,
        )
        self.assertEqual(queue_output.items[0].gaze_y, 0.70)
        self.assertFalse(hasattr(queue_output.items[0], "frame"))

    def test_preview_cleanup_failure_does_not_hide_primary_loop_error(
        self,
    ) -> None:
        stop_event = _LoopStopEvent()
        queue_output = _LoopSnapshotQueue()
        control = _LoopControl()

        class FailingService:
            def __init__(self, *args: object, **kwargs: object) -> None:
                pass

            def update(self, timestamp_ms: int) -> object:
                raise RuntimeError("primary processing failure")

        cv2_api = _PreviewCv2(
            destroy_error=RuntimeError("destroy failed"),
        )
        modules = self._loop_modules(
            FailingService,
            cv2_api=cv2_api,
            draw_overlay=lambda *args, **kwargs: object(),
        )

        with (
            patch.dict(sys.modules, modules),
            self.assertRaisesRegex(
                RuntimeError,
                "primary processing failure",
            ),
        ):
            _run_vision_loop(
                replace(_config(), debug_preview=True),
                queue_output,
                control,
                stop_event,
            )

        self.assertEqual(
            cv2_api.destroyed,
            ["FNAF Vision - Computer View"],
        )
        self.assertEqual(_LoopFaceTracker.instances[0].exit_count, 1)
        self.assertEqual(_LoopCameraCapture.instances[0].exit_count, 1)
        self.assertEqual(queue_output.items, [])

    @staticmethod
    def _service_type(
        stop_event: _LoopStopEvent,
        *,
        update_count: int,
        gaze_y: float | None = None,
    ) -> type:
        class FakePlayerAttentionService:
            calls = 0
            instances: list["FakePlayerAttentionService"] = []

            def __init__(self, *args: object, **kwargs: object) -> None:
                self.args = args
                self.kwargs = kwargs
                type(self).instances.append(self)

            def update(self, timestamp_ms: int) -> object:
                type(self).calls += 1
                frame = object()
                update = SimpleNamespace(
                    snapshot=replace(
                        _snapshot(),
                        timestamp_ms=timestamp_ms,
                        gaze_y=gaze_y,
                    ),
                    frame=frame,
                    face_state=object(),
                    gaze_state=object(),
                    camera_observation=object(),
                )
                if type(self).calls >= update_count:
                    stop_event.set()
                return update

        return FakePlayerAttentionService

    @staticmethod
    def _loop_modules(
        service_type: type,
        *,
        cv2_api: _PreviewCv2 | None = None,
        draw_overlay: object | None = None,
    ) -> dict[str, ModuleType]:
        modules = {
            "src.application.player_attention": _fake_module(
                "src.application.player_attention",
                PlayerAttentionService=service_type,
            ),
            "src.game.camera_observation": _fake_module(
                "src.game.camera_observation",
                CameraWatchResolver=_LoopWatchResolver,
            ),
            "src.vision.camera_capture": _fake_module(
                "src.vision.camera_capture",
                CameraCapture=_LoopCameraCapture,
            ),
            "src.vision.face_tracker": _fake_module(
                "src.vision.face_tracker",
                MediaPipeFaceTracker=_LoopFaceTracker,
            ),
            "src.vision.gaze_tracker": _fake_module(
                "src.vision.gaze_tracker",
                GazeTracker=_LoopGazeTracker,
            ),
        }
        if cv2_api is not None:
            modules["cv2"] = _preview_cv2_module(cv2_api)
            modules["src.ui.debug_overlay"] = _fake_module(
                "src.ui.debug_overlay",
                draw_debug_overlay=draw_overlay,
            )
        return modules


class VisionWorkerFreshnessTests(unittest.TestCase):
    def test_freshness_configuration_and_parent_clock_are_strict(self) -> None:
        with self.assertRaisesRegex(ValueError, "freshness_timeout_ms"):
            VisionWorkerClient(_config(), freshness_timeout_ms=0)

        clock = _ManualClock(100)
        client = VisionWorkerClient(
            _config(),
            context=_FakeContext(),
            clock_ms=clock,
        )
        client.start()
        try:
            client.poll_latest()
            clock.now_ms = 99
            with self.assertRaisesRegex(ValueError, "monotonic"):
                client.poll_latest()
        finally:
            client.close()

    def test_stale_timeout_boundary_and_confirmed_camera_removal(self) -> None:
        clock = _ManualClock(0)
        context = _FakeContext()
        client = VisionWorkerClient(
            _config(),
            context=context,
            clock_ms=clock,
            freshness_timeout_ms=250,
        )
        client.start()
        context.output_queue.items.append(
            replace(
                _snapshot(),
                timestamp_ms=1000,
                candidate_camera=CameraId.CAMERA_1,
                current_watched_camera=CameraId.CAMERA_1,
                hold_elapsed_ms=250,
                hold_progress=1.0,
                observable=True,
            )
        )
        try:
            ready = client.poll_latest()
            clock.now_ms = 249
            before_timeout = client.poll_latest()
            clock.now_ms = 250
            stale = client.poll_latest()

            self.assertEqual(ready.status, VisionWorkerStatus.READY)
            self.assertEqual(
                ready.snapshot.current_watched_camera if ready.snapshot else None,
                CameraId.CAMERA_1,
            )
            self.assertEqual(before_timeout.status, VisionWorkerStatus.READY)
            self.assertEqual(stale.status, VisionWorkerStatus.STALE)
            self.assertIsNone(stale.snapshot)
        finally:
            client.close()

    def test_duplicate_timestamp_is_not_fresh_evidence(self) -> None:
        clock = _ManualClock(0)
        context = _FakeContext()
        client = VisionWorkerClient(
            _config(),
            context=context,
            clock_ms=clock,
            freshness_timeout_ms=250,
        )
        client.start()
        duplicate = replace(_snapshot(), timestamp_ms=1000)
        context.output_queue.items.append(duplicate)
        try:
            client.poll_latest()
            for parent_ms in (50, 100, 200, 249):
                clock.now_ms = parent_ms
                context.output_queue.items.append(duplicate)
                self.assertEqual(
                    client.poll_latest().status,
                    VisionWorkerStatus.READY,
                )

            clock.now_ms = 250
            context.output_queue.items.append(duplicate)
            self.assertEqual(
                client.poll_latest().status,
                VisionWorkerStatus.STALE,
            )
        finally:
            client.close()

    def test_fresh_recovery_restarts_observation_confirmation(self) -> None:
        clock = _ManualClock(0)
        context = _FakeContext()
        client = VisionWorkerClient(
            _config(),
            context=context,
            clock_ms=clock,
            freshness_timeout_ms=250,
        )
        client.start()
        old_confirmed = replace(
            _snapshot(),
            timestamp_ms=1000,
            candidate_camera=CameraId.CAMERA_1,
            current_watched_camera=CameraId.CAMERA_1,
            hold_elapsed_ms=900,
            hold_progress=1.0,
            observable=True,
        )
        context.output_queue.items.append(old_confirmed)
        try:
            client.poll_latest()
            clock.now_ms = 250
            self.assertEqual(
                client.poll_latest().status,
                VisionWorkerStatus.STALE,
            )

            clock.now_ms = 251
            context.output_queue.items.append(
                replace(old_confirmed, timestamp_ms=2000)
            )
            recovered = client.poll_latest()

            self.assertEqual(recovered.status, VisionWorkerStatus.READY)
            self.assertIsNotNone(recovered.snapshot)
            assert recovered.snapshot is not None
            self.assertEqual(
                recovered.snapshot.candidate_camera,
                CameraId.CAMERA_1,
            )
            self.assertIsNone(recovered.snapshot.current_watched_camera)
            self.assertEqual(recovered.snapshot.hold_elapsed_ms, 0)
        finally:
            client.close()

    def test_explicit_reacquisition_requires_fresh_250_ms_for_each_camera(
        self,
    ) -> None:
        for camera in CameraId:
            with self.subTest(camera=camera):
                clock = _ManualClock(0)
                context = _FakeContext()
                client = VisionWorkerClient(
                    _config(),
                    context=context,
                    clock_ms=clock,
                    freshness_timeout_ms=250,
                )
                client.start()
                confirmed = replace(
                    _snapshot(),
                    timestamp_ms=1000,
                    candidate_camera=camera,
                    current_watched_camera=camera,
                    hold_elapsed_ms=900,
                    hold_progress=1.0,
                    observable=True,
                )
                context.output_queue.items.append(confirmed)
                try:
                    client.poll_latest()
                    client.request_observation_reacquisition()
                    repeated = client.poll_latest()

                    clock.now_ms = 1
                    context.output_queue.items.append(
                        replace(confirmed, timestamp_ms=1001)
                    )
                    first_fresh = client.poll_latest()

                    clock.now_ms = 2
                    context.output_queue.items.append(
                        replace(confirmed, timestamp_ms=1250)
                    )
                    before = client.poll_latest()

                    clock.now_ms = 3
                    context.output_queue.items.append(
                        replace(confirmed, timestamp_ms=1251)
                    )
                    exact = client.poll_latest()

                    assert repeated.snapshot is not None
                    assert first_fresh.snapshot is not None
                    assert before.snapshot is not None
                    assert exact.snapshot is not None
                    self.assertIsNone(
                        repeated.snapshot.current_watched_camera
                    )
                    self.assertEqual(repeated.snapshot.hold_elapsed_ms, 0)
                    self.assertIsNone(
                        first_fresh.snapshot.current_watched_camera
                    )
                    self.assertEqual(
                        first_fresh.snapshot.hold_elapsed_ms,
                        0,
                    )
                    self.assertIsNone(before.snapshot.current_watched_camera)
                    self.assertEqual(before.snapshot.hold_elapsed_ms, 249)
                    self.assertEqual(
                        exact.snapshot.current_watched_camera,
                        camera,
                    )
                    self.assertEqual(exact.snapshot.hold_elapsed_ms, 250)
                finally:
                    client.close()

    def test_explicit_reacquisition_resets_on_switch_and_invalid_frame(
        self,
    ) -> None:
        clock = _ManualClock(0)
        context = _FakeContext()
        client = VisionWorkerClient(
            _config(),
            context=context,
            clock_ms=clock,
            freshness_timeout_ms=250,
        )
        client.start()
        old = replace(
            _snapshot(),
            timestamp_ms=1000,
            candidate_camera=CameraId.CAMERA_1,
            current_watched_camera=CameraId.CAMERA_1,
            hold_elapsed_ms=900,
            hold_progress=1.0,
            observable=True,
        )
        context.output_queue.items.append(old)
        try:
            client.poll_latest()
            client.request_observation_reacquisition()
            frames = (
                replace(old, timestamp_ms=1001),
                replace(old, timestamp_ms=1101),
                replace(
                    old,
                    timestamp_ms=1201,
                    candidate_camera=CameraId.CAMERA_2,
                    current_watched_camera=CameraId.CAMERA_2,
                ),
                replace(
                    old,
                    timestamp_ms=1450,
                    candidate_camera=CameraId.CAMERA_2,
                    current_watched_camera=CameraId.CAMERA_2,
                ),
                replace(
                    old,
                    timestamp_ms=1451,
                    candidate_camera=None,
                    current_watched_camera=None,
                    observable=False,
                ),
                replace(
                    old,
                    timestamp_ms=1452,
                    candidate_camera=CameraId.CAMERA_2,
                    current_watched_camera=CameraId.CAMERA_2,
                ),
                replace(
                    old,
                    timestamp_ms=1702,
                    candidate_camera=CameraId.CAMERA_2,
                    current_watched_camera=CameraId.CAMERA_2,
                ),
            )
            states: list[PlayerAttentionSnapshot] = []
            for parent_ms, frame in enumerate(frames, start=1):
                clock.now_ms = parent_ms
                context.output_queue.items.append(frame)
                message = client.poll_latest()
                assert message.snapshot is not None
                states.append(message.snapshot)

            self.assertEqual(states[1].hold_elapsed_ms, 100)
            self.assertEqual(states[2].hold_elapsed_ms, 0)
            self.assertEqual(states[3].hold_elapsed_ms, 249)
            self.assertIsNone(states[3].current_watched_camera)
            self.assertEqual(states[4].hold_elapsed_ms, 0)
            self.assertIsNone(states[4].candidate_camera)
            self.assertEqual(states[5].hold_elapsed_ms, 0)
            self.assertEqual(states[6].hold_elapsed_ms, 250)
            self.assertEqual(
                states[6].current_watched_camera,
                CameraId.CAMERA_2,
            )
        finally:
            client.close()

    def test_first_fresh_after_reset_starts_playing_without_old_confirmation(
        self,
    ) -> None:
        clock = _ManualClock(0)
        context = _FakeContext()
        client = VisionWorkerClient(
            _config(),
            context=context,
            clock_ms=clock,
            freshness_timeout_ms=250,
        )
        runtime = GameRuntime(
            EnemyRuntime(
                EnemyAI(
                    EnemyAIConfig(
                        movement_check_interval_ms=1000,
                        movement_probability=0.0,
                        seed=42,
                    )
                ),
                freshness_timeout_ms=250,
            ),
            GameSession(GameSessionConfig(night_duration_ms=10_000)),
        )
        client.start()
        confirmed = replace(
            _snapshot(),
            timestamp_ms=1000,
            candidate_camera=CameraId.CAMERA_3,
            current_watched_camera=CameraId.CAMERA_3,
            hold_elapsed_ms=900,
            hold_progress=1.0,
            observable=True,
        )
        context.output_queue.items.append(confirmed)
        try:
            initial = client.poll_latest()
            runtime.update(initial, parent_timestamp_ms=0)
            client.request_observation_reacquisition()
            runtime.reset()

            repeated = client.poll_latest()
            still_waiting = runtime.update(
                repeated,
                parent_timestamp_ms=1,
            )

            clock.now_ms = 1
            context.output_queue.items.append(
                replace(confirmed, timestamp_ms=1001)
            )
            first_fresh = client.poll_latest()
            restarted = runtime.update(
                first_fresh,
                parent_timestamp_ms=2,
            )

            assert repeated.snapshot is not None
            assert first_fresh.snapshot is not None
            self.assertEqual(
                still_waiting.session.status,
                GameSessionStatus.WAITING,
            )
            self.assertIsNone(
                repeated.snapshot.current_watched_camera
            )
            self.assertEqual(
                restarted.session.status,
                GameSessionStatus.PLAYING,
            )
            self.assertIsNone(
                first_fresh.snapshot.current_watched_camera
            )
            self.assertEqual(first_fresh.snapshot.hold_elapsed_ms, 0)
        finally:
            client.close()

    def test_error_and_stopped_take_precedence_over_stale(self) -> None:
        for terminal_status in (
            VisionWorkerStatus.ERROR,
            VisionWorkerStatus.STOPPED,
        ):
            with self.subTest(status=terminal_status):
                clock = _ManualClock(0)
                context = _FakeContext()
                client = VisionWorkerClient(
                    _config(),
                    context=context,
                    clock_ms=clock,
                    freshness_timeout_ms=250,
                )
                client.start()
                context.output_queue.items.append(
                    replace(_snapshot(), timestamp_ms=1)
                )
                client.poll_latest()
                context.control_recv.items.append(
                    VisionWorkerMessage(
                        terminal_status,
                        error="synthetic" if terminal_status is VisionWorkerStatus.ERROR else None,
                    )
                )
                clock.now_ms = 250
                try:
                    terminal = client.poll_latest()
                    self.assertEqual(terminal.status, terminal_status)
                    self.assertIsNone(terminal.snapshot)
                finally:
                    client.close()

    def test_high_frequency_polling_with_30_fps_frames_never_false_stales(
        self,
    ) -> None:
        clock = _ManualClock(0)
        context = _FakeContext()
        client = VisionWorkerClient(
            _config(),
            context=context,
            clock_ms=clock,
            freshness_timeout_ms=250,
        )
        client.start()
        next_frame_ms = 0
        try:
            for parent_ms in range(0, 1001, 5):
                clock.now_ms = parent_ms
                if parent_ms >= next_frame_ms:
                    context.output_queue.items.append(
                        replace(
                            _snapshot(),
                            timestamp_ms=10_000 + next_frame_ms,
                        )
                    )
                    next_frame_ms += 33
                self.assertNotEqual(
                    client.poll_latest().status,
                    VisionWorkerStatus.STALE,
                )
        finally:
            client.close()

    def test_live_spawned_ready_worker_without_snapshot_becomes_stale(
        self,
    ) -> None:
        client = VisionWorkerClient(
            _config(),
            worker_loop=synthetic_silent_ready_worker,
            freshness_timeout_ms=50,
        )
        try:
            client.start()
            stale = self._wait_for_status(client, VisionWorkerStatus.STALE)
            self.assertIsNone(stale.snapshot)
            self.assertTrue(client._process.is_alive())  # type: ignore[union-attr]
        finally:
            client.close()

    def test_live_30_fps_worker_survives_high_frequency_parent_polling(
        self,
    ) -> None:
        client = VisionWorkerClient(
            _config(),
            worker_loop=synthetic_30_fps_worker,
            freshness_timeout_ms=250,
        )
        saw_ready = False
        try:
            client.start()
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline:
                message = client.poll_latest()
                self.assertIsNot(message.status, VisionWorkerStatus.STALE)
                saw_ready = saw_ready or message.status is VisionWorkerStatus.READY
                time.sleep(0.001)
            self.assertTrue(saw_ready)
        finally:
            client.close()

    @staticmethod
    def _wait_for_status(
        client: VisionWorkerClient,
        expected: VisionWorkerStatus,
    ) -> VisionWorkerMessage:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            message = client.poll_latest()
            if message.status is expected:
                return message
            time.sleep(0.005)
        raise AssertionError(f"worker never reached {expected.value}")


class VisionWorkerProcessTests(unittest.TestCase):
    def test_spawn_worker_reports_ready_and_closes_as_stopped(self) -> None:
        before = {process.pid for process in multiprocessing.active_children()}
        client = VisionWorkerClient(
            _config(),
            worker_loop=synthetic_ready_worker,
        )
        self.assertEqual(client.start_method, "spawn")
        self.assertEqual(client.state, VisionWorkerClientState.CREATED)
        self.assertEqual(
            client.poll_latest().status,
            VisionWorkerStatus.LOADING,
        )

        client.start()
        self.assertEqual(client.state, VisionWorkerClientState.STARTED)
        ready = self._wait_for_status(client, VisionWorkerStatus.READY)
        self.assertEqual(
            ready.snapshot.candidate_camera if ready.snapshot else None,
            CameraId.CAMERA_2,
        )

        client.close()
        client.close()
        self.assertEqual(client.state, VisionWorkerClientState.CLOSED)
        self.assertEqual(
            client.poll_latest().status,
            VisionWorkerStatus.STOPPED,
        )
        self.assertEqual(client.process_exitcode, 0)
        after = {process.pid for process in multiprocessing.active_children()}
        self.assertEqual(after - before, set())

    def test_reacquisition_preserves_spawned_worker_pid_and_lifecycle(
        self,
    ) -> None:
        client = VisionWorkerClient(
            _config(),
            worker_loop=synthetic_30_fps_worker,
        )
        try:
            client.start()
            self._wait_for_status(client, VisionWorkerStatus.READY)
            process = client._process
            assert process is not None
            original_pid = process.pid

            client.request_observation_reacquisition()
            after = client.poll_latest()

            self.assertEqual(client.state, VisionWorkerClientState.STARTED)
            self.assertTrue(process.is_alive())
            self.assertEqual(process.pid, original_pid)
            self.assertEqual(after.status, VisionWorkerStatus.READY)
        finally:
            client.close()

        self.assertEqual(client.state, VisionWorkerClientState.CLOSED)

    def test_worker_error_survives_full_snapshot_queue_and_exits_nonzero(
        self,
    ) -> None:
        client = VisionWorkerClient(
            _config(),
            worker_loop=synthetic_error_worker,
        )
        try:
            client.start()
            error = self._wait_for_status(client, VisionWorkerStatus.ERROR)
            self.assertIn("RuntimeError: synthetic vision failure", error.error or "")
            self.assertIsNone(error.snapshot)
            exitcode = self._wait_for_exitcode(client)
            self.assertNotEqual(exitcode, 0)
        finally:
            client.close()

    def test_natural_worker_completion_reports_stopped(self) -> None:
        client = VisionWorkerClient(
            _config(),
            worker_loop=synthetic_stopped_worker,
        )
        try:
            client.start()
            stopped = self._wait_for_status(
                client,
                VisionWorkerStatus.STOPPED,
            )
            self.assertIsNone(stopped.error)
        finally:
            client.close()

    def test_spawned_queue_keeps_latest_snapshot_without_backlog(self) -> None:
        client = VisionWorkerClient(
            _config(),
            worker_loop=synthetic_burst_worker,
        )
        try:
            client.start()
            deadline = time.monotonic() + 5.0
            latest_timestamp = -1
            while time.monotonic() < deadline:
                message = client.poll_latest()
                if message.snapshot is not None:
                    latest_timestamp = message.snapshot.timestamp_ms
                if latest_timestamp == 49:
                    break
                time.sleep(0.01)
            self.assertEqual(latest_timestamp, 49)
        finally:
            client.close()

    def test_hard_worker_crash_is_detected_without_blocking(self) -> None:
        client = VisionWorkerClient(
            _config(),
            worker_loop=synthetic_crash_worker,
        )
        try:
            client.start()
            error = self._wait_for_status(client, VisionWorkerStatus.ERROR)
            self.assertIn("exit code 7", error.error or "")
            self.assertIsNone(error.snapshot)
        finally:
            client.close()

    def test_crash_during_requested_stop_is_error_not_stopped(self) -> None:
        client = VisionWorkerClient(
            _config(),
            worker_loop=synthetic_crash_on_stop_worker,
        )
        client.start()
        self._wait_for_status(client, VisionWorkerStatus.READY)

        client.close()

        error = client.poll_latest()
        self.assertEqual(error.status, VisionWorkerStatus.ERROR)
        self.assertIn("exit code 9", error.error or "")
        self.assertEqual(client.process_exitcode, 9)

    def test_failed_real_spawn_start_is_transactional_and_close_is_safe(
        self,
    ) -> None:
        bad_config = replace(
            _config(),
            calibration_status=_Unpickleable(),  # type: ignore[arg-type]
        )
        client = VisionWorkerClient(bad_config)

        with self.assertRaisesRegex(
            pickle.PicklingError,
            "synthetic start pickling failure",
        ):
            client.start()

        self.assertEqual(client.state, VisionWorkerClientState.CLOSED)
        self.assertEqual(
            client.poll_latest().status,
            VisionWorkerStatus.ERROR,
        )
        client.close()
        client.close()

    def test_close_is_idempotent_and_uses_terminate_fallback(self) -> None:
        context = _FakeContext()
        client = VisionWorkerClient(
            _config(),
            context=context,
            join_timeout_s=0.01,
        )
        client.start()

        client.close()
        client.close()

        assert context.process is not None
        self.assertEqual(context.queue_maxsize, 1)
        self.assertEqual(context.pipe_duplex, False)
        self.assertEqual(context.event.set_count, 1)
        self.assertEqual(context.process.terminate_count, 1)
        self.assertEqual(context.process.join_count, 2)
        self.assertEqual(context.process.close_count, 1)
        self.assertEqual(context.output_queue.close_count, 1)
        self.assertEqual(context.output_queue.cancel_count, 1)
        self.assertEqual(context.control_recv.close_count, 1)
        self.assertEqual(context.control_send.close_count, 1)

    @unittest.skipIf(
        os.name == "nt",
        "Windows terminate cannot be ignored like POSIX SIGTERM",
    )
    def test_real_resistant_terminate_uses_kill_without_leaving_zombie(
        self,
    ) -> None:
        before = {process.pid for process in multiprocessing.active_children()}
        client = VisionWorkerClient(
            _config(),
            worker_loop=synthetic_sigterm_resistant_worker,
            join_timeout_s=0.10,
        )
        client.start()
        self._wait_for_status(client, VisionWorkerStatus.READY)

        client.close()

        self.assertEqual(client.state, VisionWorkerClientState.CLOSED)
        self.assertEqual(
            client.poll_latest().status,
            VisionWorkerStatus.STOPPED,
        )
        self.assertNotEqual(client.process_exitcode, 0)
        after = {process.pid for process in multiprocessing.active_children()}
        self.assertEqual(after - before, set())

    def _wait_for_status(
        self,
        client: VisionWorkerClient,
        expected: VisionWorkerStatus,
    ) -> VisionWorkerMessage:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            message = client.poll_latest()
            if message.status is expected:
                return message
            time.sleep(0.01)
        self.fail(f"worker never reached {expected.value}")

    def _wait_for_exitcode(self, client: VisionWorkerClient) -> int:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            client.poll_latest()
            exitcode = client.process_exitcode
            if exitcode is not None:
                return exitcode
            time.sleep(0.01)
        self.fail("worker exit code was never published")


class ParentProcessIsolationTests(unittest.TestCase):
    def test_parent_imports_do_not_load_cv2_or_mediapipe(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        code = (
            "import sys; "
            "import src.pygame_main; "
            "import src.application.pygame_shell; "
            "import src.ui.pygame_renderer; "
            "assert 'cv2' not in sys.modules; "
            "assert 'mediapipe' not in sys.modules; "
            "print('parent imports clean')"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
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
        self.assertIn("parent imports clean", result.stdout)
        self.assertNotIn("implemented in both", result.stderr)

    def test_parent_transitive_top_level_import_graph_is_native_free(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        roots = (
            "src.pygame_main",
            "src.application.pygame_shell",
            "src.ui.pygame_renderer",
        )
        visited: set[str] = set()
        pending = list(roots)
        forbidden: list[tuple[str, str]] = []

        while pending:
            module = pending.pop()
            if module in visited:
                continue
            visited.add(module)
            path = _module_path(project_root, module)
            if path is None:
                continue
            for imported in _top_level_imports(path):
                root = imported.split(".", 1)[0]
                if root in {"cv2", "mediapipe"}:
                    forbidden.append((module, imported))
                elif imported.startswith("src."):
                    pending.append(imported)

        self.assertEqual(forbidden, [])
        self.assertNotIn("src.application.player_attention", visited)

    def test_spawn_separates_pygame_parent_from_cv2_child_without_warning(
        self,
    ) -> None:
        project_root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [
                sys.executable,
                str(
                    project_root
                    / "scripts"
                    / "spawn_sdl_isolation_smoke.py"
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
            timeout=30,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("start_method=spawn", result.stdout)
        self.assertIn("parent pygame=2.6.1", result.stdout)
        self.assertIn("child cv2=5.0.0", result.stdout)
        self.assertNotIn("implemented in both", result.stderr)
        self.assertNotIn("duplicate-class", result.stderr.lower())


class _FakeEvent:
    def __init__(self) -> None:
        self.set_count = 0

    def set(self) -> None:
        self.set_count += 1


class _FakeQueue:
    def __init__(self) -> None:
        self.close_count = 0
        self.cancel_count = 0
        self.items: deque[object] = deque()

    def get_nowait(self) -> object:
        if not self.items:
            raise queue.Empty
        return self.items.popleft()

    def close(self) -> None:
        self.close_count += 1

    def cancel_join_thread(self) -> None:
        self.cancel_count += 1


class _FakeConnection:
    def __init__(self) -> None:
        self.close_count = 0
        self.items: deque[object] = deque()

    def poll(self) -> bool:
        return bool(self.items)

    def recv(self) -> object:
        if not self.items:
            raise EOFError
        return self.items.popleft()

    def send(self, message: object) -> None:
        return None

    def close(self) -> None:
        self.close_count += 1


class _FakeProcess:
    def __init__(self) -> None:
        self.exitcode: int | None = None
        self.start_count = 0
        self.join_count = 0
        self.terminate_count = 0
        self.close_count = 0
        self._alive = False

    @property
    def pid(self) -> int | None:
        return 123 if self.start_count else None

    def start(self) -> None:
        self.start_count += 1
        self._alive = True

    def join(self, timeout: float) -> None:
        self.join_count += 1

    def is_alive(self) -> bool:
        return self._alive

    def terminate(self) -> None:
        self.terminate_count += 1
        self._alive = False
        self.exitcode = -15

    def kill(self) -> None:
        self._alive = False
        self.exitcode = -9

    def close(self) -> None:
        self.close_count += 1


class _FakeContext:
    def __init__(self) -> None:
        self.event = _FakeEvent()
        self.output_queue = _FakeQueue()
        self.control_recv = _FakeConnection()
        self.control_send = _FakeConnection()
        self.process: _FakeProcess | None = None
        self.queue_maxsize: int | None = None
        self.pipe_duplex: bool | None = None

    def get_start_method(self) -> str:
        return "spawn"

    def Queue(self, *, maxsize: int) -> _FakeQueue:
        self.queue_maxsize = maxsize
        return self.output_queue

    def Event(self) -> _FakeEvent:
        return self.event

    def Pipe(
        self,
        *,
        duplex: bool,
    ) -> tuple[_FakeConnection, _FakeConnection]:
        self.pipe_duplex = duplex
        return self.control_recv, self.control_send

    def Process(self, **kwargs: object) -> _FakeProcess:
        self.process = _FakeProcess()
        return self.process


class _ManualClock:
    def __init__(self, now_ms: int) -> None:
        self.now_ms = now_ms

    def __call__(self) -> int:
        return self.now_ms


def _module_path(project_root: Path, module: str) -> Path | None:
    relative = Path(*module.split("."))
    module_file = project_root / relative.with_suffix(".py")
    if module_file.exists():
        return module_file
    package_file = project_root / relative / "__init__.py"
    return package_file if package_file.exists() else None


def _top_level_imports(path: Path) -> tuple[str, ...]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    return tuple(modules)


if __name__ == "__main__":
    unittest.main()
