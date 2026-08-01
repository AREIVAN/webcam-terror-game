from __future__ import annotations

import multiprocessing
import queue
import time
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Callable

from src.application.attention_state import (
    PlayerAttentionSnapshot,
    VisionWorkerMessage,
    VisionWorkerStatus,
)
from src.config.settings import (
    CameraSettings,
    CameraWatchSettings,
    FaceTrackerSettings,
    GazeTrackerSettings,
)
from src.integration.gaze_camera_mapper import CameraGrid2DConfig


@dataclass(frozen=True, slots=True)
class VisionWorkerConfig:
    camera: CameraSettings
    face: FaceTrackerSettings
    gaze: GazeTrackerSettings
    watch: CameraWatchSettings
    calibration_status: str
    profile_version: int | None
    profile_mirror: bool | None
    auto_download_model: bool = True
    debug_preview: bool = False
    debug_preview_window_name: str = "FNAF Vision - Computer View"
    camera_mapping_2d: CameraGrid2DConfig | None = None

    def __post_init__(self) -> None:
        if (
            self.camera_mapping_2d is not None
            and not isinstance(
                self.camera_mapping_2d,
                CameraGrid2DConfig,
            )
        ):
            raise TypeError(
                "camera_mapping_2d must be CameraGrid2DConfig or None"
            )
        if not isinstance(self.debug_preview, bool):
            raise TypeError("debug_preview must be bool")
        if not isinstance(self.debug_preview_window_name, str):
            raise TypeError("debug_preview_window_name must be a string")
        if (
            not self.debug_preview_window_name.strip()
            or "\x00" in self.debug_preview_window_name
        ):
            raise ValueError(
                "debug_preview_window_name must be non-empty and contain no NUL"
            )
        if self.camera.mirror is not self.face.input_mirrored:
            raise ValueError("camera and face tracker mirror conventions must match")
        if self.camera.mirror is not self.gaze.input_mirrored:
            raise ValueError("camera and gaze tracker mirror conventions must match")
        if (
            self.profile_mirror is not None
            and self.profile_mirror is not self.camera.mirror
        ):
            raise ValueError("profile and camera mirror conventions must match")
        if self.camera.width <= 0 or self.camera.height <= 0 or self.camera.fps <= 0:
            raise ValueError("camera dimensions and fps must be positive")
        if not 0.0 <= self.gaze.min_confidence <= 1.0:
            raise ValueError("gaze min_confidence must be in [0, 1]")
        if not (
            0.0
            <= self.gaze.left_threshold
            < self.gaze.right_threshold
            <= 1.0
        ):
            raise ValueError("gaze thresholds must satisfy 0 <= left < right <= 1")


class VisionWorkerClientState(str, Enum):
    CREATED = "CREATED"
    STARTED = "STARTED"
    CLOSED = "CLOSED"


WorkerLoop = Callable[[VisionWorkerConfig, Any, Any, Any], None]


class _OpenCvDebugPreview:
    """Best-effort optional window owned entirely by the vision process."""

    def __init__(
        self,
        cv2_api: Any,
        draw_overlay: Callable[..., Any],
        *,
        window_name: str,
    ) -> None:
        self._cv2 = cv2_api
        self._draw_overlay = draw_overlay
        self._window_name = window_name
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    def show(
        self,
        update: Any,
        *,
        fps: float,
        config: VisionWorkerConfig,
    ) -> None:
        if not self._active:
            return
        try:
            output = self._draw_overlay(
                update.frame,
                update.face_state,
                update.gaze_state,
                fps=fps,
                settings=config.face,
                calibration_status=config.calibration_status,
                gaze_thresholds=(
                    config.gaze.left_threshold,
                    config.gaze.right_threshold,
                ),
                camera_observation=update.camera_observation,
                title="LIVE COMPUTER VISION",
            )
            self._cv2.imshow(self._window_name, output)
            key = int(self._cv2.waitKey(1)) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                self.close()
                return
            visible = self._cv2.getWindowProperty(
                self._window_name,
                self._cv2.WND_PROP_VISIBLE,
            )
            if float(visible) < 1.0:
                self.close()
        except Exception:
            self.close()

    def close(self) -> None:
        if not self._active:
            return
        self._active = False
        try:
            self._cv2.destroyWindow(self._window_name)
        except Exception:
            pass


def _create_debug_preview(
    config: VisionWorkerConfig,
) -> _OpenCvDebugPreview:
    import cv2

    from src.ui.debug_overlay import draw_debug_overlay

    return _OpenCvDebugPreview(
        cv2,
        draw_debug_overlay,
        window_name=config.debug_preview_window_name,
    )


class VisionWorkerClient:
    """Non-blocking parent client with reliable control and lossy snapshots."""

    def __init__(
        self,
        config: VisionWorkerConfig,
        *,
        join_timeout_s: float = 2.0,
        freshness_timeout_ms: int = 250,
        clock_ms: Callable[[], int] | None = None,
        context: Any | None = None,
        worker_loop: WorkerLoop | None = None,
    ) -> None:
        if join_timeout_s <= 0.0:
            raise ValueError("join_timeout_s must be positive")
        if (
            not isinstance(freshness_timeout_ms, int)
            or isinstance(freshness_timeout_ms, bool)
            or freshness_timeout_ms <= 0
        ):
            raise ValueError("freshness_timeout_ms must be a positive integer")
        self._config = config
        self._join_timeout_s = join_timeout_s
        self._freshness_timeout_ms = freshness_timeout_ms
        self._clock_ms = clock_ms or _monotonic_ms
        self._context = context or multiprocessing.get_context("spawn")
        self._worker_loop = worker_loop
        self._snapshot_queue: Any | None = None
        self._control_recv: Any | None = None
        self._stop_event: Any | None = None
        self._process: Any | None = None
        self._process_exitcode: int | None = None
        self._state = VisionWorkerClientState.CREATED
        self._latest_snapshot: PlayerAttentionSnapshot | None = None
        self._latest = VisionWorkerMessage(VisionWorkerStatus.LOADING)
        self._last_poll_parent_ms: int | None = None
        self._freshness_anchor_parent_ms: int | None = None
        self._last_snapshot_timestamp_ms: int | None = None
        self._worker_ready_signaled = False
        self._reacquiring_observation = False
        self._reacquisition_candidate: Any | None = None
        self._reacquisition_elapsed_ms = 0
        self._reacquisition_last_producer_ms: int | None = None

    @property
    def start_method(self) -> str:
        return str(self._context.get_start_method())

    @property
    def state(self) -> VisionWorkerClientState:
        return self._state

    @property
    def process_exitcode(self) -> int | None:
        process = self._process
        if process is not None:
            try:
                return process.exitcode
            except (ValueError, AssertionError):
                pass
        return self._process_exitcode

    def start(self) -> None:
        if self._state is VisionWorkerClientState.CLOSED:
            raise RuntimeError("vision worker client is closed")
        if self._state is VisionWorkerClientState.STARTED:
            raise RuntimeError("vision worker client is already started")

        snapshot_queue: Any | None = None
        control_recv: Any | None = None
        control_send: Any | None = None
        stop_event: Any | None = None
        process: Any | None = None
        try:
            snapshot_queue = self._context.Queue(maxsize=1)
            control_recv, control_send = self._context.Pipe(duplex=False)
            stop_event = self._context.Event()
            process = self._context.Process(
                target=vision_worker_entrypoint,
                args=(
                    self._config,
                    snapshot_queue,
                    control_send,
                    stop_event,
                    self._worker_loop,
                ),
                name="fnaf-vision-worker",
            )
            process.start()
        except BaseException as error:
            cleanup_errors: list[BaseException] = []
            if process is not None and stop_event is not None:
                _cleanup_failed_start_process(
                    process,
                    stop_event,
                    self._join_timeout_s,
                    cleanup_errors,
                )
            _close_connection(control_send, cleanup_errors, "child control pipe")
            _close_connection(control_recv, cleanup_errors, "parent control pipe")
            _close_snapshot_queue(snapshot_queue, cleanup_errors)
            self._state = VisionWorkerClientState.CLOSED
            self._latest = VisionWorkerMessage(
                VisionWorkerStatus.ERROR,
                error=f"vision worker failed to start: {type(error).__name__}: {error}",
            )
            _attach_cleanup_notes(error, cleanup_errors)
            raise

        assert snapshot_queue is not None
        assert control_recv is not None
        assert control_send is not None
        assert stop_event is not None
        assert process is not None
        self._snapshot_queue = snapshot_queue
        self._control_recv = control_recv
        self._stop_event = stop_event
        self._process = process
        self._state = VisionWorkerClientState.STARTED
        try:
            control_send.close()
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup_error:
                error.add_note(
                    "vision worker cleanup also failed: "
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                )
            raise

    def poll_latest(self) -> VisionWorkerMessage:
        if self._state is VisionWorkerClientState.CLOSED:
            return self._latest
        if self._state is VisionWorkerClientState.CREATED:
            return self._latest

        parent_now_ms = self._read_parent_clock()
        self._drain_snapshots(parent_now_ms=parent_now_ms)
        self._drain_control(parent_now_ms=parent_now_ms)
        self._refresh_process_status()
        self._refresh_freshness(parent_now_ms)
        return self._latest

    def request_observation_reacquisition(self) -> None:
        """Invalidate camera confirmation without restarting the worker."""
        if self._state is not VisionWorkerClientState.STARTED:
            raise RuntimeError(
                "vision worker client must be started to reacquire observation"
            )
        self._begin_observation_reacquisition()
        snapshot = self._latest_snapshot
        if snapshot is None:
            return
        sanitized = replace(
            snapshot,
            current_watched_camera=None,
            hold_elapsed_ms=0,
            hold_progress=0.0,
        )
        self._latest_snapshot = sanitized
        if self._latest.status is VisionWorkerStatus.READY:
            self._latest = VisionWorkerMessage(
                VisionWorkerStatus.READY,
                snapshot=sanitized,
            )

    def close(self) -> None:
        if self._state is VisionWorkerClientState.CLOSED:
            return

        cleanup_errors: list[BaseException] = []
        process = self._process
        forced_by_parent = False

        if self._state is VisionWorkerClientState.STARTED and process is not None:
            if self._stop_event is not None:
                _attempt_cleanup(
                    cleanup_errors,
                    "set stop event",
                    self._stop_event.set,
                )
            _attempt_cleanup(
                cleanup_errors,
                "join vision worker",
                lambda: process.join(self._join_timeout_s),
            )

            alive = _process_is_alive(process, cleanup_errors, default=True)
            if alive:
                forced_by_parent = True
                _attempt_cleanup(
                    cleanup_errors,
                    "terminate vision worker",
                    process.terminate,
                )
                _attempt_cleanup(
                    cleanup_errors,
                    "join terminated vision worker",
                    lambda: process.join(self._join_timeout_s),
                )
                alive = _process_is_alive(process, cleanup_errors, default=True)

            if alive:
                kill = getattr(process, "kill", None)
                if callable(kill):
                    _attempt_cleanup(
                        cleanup_errors,
                        "kill vision worker",
                        kill,
                    )
                    _attempt_cleanup(
                        cleanup_errors,
                        "join killed vision worker",
                        lambda: process.join(self._join_timeout_s),
                    )
                    alive = _process_is_alive(
                        process,
                        cleanup_errors,
                        default=True,
                    )
                else:
                    cleanup_errors.append(
                        RuntimeError(
                            "vision worker survived terminate and kill "
                            "is unavailable on this platform"
                        )
                    )

            if alive:
                cleanup_errors.append(
                    RuntimeError("vision worker is still alive after shutdown")
                )

            self._drain_snapshots(errors=cleanup_errors)
            self._drain_control(errors=cleanup_errors)
            self._process_exitcode = _read_exitcode(process, cleanup_errors)
            if not alive:
                _attempt_cleanup(
                    cleanup_errors,
                    "close process handle",
                    process.close,
                )

        _close_connection(
            self._control_recv,
            cleanup_errors,
            "parent control pipe",
        )
        _close_snapshot_queue(self._snapshot_queue, cleanup_errors)

        self._snapshot_queue = None
        self._control_recv = None
        self._stop_event = None
        self._process = None
        self._latest_snapshot = None

        if self._latest.status is VisionWorkerStatus.ERROR:
            self._latest = VisionWorkerMessage(
                VisionWorkerStatus.ERROR,
                error=self._latest.error,
            )
        elif (
            process is not None
            and not forced_by_parent
            and self._process_exitcode not in (None, 0)
        ):
            self._latest = _unexpected_exit_message(self._process_exitcode)
        else:
            self._latest = VisionWorkerMessage(VisionWorkerStatus.STOPPED)

        self._state = VisionWorkerClientState.CLOSED
        if cleanup_errors:
            _raise_cleanup_errors(cleanup_errors)

    def _drain_snapshots(
        self,
        *,
        parent_now_ms: int | None = None,
        errors: list[BaseException] | None = None,
    ) -> None:
        snapshot_queue = self._snapshot_queue
        if snapshot_queue is None:
            return

        newest: PlayerAttentionSnapshot | None = None
        try:
            while True:
                candidate = snapshot_queue.get_nowait()
                if isinstance(candidate, PlayerAttentionSnapshot):
                    newest = candidate
        except queue.Empty:
            pass
        except BaseException as error:
            if errors is None:
                raise
            error.add_note("while draining vision snapshots")
            errors.append(error)

        if newest is None:
            return
        if self._latest.status in (
            VisionWorkerStatus.ERROR,
            VisionWorkerStatus.STOPPED,
        ):
            return
        if not _valid_snapshot_timestamp(newest.timestamp_ms):
            self._latest_snapshot = None
            self._latest = VisionWorkerMessage(
                VisionWorkerStatus.ERROR,
                error="vision worker sent an invalid snapshot timestamp",
            )
            return
        if (
            not isinstance(newest.confirmation_ms, int)
            or isinstance(newest.confirmation_ms, bool)
            or newest.confirmation_ms <= 0
        ):
            self._latest_snapshot = None
            self._latest = VisionWorkerMessage(
                VisionWorkerStatus.ERROR,
                error="vision worker sent an invalid confirmation interval",
            )
            return
        if newest.timestamp_ms == self._last_snapshot_timestamp_ms:
            return

        if parent_now_ms is None:
            parent_now_ms = self._read_parent_clock()
        previous_timestamp_ms = self._last_snapshot_timestamp_ms
        producer_discontinuity = (
            previous_timestamp_ms is not None
            and (
                newest.timestamp_ms <= previous_timestamp_ms
                or newest.timestamp_ms - previous_timestamp_ms
                > self._freshness_timeout_ms
            )
        )
        if (
            self._latest.status is VisionWorkerStatus.STALE
            or producer_discontinuity
        ):
            self._begin_observation_reacquisition()

        newest = self._apply_observation_reacquisition(newest)
        self._last_snapshot_timestamp_ms = newest.timestamp_ms
        self._freshness_anchor_parent_ms = parent_now_ms
        self._worker_ready_signaled = True
        self._latest_snapshot = newest
        self._latest = VisionWorkerMessage(
            VisionWorkerStatus.READY,
            snapshot=newest,
        )

    def _drain_control(
        self,
        *,
        parent_now_ms: int | None = None,
        errors: list[BaseException] | None = None,
    ) -> None:
        control_recv = self._control_recv
        if control_recv is None:
            return

        try:
            while control_recv.poll():
                message = control_recv.recv()
                if not isinstance(message, VisionWorkerMessage):
                    self._latest_snapshot = None
                    self._latest = VisionWorkerMessage(
                        VisionWorkerStatus.ERROR,
                        error="vision worker sent an invalid control message",
                    )
                    continue
                self._apply_control_message(
                    message,
                    parent_now_ms=parent_now_ms,
                )
        except (EOFError, OSError):
            return
        except BaseException as error:
            if errors is None:
                raise
            error.add_note("while draining vision worker control messages")
            errors.append(error)

    def _apply_control_message(
        self,
        message: VisionWorkerMessage,
        *,
        parent_now_ms: int | None,
    ) -> None:
        if message.status is VisionWorkerStatus.ERROR:
            self._latest_snapshot = None
            self._worker_ready_signaled = False
            self._latest = VisionWorkerMessage(
                VisionWorkerStatus.ERROR,
                error=message.error or "vision worker failed",
            )
        elif message.status is VisionWorkerStatus.STOPPED:
            self._latest_snapshot = None
            self._worker_ready_signaled = False
            self._latest = VisionWorkerMessage(VisionWorkerStatus.STOPPED)
        elif message.status is VisionWorkerStatus.READY:
            self._worker_ready_signaled = True
            if self._freshness_anchor_parent_ms is None:
                if parent_now_ms is None:
                    parent_now_ms = self._read_parent_clock()
                self._freshness_anchor_parent_ms = parent_now_ms
            if self._latest.status is VisionWorkerStatus.STALE:
                return
            self._latest = VisionWorkerMessage(
                VisionWorkerStatus.READY,
                snapshot=self._latest_snapshot,
            )

    def _refresh_freshness(self, parent_now_ms: int) -> None:
        if self._latest.status in (
            VisionWorkerStatus.ERROR,
            VisionWorkerStatus.STOPPED,
        ):
            return
        anchor = self._freshness_anchor_parent_ms
        if not self._worker_ready_signaled or anchor is None:
            return
        if parent_now_ms - anchor < self._freshness_timeout_ms:
            return
        self._latest_snapshot = None
        self._begin_observation_reacquisition()
        self._latest = VisionWorkerMessage(VisionWorkerStatus.STALE)

    def _begin_observation_reacquisition(self) -> None:
        self._reacquiring_observation = True
        self._reacquisition_candidate = None
        self._reacquisition_elapsed_ms = 0
        self._reacquisition_last_producer_ms = None

    def _apply_observation_reacquisition(
        self,
        snapshot: PlayerAttentionSnapshot,
    ) -> PlayerAttentionSnapshot:
        if not self._reacquiring_observation:
            return snapshot

        candidate = snapshot.candidate_camera if snapshot.observable else None
        if candidate is None:
            self._reacquisition_candidate = None
            self._reacquisition_elapsed_ms = 0
        elif candidate is not self._reacquisition_candidate:
            self._reacquisition_candidate = candidate
            self._reacquisition_elapsed_ms = 0
        elif self._reacquisition_last_producer_ms is not None:
            delta_ms = (
                snapshot.timestamp_ms
                - self._reacquisition_last_producer_ms
            )
            if 0 < delta_ms <= self._freshness_timeout_ms:
                self._reacquisition_elapsed_ms += delta_ms
            else:
                self._reacquisition_elapsed_ms = 0

        self._reacquisition_last_producer_ms = snapshot.timestamp_ms
        confirmed = (
            candidate is not None
            and self._reacquisition_elapsed_ms >= snapshot.confirmation_ms
            and snapshot.current_watched_camera is candidate
        )
        sanitized = replace(
            snapshot,
            candidate_camera=candidate,
            current_watched_camera=candidate if confirmed else None,
            hold_elapsed_ms=self._reacquisition_elapsed_ms,
            hold_progress=min(
                1.0,
                self._reacquisition_elapsed_ms / snapshot.confirmation_ms,
            ),
            observable=candidate is not None,
        )
        if confirmed:
            self._reacquiring_observation = False
            self._reacquisition_candidate = None
            self._reacquisition_elapsed_ms = 0
            self._reacquisition_last_producer_ms = None
        return sanitized

    def _read_parent_clock(self) -> int:
        timestamp_ms = self._clock_ms()
        if (
            not isinstance(timestamp_ms, int)
            or isinstance(timestamp_ms, bool)
            or timestamp_ms < 0
        ):
            raise ValueError("parent freshness clock must return a non-negative integer")
        if (
            self._last_poll_parent_ms is not None
            and timestamp_ms < self._last_poll_parent_ms
        ):
            raise ValueError("parent freshness clock must be monotonic")
        self._last_poll_parent_ms = timestamp_ms
        return timestamp_ms

    def _refresh_process_status(self) -> None:
        process = self._process
        if process is None or process.is_alive():
            return

        exitcode = process.exitcode
        self._process_exitcode = exitcode
        if exitcode is None:
            return
        if exitcode != 0:
            self._latest_snapshot = None
            if self._latest.status is not VisionWorkerStatus.ERROR:
                self._latest = _unexpected_exit_message(exitcode)
            return
        if self._latest.status is not VisionWorkerStatus.ERROR:
            self._latest_snapshot = None
            self._latest = VisionWorkerMessage(VisionWorkerStatus.STOPPED)


def vision_worker_entrypoint(
    config: VisionWorkerConfig,
    snapshot_queue: Any,
    control_send: Any,
    stop_event: Any,
    worker_loop: WorkerLoop | None = None,
) -> None:
    """Spawn-safe child entrypoint; native vision imports happen below this line."""

    cancel_join = getattr(snapshot_queue, "cancel_join_thread", None)
    if callable(cancel_join):
        cancel_join()
    try:
        (worker_loop or _run_vision_loop)(
            config,
            snapshot_queue,
            control_send,
            stop_event,
        )
    except BaseException as error:
        _send_control(
            control_send,
            VisionWorkerMessage(
                VisionWorkerStatus.ERROR,
                error=f"{type(error).__name__}: {error}",
            ),
        )
        raise SystemExit(1) from None
    else:
        _send_control(
            control_send,
            VisionWorkerMessage(VisionWorkerStatus.STOPPED),
        )
    finally:
        try:
            control_send.close()
        except (OSError, ValueError):
            pass


def _run_vision_loop(
    config: VisionWorkerConfig,
    snapshot_queue: Any,
    control_send: Any,
    stop_event: Any,
) -> None:
    from src.application.player_attention import PlayerAttentionService
    from src.game.camera_observation import CameraWatchResolver
    from src.vision.camera_capture import CameraCapture
    from src.vision.face_tracker import MediaPipeFaceTracker
    from src.vision.gaze_tracker import GazeTracker

    previous_frame_time = time.perf_counter()
    vision_fps = 0.0
    ready_sent = False
    debug_preview = (
        _create_debug_preview(config) if config.debug_preview else None
    )

    try:
        with MediaPipeFaceTracker(
            config.face,
            auto_download_model=config.auto_download_model,
        ) as face_tracker:
            with CameraCapture(config.camera) as camera:
                attention_service = PlayerAttentionService(
                    camera,
                    face_tracker,
                    GazeTracker(config.gaze),
                    CameraWatchResolver(
                        confirmation_ms=config.watch.confirmation_ms,
                    ),
                    min_confidence=config.gaze.min_confidence,
                    calibration_status=config.calibration_status,
                    gaze_thresholds=(
                        config.gaze.left_threshold,
                        config.gaze.right_threshold,
                    ),
                    profile_version=config.profile_version,
                    profile_mirror=config.profile_mirror,
                    camera_mapping_2d=config.camera_mapping_2d,
                )

                while not stop_event.is_set():
                    now = time.perf_counter()
                    elapsed = now - previous_frame_time
                    previous_frame_time = now
                    if elapsed > 0.0:
                        instant_fps = 1.0 / elapsed
                        vision_fps = (
                            instant_fps
                            if vision_fps == 0.0
                            else vision_fps * 0.9 + instant_fps * 0.1
                        )

                    update = attention_service.update(
                        int(time.monotonic() * 1000)
                    )
                    snapshot = replace(
                        update.snapshot,
                        vision_fps=vision_fps,
                    )
                    _put_latest_snapshot(snapshot_queue, snapshot)
                    if debug_preview is not None:
                        debug_preview.show(
                            update,
                            fps=vision_fps,
                            config=config,
                        )
                    if not ready_sent:
                        _send_control(
                            control_send,
                            VisionWorkerMessage(VisionWorkerStatus.READY),
                        )
                        ready_sent = True
    finally:
        if debug_preview is not None:
            debug_preview.close()


def _put_latest_snapshot(
    snapshot_queue: Any,
    snapshot: PlayerAttentionSnapshot,
) -> None:
    try:
        snapshot_queue.put_nowait(snapshot)
        return
    except queue.Full:
        pass

    try:
        snapshot_queue.get_nowait()
    except queue.Empty:
        try:
            snapshot_queue.get(timeout=0.01)
        except queue.Empty:
            return

    try:
        snapshot_queue.put(snapshot, timeout=0.01)
    except queue.Full:
        pass


def _send_control(control_send: Any, message: VisionWorkerMessage) -> bool:
    try:
        control_send.send(message)
        return True
    except (BrokenPipeError, EOFError, OSError, ValueError):
        return False


def _unexpected_exit_message(exitcode: int | None) -> VisionWorkerMessage:
    return VisionWorkerMessage(
        VisionWorkerStatus.ERROR,
        error=f"vision worker terminated unexpectedly (exit code {exitcode})",
    )


def _monotonic_ms() -> int:
    return time.monotonic_ns() // 1_000_000


def _valid_snapshot_timestamp(timestamp_ms: object) -> bool:
    return (
        isinstance(timestamp_ms, int)
        and not isinstance(timestamp_ms, bool)
        and timestamp_ms >= 0
    )


def _cleanup_failed_start_process(
    process: Any,
    stop_event: Any,
    timeout: float,
    errors: list[BaseException],
) -> None:
    try:
        pid = process.pid
    except BaseException as error:
        error.add_note("while checking failed-start process pid")
        errors.append(error)
        pid = None

    if pid is None:
        _attempt_cleanup(
            errors,
            "close unstarted process handle",
            process.close,
        )
        return

    _attempt_cleanup(errors, "set failed-start stop event", stop_event.set)
    _attempt_cleanup(errors, "join failed-start process", lambda: process.join(timeout))
    alive = _process_is_alive(process, errors, default=True)
    if alive:
        _attempt_cleanup(errors, "terminate failed-start process", process.terminate)
        _attempt_cleanup(
            errors,
            "join terminated failed-start process",
            lambda: process.join(timeout),
        )
        alive = _process_is_alive(process, errors, default=True)
    if alive:
        kill = getattr(process, "kill", None)
        if callable(kill):
            _attempt_cleanup(errors, "kill failed-start process", kill)
            _attempt_cleanup(
                errors,
                "join killed failed-start process",
                lambda: process.join(timeout),
            )
            alive = _process_is_alive(process, errors, default=True)
        else:
            errors.append(
                RuntimeError(
                    "failed-start vision worker survived terminate and kill "
                    "is unavailable on this platform"
                )
            )
    if alive:
        errors.append(
            RuntimeError(
                "failed-start vision worker is still alive after shutdown"
            )
        )
    if not alive:
        _attempt_cleanup(errors, "close failed-start process handle", process.close)


def _close_connection(
    connection: Any | None,
    errors: list[BaseException],
    label: str,
) -> None:
    if connection is None:
        return
    _attempt_cleanup(errors, f"close {label}", connection.close)


def _close_snapshot_queue(
    snapshot_queue: Any | None,
    errors: list[BaseException],
) -> None:
    if snapshot_queue is None:
        return
    close_queue = getattr(snapshot_queue, "close", None)
    if callable(close_queue):
        _attempt_cleanup(errors, "close snapshot queue", close_queue)
    cancel_join = getattr(snapshot_queue, "cancel_join_thread", None)
    if callable(cancel_join):
        _attempt_cleanup(
            errors,
            "cancel snapshot queue join thread",
            cancel_join,
        )


def _process_is_alive(
    process: Any,
    errors: list[BaseException],
    *,
    default: bool,
) -> bool:
    try:
        return bool(process.is_alive())
    except BaseException as error:
        error.add_note("while checking whether vision worker is alive")
        errors.append(error)
        return default


def _read_exitcode(
    process: Any,
    errors: list[BaseException],
) -> int | None:
    try:
        return process.exitcode
    except BaseException as error:
        error.add_note("while reading vision worker exit code")
        errors.append(error)
        return None


def _attempt_cleanup(
    errors: list[BaseException],
    label: str,
    action: Callable[[], Any],
) -> Any | None:
    try:
        return action()
    except BaseException as error:
        error.add_note(f"during cleanup step: {label}")
        errors.append(error)
        return None


def _attach_cleanup_notes(
    original: BaseException,
    cleanup_errors: list[BaseException],
) -> None:
    for cleanup_error in cleanup_errors:
        original.add_note(
            "cleanup after start failure also failed: "
            f"{type(cleanup_error).__name__}: {cleanup_error}"
        )


def _raise_cleanup_errors(errors: list[BaseException]) -> None:
    primary = errors[0]
    for secondary in errors[1:]:
        primary.add_note(
            "additional cleanup failure: "
            f"{type(secondary).__name__}: {secondary}"
        )
    raise primary
