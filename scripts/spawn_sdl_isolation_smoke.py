from __future__ import annotations

import multiprocessing
import os
import queue
import sys
from typing import Any


def import_cv2_child(result_queue: Any) -> None:
    import cv2

    result_queue.put(cv2.__version__)


def main() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    import pygame

    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue(maxsize=1)
    process = context.Process(
        target=import_cv2_child,
        args=(result_queue,),
        name="cv2-import-probe",
    )
    process_started = False

    pygame.init()
    try:
        pygame.display.set_mode((320, 180))
        process.start()
        process_started = True
        process.join(15.0)
        if process.is_alive():
            process.terminate()
            process.join(2.0)
            if process.is_alive():
                kill = getattr(process, "kill", None)
                if callable(kill):
                    kill()
                    process.join(2.0)
            if process.is_alive():
                raise RuntimeError("cv2 child survived terminate/kill")
            raise RuntimeError("cv2 child import timed out")
        if process.exitcode != 0:
            raise RuntimeError(f"cv2 child exited with code {process.exitcode}")
        try:
            cv2_version = result_queue.get(timeout=2.0)
        except queue.Empty as error:
            raise RuntimeError("cv2 child did not report its version") from error
        print(
            f"parent pygame={pygame.version.ver} "
            f"child cv2={cv2_version} start_method={context.get_start_method()}"
        )
    finally:
        _cleanup_probe(
            process,
            result_queue,
            pygame,
            process_started=process_started,
            original_error=sys.exception(),
        )


def _cleanup_probe(
    process: Any,
    result_queue: Any,
    pygame: Any,
    *,
    process_started: bool,
    original_error: BaseException | None,
) -> None:
    cleanup_errors: list[BaseException] = []

    if process_started:
        try:
            process.join(0.0)
        except BaseException as error:
            cleanup_errors.append(error)
        try:
            alive = process.is_alive()
        except BaseException as error:
            cleanup_errors.append(error)
            alive = True
        if alive:
            try:
                process.terminate()
                process.join(2.0)
                alive = process.is_alive()
            except BaseException as error:
                cleanup_errors.append(error)
        if alive:
            kill = getattr(process, "kill", None)
            if callable(kill):
                try:
                    kill()
                    process.join(2.0)
                    alive = process.is_alive()
                except BaseException as error:
                    cleanup_errors.append(error)
            else:
                cleanup_errors.append(
                    RuntimeError("probe process survived terminate; kill unavailable")
                )
        if alive:
            cleanup_errors.append(
                RuntimeError("probe process is still alive after cleanup")
            )
    else:
        alive = False

    if not alive:
        try:
            process.close()
        except BaseException as error:
            cleanup_errors.append(error)
    try:
        result_queue.close()
    except BaseException as error:
        cleanup_errors.append(error)
    try:
        result_queue.cancel_join_thread()
    except BaseException as error:
        cleanup_errors.append(error)
    try:
        pygame.quit()
    except BaseException as error:
        cleanup_errors.append(error)

    if original_error is not None:
        for cleanup_error in cleanup_errors:
            original_error.add_note(
                "probe cleanup also failed: "
                f"{type(cleanup_error).__name__}: {cleanup_error}"
            )
        return
    if cleanup_errors:
        raise cleanup_errors[0]


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        main()
    except Exception as error:
        print(f"spawn SDL isolation smoke failed: {error}", file=sys.stderr)
        raise
