from __future__ import annotations

import cv2
import numpy as np

from src.vision.calibration import (
    CalibrationPhase,
    CalibrationProgress,
    CalibrationTarget,
    GridCalibrationPoint,
    GridCalibrationProgress,
)
from src.vision.vision_state import GazeState

WHITE = (240, 240, 240)
BLACK = (0, 0, 0)
GREEN = (80, 220, 120)
YELLOW = (0, 220, 255)
RED = (80, 80, 255)
CYAN = (255, 220, 80)
GRID_VERTICAL_MARGIN_RATIO = 0.06
GRID_MIN_VERTICAL_MARGIN = 40

TARGET_POSITIONS = {
    CalibrationTarget.CENTER: (0.50, 0.50),
    CalibrationTarget.LEFT: (0.18, 0.50),
    CalibrationTarget.RIGHT: (0.82, 0.50),
    CalibrationTarget.UP: (0.50, 0.20),
    CalibrationTarget.DOWN: (0.50, 0.80),
}

GRID_TARGET_CELLS = {
    CalibrationTarget.CENTER: (1, 1),
    CalibrationTarget.LEFT: (0, 1),
    CalibrationTarget.RIGHT: (2, 1),
    CalibrationTarget.UP: (1, 0),
    CalibrationTarget.DOWN: (1, 2),
    GridCalibrationPoint.TOP_LEFT: (0, 0),
    GridCalibrationPoint.TOP_CENTER: (1, 0),
    GridCalibrationPoint.TOP_RIGHT: (2, 0),
    GridCalibrationPoint.MIDDLE_LEFT: (0, 1),
    GridCalibrationPoint.CENTER: (1, 1),
    GridCalibrationPoint.MIDDLE_RIGHT: (2, 1),
    GridCalibrationPoint.BOTTOM_LEFT: (0, 2),
    GridCalibrationPoint.BOTTOM_CENTER: (1, 2),
    GridCalibrationPoint.BOTTOM_RIGHT: (2, 2),
}

CalibrationScreenProgress = CalibrationProgress | GridCalibrationProgress


def draw_calibration_screen(
    frame: np.ndarray,
    progress: CalibrationScreenProgress,
    gaze_state: GazeState,
    *,
    show_grid_3x3: bool = False,
) -> np.ndarray:
    output = frame.copy()
    darkened = np.zeros_like(output)
    cv2.addWeighted(output, 0.38, darkened, 0.62, 0, output)

    grid_points = _draw_grid_3x3(output) if show_grid_3x3 else None
    if progress.target is not None:
        _draw_target(output, progress, grid_points=grid_points)
    _draw_panel(
        output,
        progress,
        gaze_state,
        show_grid_3x3=show_grid_3x3,
    )
    _draw_progress_bar(
        output,
        progress,
        show_grid_3x3=show_grid_3x3,
    )
    return output


def _draw_target(
    frame: np.ndarray,
    progress: CalibrationScreenProgress,
    *,
    grid_points: tuple[tuple[tuple[int, int], ...], ...] | None = None,
) -> None:
    assert progress.target is not None
    if grid_points is None:
        if not isinstance(progress.target, CalibrationTarget):
            raise ValueError("3x3 calibration progress requires grid rendering")
        normalized = TARGET_POSITIONS[progress.target]
        point = (
            int(normalized[0] * frame.shape[1]),
            int(normalized[1] * frame.shape[0]),
        )
    else:
        column, row = GRID_TARGET_CELLS[progress.target]
        point = grid_points[row][column]
    color = (
        GREEN
        if _is_ready_to_sample(progress)
        else YELLOW if progress.sample_valid else RED
    )
    radius = 24 if progress.phase is CalibrationPhase.PREPARING else 18
    cv2.circle(frame, point, radius, color, 3, cv2.LINE_AA)
    cv2.circle(frame, point, 4, WHITE, -1, cv2.LINE_AA)


def _draw_panel(
    frame: np.ndarray,
    progress: CalibrationScreenProgress,
    gaze_state: GazeState,
    *,
    show_grid_3x3: bool,
) -> None:
    if show_grid_3x3 and progress.target is not None:
        _draw_active_grid_panel(frame, progress, gaze_state)
        return

    target_label = progress.target.value if progress.target is not None else "--"
    horizontal_only = (
        isinstance(progress, CalibrationProgress)
        and progress.total_targets == 3
    )
    lines = [
        (
            "PHASE 10.5 - 3x3 CALIBRATION GUIDE"
            if show_grid_3x3
            else (
                "PHASE 3 - QUICK HORIZONTAL CALIBRATION"
                if horizontal_only
                else "PHASE 3 - PERSONAL GAZE CALIBRATION"
            )
        ),
        "HEAD STILL / KEEP THE SAME POSTURE",
        "MOVE ONLY YOUR EYES | GREEN = CAPTURE",
        f"Target: {target_label}",
        f"Step: {progress.target_index + 1}/{progress.total_targets}",
        f"Phase: {progress.phase.value}",
        progress.message,
        (
            f"Samples: {progress.accepted_samples}/"
            f"{progress.minimum_samples} minimum"
        ),
        f"Confidence: {progress.confidence:.2f}",
        f"Eyes: {'OPEN' if gaze_state.eyes_open else 'CLOSED'}",
        f"Sample gate: {_sample_gate_label(progress)}",
    ]
    if progress.error:
        lines.append(f"Error: {progress.error}")
    if (
        isinstance(progress, CalibrationProgress)
        and progress.failed
        and progress.diagnostics is not None
    ):
        diagnostics = progress.diagnostics
        if diagnostics.horizontal_means is not None:
            left, center, right = diagnostics.horizontal_means
            lines.append(
                f"Horizontal means L/C/R: {left:.6f} / {center:.6f} / {right:.6f}"
            )
        if diagnostics.horizontal_separations is not None:
            left_gap, right_gap = diagnostics.horizontal_separations
            lines.append(
                f"Horizontal gaps L-C/C-R: {left_gap:.6f} / {right_gap:.6f}"
            )
        if diagnostics.vertical_quality is not None:
            vertical = diagnostics.vertical_quality
            lines.append(
                "Vertical means U/C/D: "
                f"{vertical.up_mean:.6f} / "
                f"{vertical.center_mean:.6f} / "
                f"{vertical.down_mean:.6f}"
            )
            lines.append(
                f"Vertical quality: {vertical.status.value} - {vertical.message}"
            )
    lines.append("Cancel: q / Esc")
    if progress.failed:
        lines.append(
            "Retry failed horizontal point: r"
            if horizontal_only
            else "Repeat calibration: r"
        )

    panel_height = 30 + len(lines) * 25
    overlay = frame.copy()
    panel_right = min(frame.shape[1] - 20, 920)
    cv2.rectangle(
        overlay,
        (20, 20),
        (panel_right, 20 + panel_height),
        BLACK,
        -1,
    )
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    for index, line in enumerate(lines):
        color = WHITE
        if line.startswith("Sample gate:"):
            color = (
                GREEN
                if _is_ready_to_sample(progress)
                else YELLOW if progress.sample_valid else RED
            )
        elif line.startswith("Error:"):
            color = RED
        elif line.startswith("Target:"):
            color = CYAN
        cv2.putText(
            frame,
            line,
            (36, 52 + index * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            1,
            cv2.LINE_AA,
        )


def _draw_active_grid_panel(
    frame: np.ndarray,
    progress: CalibrationScreenProgress,
    gaze_state: GazeState,
) -> None:
    assert progress.target is not None
    max_characters = max(20, (frame.shape[1] - 60) // 8)
    grid_top, _ = _grid_vertical_bounds(frame.shape[0])
    panel_top = min(
        grid_top + 28,
        max(4, frame.shape[0] // 2 - 100),
    )
    lines = (
        (
            f"PHASE 10.5 | Target: {progress.target.value} | "
            f"Step: {progress.target_index + 1}/{progress.total_targets} | "
            f"{progress.phase.value}"
        ),
        "HEAD STILL / KEEP THE SAME POSTURE | MOVE ONLY YOUR EYES",
        (
            f"Samples: {progress.accepted_samples}/{progress.minimum_samples} | "
            f"Confidence: {progress.confidence:.2f} | "
            f"Eyes: {'OPEN' if gaze_state.eyes_open else 'CLOSED'} | "
            f"{_sample_gate_label(progress)}"
        ),
        f"{progress.message} | Cancel: q / Esc",
    )
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (20, panel_top),
        (frame.shape[1] - 20, panel_top + 86),
        BLACK,
        -1,
    )
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    for index, line in enumerate(lines):
        cv2.putText(
            frame,
            _truncate_line(line, max_characters),
            (36, panel_top + 20 + index * 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            CYAN if index == 0 else WHITE,
            1,
            cv2.LINE_AA,
        )


def _truncate_line(line: str, max_characters: int) -> str:
    if len(line) <= max_characters:
        return line
    return f"{line[: max_characters - 3]}..."


def _draw_grid_3x3(
    frame: np.ndarray,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    height, width = frame.shape[:2]
    horizontal_margin = max(40, int(width * 0.08))
    horizontal_margin = min(horizontal_margin, max(0, width // 2 - 40))
    grid_top, grid_bottom = _grid_vertical_bounds(height)
    grid_left = horizontal_margin
    grid_right = width - horizontal_margin
    xs = (
        grid_left,
        width // 2,
        grid_right,
    )
    ys = (
        grid_top,
        height // 2,
        grid_bottom,
    )

    for x in xs:
        cv2.line(
            frame,
            (x, grid_top),
            (x, grid_bottom),
            (90, 90, 90),
            1,
            cv2.LINE_AA,
        )
    for y in ys:
        cv2.line(
            frame,
            (grid_left, y),
            (grid_right, y),
            (90, 90, 90),
            1,
            cv2.LINE_AA,
        )

    points = tuple(tuple((x, y) for x in xs) for y in ys)
    for row in points:
        for point in row:
            cv2.circle(frame, point, 9, CYAN, 1, cv2.LINE_AA)
            cv2.circle(frame, point, 2, WHITE, -1, cv2.LINE_AA)
    return points


def _grid_vertical_bounds(height: int) -> tuple[int, int]:
    desired_margin = max(
        GRID_MIN_VERTICAL_MARGIN,
        int(height * GRID_VERTICAL_MARGIN_RATIO),
    )
    margin = min(desired_margin, max(0, height // 2 - 40))
    grid_top = min(margin, max(0, height - 1))
    grid_bottom = min(
        max(0, height - 1),
        max(grid_top, height - margin),
    )
    return grid_top, grid_bottom


def _draw_progress_bar(
    frame: np.ndarray,
    progress: CalibrationScreenProgress,
    *,
    show_grid_3x3: bool = False,
) -> None:
    margin = 40
    width = max(1, frame.shape[1] - margin * 2)
    if show_grid_3x3:
        _, grid_bottom = _grid_vertical_bounds(frame.shape[0])
        top = (frame.shape[0] // 2 + grid_bottom) // 2 - 9
    else:
        top = frame.shape[0] - 45
    bottom = top + 18
    filled = int(width * progress.phase_progress)
    cv2.rectangle(frame, (margin, top), (margin + width, bottom), WHITE, 1)
    if filled > 0:
        cv2.rectangle(
            frame,
            (margin, top),
            (margin + filled, bottom),
            GREEN if _is_ready_to_sample(progress) else YELLOW,
            -1,
        )


def _is_ready_to_sample(progress: CalibrationScreenProgress) -> bool:
    if isinstance(progress, GridCalibrationProgress):
        return progress.ready_to_sample
    return progress.ready_to_sample


def _sample_gate_label(progress: CalibrationScreenProgress) -> str:
    if _is_ready_to_sample(progress):
        return "READY_TO_SAMPLE"
    if not progress.sample_valid:
        return "PAUSED"
    return "STABILIZING"
