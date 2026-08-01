from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import DEFAULT_FACE_LANDMARKER_MODEL
from src.vision.model_assets import (
    FACE_LANDMARKER_MODEL_URL,
    MIN_MODEL_SIZE_BYTES,
    ensure_face_landmarker_model,
)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Descarga el modelo de Face Landmarker.")
    parser.add_argument(
        "--sha256",
        default=os.environ.get("FACE_LANDMARKER_MODEL_SHA256"),
        help=(
            "SHA-256 esperado (opcional); también puede configurarse con "
            "FACE_LANDMARKER_MODEL_SHA256"
        ),
    )
    parser.add_argument(
        "--min-size-bytes",
        type=int,
        default=MIN_MODEL_SIZE_BYTES,
        help=f"Tamaño mínimo aceptado (default: {MIN_MODEL_SIZE_BYTES})",
    )
    args = parser.parse_args(argv)

    ensure_face_landmarker_model(
        DEFAULT_FACE_LANDMARKER_MODEL,
        auto_download=True,
        minimum_size_bytes=args.min_size_bytes,
        expected_sha256=args.sha256,
    )
    print(f"Modelo listo: {DEFAULT_FACE_LANDMARKER_MODEL}")
    print(f"Fuente: {FACE_LANDMARKER_MODEL_URL}")


if __name__ == "__main__":
    main()
