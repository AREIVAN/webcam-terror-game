from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path

FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)

# A valid Face Landmarker task is several megabytes.  This lower bound rejects
# empty files and common truncated/error responses without pinning the release
# to one exact model size.
MIN_MODEL_SIZE_BYTES = 1_000_000
MODEL_DOWNLOAD_TIMEOUT_SECONDS = 30
_SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


def ensure_face_landmarker_model(
    model_path: Path,
    auto_download: bool = True,
    *,
    minimum_size_bytes: int = MIN_MODEL_SIZE_BYTES,
    expected_sha256: str | None = None,
) -> None:
    """Ensure that a usable Face Landmarker model exists at ``model_path``.

    The original two-argument API remains valid.  Optional release checks can
    be enabled with ``minimum_size_bytes`` and ``expected_sha256``. Downloads
    are written beside the destination and promoted with ``os.replace`` only
    after validation, so a failed download cannot leave a partial model.
    """
    model_path = Path(model_path)
    _validate_options(minimum_size_bytes, expected_sha256)

    if _is_valid_model_file(model_path, minimum_size_bytes, expected_sha256):
        return

    if not auto_download:
        raise FileNotFoundError(_missing_model_message(model_path))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    downloaders: tuple[Callable[[Path], None], ...] = (
        _download_with_urllib,
        _download_with_platform_tool,
    )

    for downloader in downloaders:
        temporary_path = _temporary_download_path(model_path)
        try:
            downloader(temporary_path)
            _validate_model_file(
                temporary_path,
                minimum_size_bytes,
                expected_sha256,
            )
            os.replace(temporary_path, model_path)
            return
        except Exception as error:
            downloader_name = getattr(downloader, "__name__", type(downloader).__name__)
            errors.append(f"{downloader_name}: {error}")
        finally:
            temporary_path.unlink(missing_ok=True)

    details = "\n".join(errors)
    raise RuntimeError(
        "No se pudo descargar un modelo MediaPipe válido.\n"
        f"{details}\n\n"
        f"{_missing_model_message(model_path)}"
    ) from None


def _validate_options(
    minimum_size_bytes: int,
    expected_sha256: str | None,
) -> None:
    if (
        not isinstance(minimum_size_bytes, int)
        or isinstance(minimum_size_bytes, bool)
        or minimum_size_bytes < 1
    ):
        raise ValueError("minimum_size_bytes debe ser mayor que cero")
    if expected_sha256 is not None and (
        not isinstance(expected_sha256, str)
        or not _SHA256_PATTERN.fullmatch(expected_sha256)
    ):
        raise ValueError("expected_sha256 debe ser un SHA-256 hexadecimal de 64 caracteres")


def _is_valid_model_file(
    model_path: Path,
    minimum_size_bytes: int,
    expected_sha256: str | None,
) -> bool:
    if not model_path.is_file():
        return False
    try:
        _validate_model_file(model_path, minimum_size_bytes, expected_sha256)
    except (OSError, ValueError):
        return False
    return True


def _validate_model_file(
    model_path: Path,
    minimum_size_bytes: int,
    expected_sha256: str | None,
) -> None:
    if not model_path.is_file():
        raise ValueError(f"no es un archivo regular: {model_path}")

    size = model_path.stat().st_size
    if size < minimum_size_bytes:
        raise ValueError(
            f"tamaño insuficiente ({size} bytes; mínimo {minimum_size_bytes})"
        )

    if expected_sha256 is not None:
        digest = _sha256(model_path)
        if digest.casefold() != expected_sha256.casefold():
            raise ValueError(
                f"checksum SHA-256 inválido ({digest}; esperado {expected_sha256})"
            )


def _sha256(model_path: Path) -> str:
    digest = hashlib.sha256()
    with model_path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _temporary_download_path(model_path: Path) -> Path:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{model_path.name}.",
        suffix=".download",
        dir=model_path.parent,
    )
    os.close(descriptor)
    return Path(temporary_name)


def _download_with_urllib(model_path: Path) -> None:
    with urllib.request.urlopen(
        FACE_LANDMARKER_MODEL_URL,
        timeout=MODEL_DOWNLOAD_TIMEOUT_SECONDS,
    ) as response:
        with model_path.open("wb") as output:
            shutil.copyfileobj(response, output)


def _download_with_platform_tool(model_path: Path) -> None:
    curl = shutil.which("curl")
    if curl:
        subprocess.run(
            [
                curl,
                "--fail",
                "--location",
                FACE_LANDMARKER_MODEL_URL,
                "--output",
                str(model_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        return

    if sys.platform.startswith("win"):
        powershell = shutil.which("powershell") or shutil.which("pwsh")
        if powershell:
            subprocess.run(
                [
                    powershell,
                    "-NoProfile",
                    "-Command",
                    "Invoke-WebRequest -Uri $args[0] -OutFile $args[1]",
                    FACE_LANDMARKER_MODEL_URL,
                    str(model_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            return

    raise RuntimeError("No hay urllib funcional, curl ni PowerShell disponibles para descargar.")


def _missing_model_message(model_path: Path) -> str:
    return (
        f"Falta el modelo o no supera la validación: {model_path}\n"
        "Descargalo con:\n"
        "  python scripts/download_models.py\n"
        "O manualmente desde:\n"
        f"  {FACE_LANDMARKER_MODEL_URL}"
    )
