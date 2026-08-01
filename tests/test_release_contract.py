from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.config.settings import DEFAULT_FACE_LANDMARKER_MODEL
from src.vision.model_assets import (
    MIN_MODEL_SIZE_BYTES,
    ensure_face_landmarker_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALID_PAYLOAD = b"model" * (MIN_MODEL_SIZE_BYTES // 5)


class ReleaseContractTests(unittest.TestCase):
    def test_default_model_path_is_project_local(self) -> None:
        self.assertEqual(
            DEFAULT_FACE_LANDMARKER_MODEL,
            PROJECT_ROOT / "models" / "face_landmarker.task",
        )

    def test_existing_valid_model_skips_download(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "face_landmarker.task"
            model_path.write_bytes(VALID_PAYLOAD)

            with patch("src.vision.model_assets._download_with_urllib") as urllib:
                with patch("src.vision.model_assets._download_with_platform_tool") as platform:
                    ensure_face_landmarker_model(model_path)

            urllib.assert_not_called()
            platform.assert_not_called()

    def test_download_uses_temporary_path_before_replacing_destination(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "face_landmarker.task"
            model_path.write_bytes(b"old-invalid-model")

            def write_download(temporary_path: Path) -> None:
                self.assertNotEqual(temporary_path, model_path)
                self.assertEqual(temporary_path.parent, model_path.parent)
                self.assertTrue(temporary_path.name.startswith(f".{model_path.name}."))
                write_download.temporary_path = temporary_path
                temporary_path.write_bytes(VALID_PAYLOAD)

            with patch(
                "src.vision.model_assets._download_with_urllib",
                side_effect=write_download,
            ) as urllib:
                ensure_face_landmarker_model(model_path)

            self.assertEqual(model_path.read_bytes(), VALID_PAYLOAD)
            self.assertEqual(urllib.call_count, 1)
            self.assertFalse(write_download.temporary_path.exists())

    def test_failed_download_does_not_replace_existing_destination(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "face_landmarker.task"
            original = b"old-invalid-model"
            model_path.write_bytes(original)

            def write_small_download(temporary_path: Path) -> None:
                temporary_path.write_bytes(b"too small")

            with patch(
                "src.vision.model_assets._download_with_urllib",
                side_effect=write_small_download,
            ), patch(
                "src.vision.model_assets._download_with_platform_tool",
                side_effect=write_small_download,
            ):
                with self.assertRaises(RuntimeError):
                    ensure_face_landmarker_model(model_path)

            self.assertEqual(model_path.read_bytes(), original)
            self.assertEqual(list(model_path.parent.glob(f".{model_path.name}.*.download")), [])

    def test_optional_checksum_is_checked_without_network(self) -> None:
        expected_sha256 = hashlib.sha256(VALID_PAYLOAD).hexdigest()

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "face_landmarker.task"

            def write_download(temporary_path: Path) -> None:
                temporary_path.write_bytes(VALID_PAYLOAD)

            with patch(
                "src.vision.model_assets._download_with_urllib",
                side_effect=write_download,
            ):
                ensure_face_landmarker_model(model_path, expected_sha256=expected_sha256)

            self.assertEqual(model_path.read_bytes(), VALID_PAYLOAD)

    def test_checksum_mismatch_does_not_replace_existing_destination(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "face_landmarker.task"
            original = b"old-invalid-model"
            model_path.write_bytes(original)

            def write_download(temporary_path: Path) -> None:
                temporary_path.write_bytes(VALID_PAYLOAD)

            with patch(
                "src.vision.model_assets._download_with_urllib",
                side_effect=write_download,
            ), patch(
                "src.vision.model_assets._download_with_platform_tool",
                side_effect=write_download,
            ):
                with self.assertRaises(RuntimeError) as context:
                    ensure_face_landmarker_model(
                        model_path,
                        expected_sha256="0" * 64,
                    )

            self.assertIn("checksum SHA-256 inválido", str(context.exception))
            self.assertEqual(model_path.read_bytes(), original)
            self.assertEqual(
                list(model_path.parent.glob(f".{model_path.name}.*.download")),
                [],
            )

    def test_release_validation_options_reject_ambiguous_types(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "face_landmarker.task"

            with self.assertRaises(ValueError):
                ensure_face_landmarker_model(model_path, minimum_size_bytes=True)

            with self.assertRaises(ValueError):
                ensure_face_landmarker_model(
                    model_path,
                    expected_sha256=object(),  # type: ignore[arg-type]
                )

    def test_invalid_existing_model_is_rejected_without_download(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "face_landmarker.task"
            model_path.write_bytes(b"too small")

            with patch("src.vision.model_assets._download_with_urllib") as urllib:
                with self.assertRaises(FileNotFoundError):
                    ensure_face_landmarker_model(model_path, auto_download=False)

            urllib.assert_not_called()

    def test_release_metadata_documents_state_and_license(self) -> None:
        license_text = (PROJECT_ROOT / "LICENSE").read_text(encoding="utf-8")
        pyproject_text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        architecture_text = (PROJECT_ROOT / "docs" / "ARCHITECTURE.md").read_text(
            encoding="utf-8"
        )

        self.assertIn("MIT License", license_text)
        self.assertIn('license = { file = "LICENSE" }', pyproject_text)
        self.assertIn("Estado del corte C/E", readme_text)
        self.assertIn("diagnóstico/calibración", readme_text)
        self.assertIn("perfil 3×3", readme_text)
        self.assertIn("calibración 3×3 es experimental", architecture_text)


if __name__ == "__main__":
    unittest.main()
