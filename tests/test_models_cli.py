"""Tests for the model-store command: register, list, verify and capacity."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gravion_trainner.cli import main

WEIGHT_BYTES = b"weight-bytes"


def _weights(folder: Path, name: str = "model.gguf") -> Path:
    """Write a small weight file and return its directory."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(WEIGHT_BYTES)
    return folder


def _run(argv: list[str]) -> tuple[int, str]:
    """Run the CLI and capture what it printed."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = main(argv)
    return code, buffer.getvalue()


class RegisterTests(unittest.TestCase):
    def test_register_writes_a_manifest_next_to_the_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            weights = _weights(Path(folder) / "weights")

            code, output = _run(
                [
                    "models",
                    "--action",
                    "register",
                    "--slot",
                    "primary",
                    "--weights-dir",
                    str(weights),
                    "--parameter-count",
                    "30000000000",
                    "--quantization",
                    "Q4_K_M",
                    "--attribution",
                    "NOTICE.txt",
                ]
            )

            self.assertEqual(code, 0)
            self.assertIn("primary", output)
            manifest = json.loads((weights / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["slot"], "primary")
            self.assertEqual(manifest["parameter_count"], 30_000_000_000)
            self.assertEqual(manifest["files"][0]["bytes"], len(WEIGHT_BYTES))

    def test_register_copies_the_weights_into_the_store_when_asked(self):
        with tempfile.TemporaryDirectory() as folder:
            weights = _weights(Path(folder) / "download")
            store = Path(folder) / "store"

            code, _output = _run(
                [
                    "models",
                    "--action",
                    "register",
                    "--slot",
                    "primary",
                    "--weights-dir",
                    str(weights),
                    "--store",
                    str(store),
                    "--copy",
                ]
            )

            self.assertEqual(code, 0)
            self.assertTrue((store / "primary" / "model.gguf").is_file())
            self.assertTrue((store / "primary" / "manifest.json").is_file())

    def test_register_refuses_a_slot_name_with_a_path(self):
        with tempfile.TemporaryDirectory() as folder:
            weights = _weights(Path(folder) / "weights")

            code, _output = _run(
                [
                    "models",
                    "--action",
                    "register",
                    "--slot",
                    "../escape",
                    "--weights-dir",
                    str(weights),
                ]
            )

            self.assertEqual(code, 2)
            self.assertFalse((Path(folder) / "escape").exists())

    def test_register_needs_a_weights_directory(self):
        code, _output = _run(["models", "--action", "register", "--slot", "primary"])

        self.assertEqual(code, 2)


class StoreCommandTests(unittest.TestCase):
    def setUp(self):
        self._folder = tempfile.TemporaryDirectory()
        self.root = Path(self._folder.name)
        self.store = self.root / "store"
        self.weights = _weights(self.store / "primary")
        code, _output = _run(
            [
                "models",
                "--action",
                "register",
                "--slot",
                "primary",
                "--weights-dir",
                str(self.weights),
                "--store",
                str(self.store),
                "--parameter-count",
                "30000000000",
            ]
        )
        self.assertEqual(code, 0)

    def tearDown(self):
        self._folder.cleanup()

    def test_list_names_the_installed_slot(self):
        code, output = _run(["models", "--action", "list", "--store", str(self.store)])

        self.assertEqual(code, 0)
        self.assertIn("primary", output)
        self.assertIn("30000000000", output)

    def test_verify_reports_the_weights_as_intact(self):
        code, output = _run(["models", "--action", "verify", "--store", str(self.store)])

        self.assertEqual(code, 0)
        self.assertIn("verified", output)

    def test_verify_reports_a_missing_file(self):
        (self.weights / "model.gguf").unlink()

        code, output = _run(["models", "--action", "verify", "--store", str(self.store)])

        self.assertEqual(code, 0)
        self.assertIn("missing", output)

    def test_capacity_reports_a_verdict_for_the_machine(self):
        code, output = _run(["models", "--action", "capacity", "--store", str(self.store)])

        self.assertEqual(code, 0)
        self.assertIn("verdict", output)

    def test_an_unknown_slot_is_refused(self):
        code, _output = _run(
            ["models", "--action", "list", "--store", str(self.store), "--slot", "missing"]
        )

        self.assertEqual(code, 2)

    def test_the_report_can_be_written_to_a_file(self):
        report = self.root / "models.json"

        code, _output = _run(
            [
                "models",
                "--action",
                "list",
                "--store",
                str(self.store),
                "--output",
                str(report),
            ]
        )

        self.assertEqual(code, 0)
        payload = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(payload["slots"][0]["slot"], "primary")


if __name__ == "__main__":
    unittest.main()
