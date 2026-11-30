import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from gravion_trainner.evaluator import load_dataset


class DatasetEdgesTest(unittest.TestCase):
    def test_whitespace_variant_duplicate_id_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.jsonl"
            rows = [
                {"id": "a", "prompt": "p", "expected_contains": ["x"]},
                {"id": " a ", "prompt": "p", "expected_contains": ["x"]},
            ]
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(path)

    def test_duplicate_json_key_rejected(self):
        # A repeated key keeps only the last value under a
        # plain decode, so the earlier field would vanish
        # silently instead of failing the load.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.jsonl"
            path.write_text(
                '{"id": "a", "id": "b", "prompt": "p", "expected_contains": ["x"]}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "repeats key"):
                load_dataset(path)

    def test_internal_whitespace_duplicate_expected_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.jsonl"
            rows = [
                {"id": "a", "prompt": "p", "expected_contains": ["new york", "new  york"]},
            ]
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(path)

    def test_whitespace_variant_duplicate_expected_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.jsonl"
            rows = [
                {"id": "a", "prompt": "p", "expected_contains": ["TLS", " tls "]},
            ]
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(path)
