import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gravion_trainner.gravion_local import (
    GravionLocalError,
    gravion_responder,
    load_gravion_responder,
)


class FakeModel:
    def predict(self, prompt, threshold=0.3):
        return "answer-class" if "hello" in prompt else None


class GravionLocalTests(unittest.TestCase):
    def test_responder_returns_prediction_and_fallback(self):
        respond = gravion_responder(FakeModel(), fallback="no-match")
        self.assertEqual(respond("say hello"), "answer-class")
        self.assertEqual(respond("unrelated"), "no-match")

    def test_responder_rejects_model_without_predict(self):
        with self.assertRaises(GravionLocalError):
            gravion_responder(object())

    def test_load_missing_weights_is_clear_error(self):
        with self.assertRaises(GravionLocalError):
            load_gravion_responder("/nonexistent/weights.json")

    def test_load_non_object_weights_is_clear_error(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.json"
            path.write_text(json.dumps([1, 2]), encoding="utf-8")
            with self.assertRaises(GravionLocalError):
                load_gravion_responder(path)


if __name__ == "__main__":
    unittest.main()
