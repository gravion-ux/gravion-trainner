import json
import sys
import types
import unittest
from unittest import mock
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

    def test_invalid_threshold_is_rejected_before_any_prediction(self):
        for threshold in (-0.1, 1.5, float("nan"), float("inf"), True, "0.3"):
            with self.assertRaises(GravionLocalError):
                gravion_responder(FakeModel(), threshold=threshold)
            with self.assertRaises(GravionLocalError):
                load_gravion_responder("/nonexistent/weights.json",
                                       threshold=threshold)

    def test_whitespace_prediction_uses_fallback(self):
        class BlankModel:
            def predict(self, prompt, threshold=0.3):
                return "   "

        respond = gravion_responder(BlankModel(), fallback="no-match")
        self.assertEqual(respond("anything"), "no-match")

    def test_prediction_failure_is_a_named_local_error(self):
        class BrokenModel:
            def predict(self, prompt, threshold=0.3):
                raise RuntimeError("weights corrupted")

        respond = gravion_responder(BrokenModel())
        with self.assertRaises(GravionLocalError):
            respond("anything")

    def test_non_string_fallback_is_rejected(self):
        with self.assertRaises(GravionLocalError):
            gravion_responder(FakeModel(), fallback=None)

    def test_bom_weights_decode_like_other_loaders(self):
        # A BOM-saved weights file must decode, as the
        # dataset, mistake and parameter loaders accept:
        # the non-object verdict proves decoding passed
        # the BOM instead of refusing the artifact.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.json"
            path.write_bytes(b"\xef\xbb\xbf[1, 2]")
            with self.assertRaises(GravionLocalError) as caught:
                load_gravion_responder(path)
            self.assertIn("object artifact", str(caught.exception))

    def test_duplicate_weights_keys_are_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.json"
            path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
            with self.assertRaises(GravionLocalError):
                load_gravion_responder(path)

    def test_wrong_shape_weights_fail_as_local_error(self):
        # A JSON object with the wrong shape passes the
        # decode checks and only fails inside the model
        # constructor: that failure must take the local
        # verdict, not leak the raw KeyError.
        package = types.ModuleType("gravion_ai")
        core = types.ModuleType("gravion_ai.core_model")

        class WrongShapeModel:
            def __init__(self, artifact, source=None):
                raise KeyError("weights")

        core.GravionCoreLocalModel = WrongShapeModel
        package.core_model = core
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.json"
            path.write_text('{"unexpected": 1}', encoding="utf-8")
            with mock.patch.dict(
                sys.modules,
                {"gravion_ai": package, "gravion_ai.core_model": core},
            ):
                with self.assertRaises(GravionLocalError) as caught:
                    load_gravion_responder(path)
            self.assertIn("cannot load weights artifact", str(caught.exception))

    def test_predict_access_and_surrogate_answers_take_local_verdict(self):
        # Regression: a predict attribute that fails to
        # load leaked its raw error past the local
        # verdict, and a lone-surrogate prediction or
        # fallback was returned as an answer no report
        # write can encode. All three name the local
        # failure instead; a clean model still answers.
        class LazyBrokenModel:
            @property
            def predict(self):
                raise RuntimeError("weights corrupted")

        with self.assertRaises(GravionLocalError):
            gravion_responder(LazyBrokenModel())

        class SurrogateModel:
            def predict(self, prompt, threshold=0.3):
                return "bad\ud800answer"

        with self.assertRaises(GravionLocalError):
            gravion_responder(SurrogateModel())("anything")
        with self.assertRaises(GravionLocalError):
            gravion_responder(FakeModel(), fallback="fb\ud800")
        with self.assertRaises(GravionLocalError):
            load_gravion_responder(
                "/nonexistent/weights.json", fallback="fb\ud800"
            )
        respond = gravion_responder(FakeModel(), fallback="no-match")
        self.assertEqual(respond("say hello"), "answer-class")

    def test_non_string_prediction_is_a_named_local_error(self):
        # Regression: a predict() answering with a number
        # or bytes was silently scored as the fallback,
        # measuring a broken model as one that merely
        # abstained. Only a string or None is an answer;
        # None and whitespace still take the fallback.
        for answer in (42, b"answer-class", ["answer-class"]):
            class WrongTypeModel:
                def predict(self, prompt, threshold=0.3):
                    return answer

            with self.assertRaises(GravionLocalError):
                gravion_responder(
                    WrongTypeModel(), fallback="no-match"
                )("anything")
        respond = gravion_responder(FakeModel(), fallback="no-match")
        self.assertEqual(respond("say hello"), "answer-class")
        self.assertEqual(respond("unrelated"), "no-match")

    def test_invisible_only_prediction_uses_fallback(self):
        # Regression: a prediction spelled only with
        # zero-width spaces, a byte-order mark, control
        # characters or a blank-rendering filler shows
        # as nothing yet strip() left it standing, so
        # it scored as a real answer instead of the
        # abstention a whitespace prediction takes.
        # Invisible characters beside visible text stay.
        for answer in ("\u200b\u200b", "\ufeff", "\x00\x01",
                       "\u2800", " \u200b "):
            class InvisibleModel:
                def predict(self, prompt, threshold=0.3):
                    return answer

            respond = gravion_responder(
                InvisibleModel(), fallback="no-match"
            )
            self.assertEqual(respond("anything"), "no-match")

        class JoinedModel:
            def predict(self, prompt, threshold=0.3):
                return "answer\u200bclass"

        respond = gravion_responder(JoinedModel(), fallback="no-match")
        self.assertEqual(respond("anything"), "answer\u200bclass")

    def test_blank_only_fallback_is_rejected(self):
        # Regression: a whitespace-only, invisible-only
        # or blank-rendering-only fallback passed
        # validation and was returned on abstention as a
        # blank answer scoring as a real response, the
        # same blank spelling a prediction already
        # refuses. Empty and visible fallbacks stay.
        for fallback in ("   ", "\u200b\u200b", "\ufeff",
                         "\u2800", " \u200b "):
            with self.assertRaisesRegex(
                GravionLocalError, "visible text"
            ):
                gravion_responder(FakeModel(), fallback=fallback)
            with self.assertRaisesRegex(
                GravionLocalError, "visible text"
            ):
                load_gravion_responder(
                    "/nonexistent/weights.json", fallback=fallback
                )
        respond = gravion_responder(FakeModel())
        self.assertEqual(respond("unrelated"), "")
        respond = gravion_responder(
            FakeModel(), fallback="no\u200bmatch"
        )
        self.assertEqual(respond("unrelated"), "no\u200bmatch")

    def test_blank_or_non_string_prompt_is_refused_before_predict(self):
        # Regression: a non-string, blank, invisible-only
        # or lone-surrogate prompt was handed straight to
        # predict(), so a lenient model silently answered
        # (or fell back on) a question that asks nothing,
        # as the endpoint client already refuses. The
        # model must not be called at all; invisible
        # characters beside visible text stay.
        calls = []

        class CountingModel:
            def predict(self, prompt, threshold=0.3):
                calls.append(prompt)
                return "answer-class"

        respond = gravion_responder(CountingModel(), fallback="no-match")
        for prompt in (None, 123, b"hello"):
            with self.assertRaisesRegex(
                GravionLocalError, "prompt must be a string"
            ):
                respond(prompt)
        for prompt in ("", "   ", "\u200b", "\ufeff", "\u2800", " \u200b "):
            with self.assertRaisesRegex(
                GravionLocalError, "visible text"
            ):
                respond(prompt)
        with self.assertRaisesRegex(GravionLocalError, "lone surrogates"):
            respond("hello\ud800")
        self.assertEqual(calls, [])
        self.assertEqual(respond("say\u200bhello"), "answer-class")
        self.assertEqual(calls, ["say\u200bhello"])

    def test_unencodable_weights_path_fails_as_local_error(self):
        # Regression: a weights path carrying a null byte
        # or a lone surrogate outside the surrogateescape
        # range took the misleading not-found verdict
        # quoting a path no report write could encode,
        # as the weights counters already refuse it,
        # while a clean missing path still reports
        # not found.
        for bad in ("a\x00b.json", "\ud800.json", "\udc00.json"):
            with self.assertRaisesRegex(
                GravionLocalError, "lone surrogates or null bytes"
            ):
                load_gravion_responder(bad)
        with self.assertRaisesRegex(
            GravionLocalError, "weights file not found"
        ):
            load_gravion_responder("/nonexistent/weights.json")

    def test_deeply_nested_weights_fail_as_local_error(self):
        # Regression: weights nested past the decoder
        # limit leaked a RecursionError instead of the
        # weights verdict every other loader gives.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.json"
            path.write_text("[" * 20000 + "]" * 20000, encoding="utf-8")
            with self.assertRaises(GravionLocalError):
                load_gravion_responder(path)


if __name__ == "__main__":
    unittest.main()
