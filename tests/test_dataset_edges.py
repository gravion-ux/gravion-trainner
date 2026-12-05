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

    def test_invisible_character_in_id_rejected(self):
        # A zero-width character in an id is invisible
        # in listings, so the id could impersonate a
        # clean id while comparing as a different case.
        # The prompt is evaluated text and may carry a
        # newline.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.jsonl"
            rows = [
                {"id": "a\u200bb", "prompt": "p", "expected_contains": ["x"]},
            ]
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invisible"):
                load_dataset(path)
            rows = [
                {"id": "a", "prompt": "line one\nline two", "expected_contains": ["x"]},
            ]
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            self.assertEqual(len(load_dataset(path)), 1)

    def test_invisible_character_in_intent_rejected(self):
        # An intent is matched across reports, so a
        # zero-width character splits one intent into
        # two groups nobody can tell apart; a clean
        # intent loads as before.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.jsonl"
            rows = [
                {"id": "a", "prompt": "p", "expected_contains": ["x"], "intent": "greet\u200bing"},
            ]
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invisible"):
                load_dataset(path)
            rows = [
                {"id": "a", "prompt": "p", "expected_contains": ["x"], "intent": "greeting"},
            ]
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            self.assertEqual(load_dataset(path)[0].intent, "greeting")

    def test_surrogate_and_separator_characters_in_id_rejected(self):
        # A lone surrogate cannot be written back as
        # UTF-8, and a line separator breaks every
        # listing the id appears in: both split one
        # case into spellings nobody can name, as a
        # zero-width character does.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.jsonl"
            for bad_id in ("a\\ud800b", "a\\u2028b", "a\\u2029b"):
                path.write_text(
                    '{"id": "%s", "prompt": "p", "expected_contains": ["x"]}' % bad_id,
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "invisible"):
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

    def test_conflicting_intent_aliases_rejected(self):
        # Two intent aliases carrying different values
        # state two intents for one case; keeping the
        # first silently would evaluate against an intent
        # the author may not have meant. Agreeing aliases
        # are one intent stated twice.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.jsonl"
            rows = [
                {"id": "a", "prompt": "p", "expected_contains": ["x"], "intent": "chat", "route": "coder"},
            ]
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "intent fields disagree"):
                load_dataset(path)
            rows = [
                {"id": "a", "prompt": "p", "expected_contains": ["x"], "intent": "chat", "module": " Chat "},
            ]
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            self.assertEqual(load_dataset(path)[0].intent, "chat")
            # The stored intent is the folded form even
            # when the first alias carries the variant
            # spelling, so agreeing aliases group as
            # one intent downstream.
            rows = [
                {"id": "a", "prompt": "p", "expected_contains": ["x"], "intent": "Web  Search", "route": "web search"},
            ]
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            self.assertEqual(load_dataset(path)[0].intent, "web search")

    def test_intent_whitespace_variants_fingerprint_alike(self):
        # The loader folds internal whitespace in intent
        # aliases, so fingerprints must too: "web  search"
        # and "web search" state one intent.
        from gravion_trainner.evaluator import EvalCase, case_fingerprint

        left = EvalCase("a", "find flights", ["x"], "web  search")
        right = EvalCase("b", "find flights", ["x"], "web search")
        self.assertEqual(case_fingerprint(left), case_fingerprint(right))

    def test_case_fingerprint_rejects_malformed_cases(self):
        # The fingerprint is public API: a non-record
        # leaked an AttributeError, a non-string prompt
        # or phrase leaked a TypeError from the
        # normaliser, and a bare-string
        # expected_contains fingerprinted its characters
        # as phrases. Each is the caller error the
        # dedupe already names.
        from gravion_trainner.evaluator import EvalCase, case_fingerprint

        for bad in (
            "not a case",
            EvalCase("a", 123, ["x"], "chat"),
            EvalCase("a", "prompt", ["x"], 123),
            EvalCase("a", "prompt", "xy", "chat"),
            EvalCase("a", "prompt", [123], "chat"),
            EvalCase("a", "prompt", [], "chat"),
        ):
            with self.assertRaises(ValueError):
                case_fingerprint(bad)

    def test_direct_case_duplicate_expected_phrases_rejected(self):
        # The loader rejects expected phrases that
        # differ only by case or spacing as one
        # expectation stated twice: a direct caller
        # building EvalCase records gets the same
        # verdict from the fingerprint and dedupe
        # instead of a silently shortened expectation.
        from gravion_trainner.evaluator import EvalCase, case_fingerprint, dedupe_cases

        bad = EvalCase("a", "prompt", ["New York", "new  york"], "chat")
        with self.assertRaisesRegex(ValueError, "duplicate phrases"):
            case_fingerprint(bad)
        with self.assertRaisesRegex(ValueError, "duplicate phrases"):
            dedupe_cases([bad])

    def test_near_duplicate_intent_whitespace_variant_deduped(self):
        # The near-duplicate intent gate folds whitespace
        # the same way, or a whitespace variant of one
        # intent lets a near-duplicate through.
        from gravion_trainner.evaluator import EvalCase, dedupe_cases

        cases = [
            EvalCase("a", "find cheap flights to delhi", ["flight"], "web search"),
            EvalCase("b", "find cheap flights to delhi please", ["flight"], "web  search"),
        ]
        kept, report = dedupe_cases(cases, near_threshold=0.5)
        self.assertEqual([c.case_id for c in kept], ["a"])
        self.assertEqual(report["removed"], 1)

    def test_non_latin_prompts_keep_distinct_fingerprints(self):
        # Tokenizing only a-z0-9 drops non-Latin words, so
        # two different prompts would fingerprint alike.
        from gravion_trainner.evaluator import EvalCase, case_fingerprint

        left = EvalCase("a", "मेरा नाम क्या है", ["x"], "chat")
        right = EvalCase("b", "तुम्हारा नाम क्या है", ["x"], "chat")
        self.assertNotEqual(case_fingerprint(left), case_fingerprint(right))

    def test_whitespace_variant_duplicate_expected_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.jsonl"
            rows = [
                {"id": "a", "prompt": "p", "expected_contains": ["TLS", " tls "]},
            ]
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(path)

    def test_deeply_nested_line_fails_as_value_error(self):
        # A dataset line nested past the decoder limit
        # must fail with the line verdict, not leak a
        # RecursionError crash past every ValueError
        # handler.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.jsonl"
            path.write_text(
                '{"id": "a", "prompt": "p", "expected_contains": ["x"], "x": '
                + "[" * 30000
                + "]" * 30000
                + "}",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Invalid JSONL on line 1"):
                load_dataset(path)
