import contextlib
import io
import json
import os
from decimal import Decimal
from fractions import Fraction
import socket
import sys
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from gravion_trainner.evaluator import EvalCase, OpenAICompatibleClient, load_dataset, score_output, evaluate
from gravion_trainner.parameters import count_numeric_leaves
from gravion_trainner.cli import main as trainner_main

class FakeClient:
    model = "fake-model"
    def complete(self, prompt): return "TLS provides encryption and authentication."

class TrainnerTests(unittest.TestCase):
    def test_scores_case_insensitive_contains(self):
        result = score_output("IP ADDRESS resolution", ["ip address", "DNS"])
        self.assertEqual(result["score"], 0.5)
    def test_loads_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.jsonl"
            path.write_text(json.dumps({"id":"a","prompt":"p","expected_contains":["ok"]}) + "\n")
            self.assertEqual(load_dataset(path)[0].case_id, "a")
    def test_rejects_empty_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"d.jsonl"; path.write_text("\n")
            with self.assertRaises(ValueError): load_dataset(path)
    def test_evaluate_fake_client(self):
        report=evaluate([EvalCase("tls", "explain", ["encryption", "authentication"])], FakeClient())
        self.assertEqual(report["average_score"], 1.0)
    def test_evaluate_rejects_client_without_complete(self):
        # A plain callable has no complete method: the
        # caller error must fail cleanly instead of
        # leaking an AttributeError from the scoring loop.
        with self.assertRaisesRegex(ValueError, "complete method"):
            evaluate([EvalCase("tls", "explain", ["encryption"])], lambda prompt: "x")
    def test_evaluate_names_per_case_client_failure(self):
        # One case failing must not abort the whole run:
        # a client that raises or returns a non-string
        # on one prompt scores zero for that case and
        # the failure is named, so the remaining cases
        # still measure, as one responder failing on one
        # prompt does in the dialogue cross-check.
        cases = [
            EvalCase("c1", "Say hi", ["hi"]),
            EvalCase("c2", "Say bye", ["bye"]),
            EvalCase("c3", "Say ok", ["ok"]),
        ]

        class FlakyClient:
            model = "flaky"
            def complete(self, prompt):
                if "bye" in prompt:
                    return 42
                return prompt.replace("Say ", "")

        class RaisingClient:
            model = "raising"
            def complete(self, prompt):
                if "bye" in prompt:
                    raise RuntimeError("endpoint hiccup")
                return prompt.replace("Say ", "")

        for client, failure in ((FlakyClient(), "ValueError"), (RaisingClient(), "RuntimeError")):
            report = evaluate(cases, client)
            self.assertEqual(report["average_score"], 0.6667)
            self.assertEqual(report["accuracy"]["correct"], 2)
            self.assertEqual(report["results"][1]["failure"], failure)
            self.assertEqual(report["results"][1]["score"], 0.0)
            self.assertEqual(report["results"][1]["missing"], ["bye"])
            self.assertNotIn("failure", report["results"][0])
            self.assertNotIn("failure", report["results"][2])
        # An endpoint that fails every case produced
        # nothing to measure: the run fails with the
        # client error instead of reporting all-zero
        # coverage as a model that answered nothing.
        class BrokenClient:
            model = "broken"
            def complete(self, prompt):
                raise RuntimeError("endpoint hiccup")

        with self.assertRaisesRegex(RuntimeError, "endpoint hiccup"):
            evaluate(cases, BrokenClient())
    def test_missing_dataset_has_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "Cannot read dataset"):
            load_dataset("/path/that/does/not/exist.jsonl")
    def test_rejects_non_object_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"d.jsonl"; path.write_text('[1, 2]\n')
            with self.assertRaisesRegex(ValueError, "JSON object"):
                load_dataset(path)
    def test_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"d.jsonl"
            row=json.dumps({"id":"x","prompt":"p","expected_contains":["ok"]})
            path.write_text(row+"\n"+row+"\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_dataset(path)
    def test_rejects_case_variant_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"d.jsonl"
            first=json.dumps({"id":"Case-1","prompt":"p","expected_contains":["ok"]})
            second=json.dumps({"id":"case-1","prompt":"q","expected_contains":["ok"]})
            path.write_text(first+"\n"+second+"\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_dataset(path)
    def test_missing_is_case_insensitive(self):
        result=score_output("IP ADDRESS", ["ip address", "Ip Address", "DNS"])
        self.assertEqual(result["missing"], ["DNS"])
    def test_rejects_invalid_base_url(self):
        with self.assertRaisesRegex(ValueError, r"HTTP\(S\)"):
            OpenAICompatibleClient(base_url="file:///etc/passwd", model="test")

class ModelEndpointIntegrationTests(unittest.TestCase):
    def setUp(self):
        class Handler(BaseHTTPRequestHandler):
            status = 200
            response_body = {"choices": [{"message": {"content": "local endpoint response"}}]}
            redirect_to = None
            def do_POST(self):
                # Drain the request body before responding. Closing the connection with
                # unread body bytes makes Windows reset the socket, which surfaces as a
                # ConnectionAbortedError in the client instead of the real response.
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                if self.redirect_to:
                    self.send_response(302); self.send_header("Location", self.redirect_to)
                    self.send_header("Content-Length", "0"); self.end_headers(); return
                self.send_response(self.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(json.dumps(self.response_body))))
                self.end_headers()
                self.wfile.write(json.dumps(self.response_body).encode())
            def log_message(self, *args): pass
        self.handler = Handler
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True); self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}/v1"
    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(timeout=2)
    def test_real_local_http_chat_completions_round_trip(self):
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        self.assertEqual(client.complete("hello"), "local endpoint response")
    def test_openai_multimodal_text_parts_are_joined(self):
        self.handler.response_body = {"choices": [{"message": {"content": [{"type": "text", "text": "one"}, {"type": "image", "image": "x"}, {"type": "text", "text": "two"}]}}]}
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        self.assertEqual(client.complete("hello"), "onetwo")
    def test_content_list_without_text_part_is_named_broken(self):
        # A content list carrying no text part holds no
        # answer; it must surface as a broken response
        # shape, not as an ordinary empty answer.
        self.handler.response_body = {"choices": [{"message": {"content": [{"type": "image", "image": "x"}]}}]}
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
            client.complete("hello")

    def test_truncated_or_filtered_reply_is_named_not_scored(self):
        # A reply ending on the length limit or a
        # content filter is partial text, not the
        # model's complete answer: returning it scored
        # the truncation as an ordinary response and
        # hid why it stopped. A stop finish and an
        # omitted finish reason stay accepted, as
        # compatible local runtimes may omit the field.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for finish_reason in ("length", "content_filter"):
            self.handler.response_body = {"choices": [{"finish_reason": finish_reason, "message": {"content": "partial answer"}}]}
            with self.assertRaisesRegex(RuntimeError, f"finish_reason {finish_reason}"):
                client.complete("hello")
        for body in (
            {"choices": [{"finish_reason": "stop", "message": {"content": "full answer"}}]},
            {"choices": [{"message": {"content": "full answer"}}]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "full answer")

    def test_tool_or_unknown_finish_is_named_not_scored(self):
        # A reply ending in a tool or function call, or
        # carrying an unknown, miscased, blank or
        # non-string finish value, is not a completed
        # answer even when text sits beside it: returning
        # that text scored it as the model's full
        # response. Stop, null and an omitted finish
        # reason stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for finish_reason in ("tool_calls", "function_call"):
            self.handler.response_body = {"choices": [{"finish_reason": finish_reason, "message": {"content": "text answer"}}]}
            with self.assertRaisesRegex(RuntimeError, f"finish_reason {finish_reason}"):
                client.complete("hello")
        for finish_reason in ("error", "STOP", "", 123):
            self.handler.response_body = {"choices": [{"finish_reason": finish_reason, "message": {"content": "text answer"}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected finish_reason"):
                client.complete("hello")
        for body in (
            {"choices": [{"finish_reason": "stop", "message": {"content": "full answer"}}]},
            {"choices": [{"finish_reason": None, "message": {"content": "full answer"}}]},
            {"choices": [{"message": {"content": "full answer"}}]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "full answer")

    def test_dedupe_cases_folds_each_intent_once(self):
        # The near-duplicate intent gate refolded both
        # intents for every kept/candidate pair, so the
        # fold count grew with the square of the case
        # count. Each intent now folds once, while a
        # whitespace/case variant of one intent still
        # merges as a near-duplicate and a different
        # intent still keeps its case.
        import unicodedata
        from gravion_trainner.evaluator import dedupe_cases
        cases = [
            EvalCase(f"c{i}", f"unique prompt number {i} alpha{i} beta{i}", [f"term{i}"], "Chat Intent")
            for i in range(60)
        ]
        real_normalize = unicodedata.normalize
        calls = []
        def counting(*args, **kwargs):
            calls.append(1)
            return real_normalize(*args, **kwargs)
        with patch.object(unicodedata, "normalize", counting):
            kept, _ = dedupe_cases(cases)
        self.assertEqual(len(kept), 60)
        self.assertLess(len(calls), 1500)
        kept, report = dedupe_cases([
            EvalCase("a", "explain tls encryption handshake basics", ["tls"], "Chat"),
            EvalCase("b", "explain tls encryption handshake basics please", ["tls"], " chat "),
            EvalCase("c", "explain tls encryption handshake basics please", ["tls"], "coder"),
        ], near_threshold=0.8)
        self.assertEqual([case.case_id for case in kept], ["a", "c"])
        self.assertEqual(report["duplicates"][0]["kind"], "near")

    def test_refusal_is_named_not_scored_as_empty_answer(self):
        # A refusal beside empty or null content holds
        # no answer: returning the empty string scored
        # it as an ordinary wrong answer. A blank
        # refusal field beside real content stays an
        # ordinary answer.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for content in ("", None):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": content, "refusal": "cannot help"}}]}
            with self.assertRaisesRegex(RuntimeError, "returned a refusal"):
                client.complete("hello")
        self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "refusal": "  "}}]}
        self.assertEqual(client.complete("hello"), "answer")

    def test_refusal_and_malformed_content_parts_are_not_dropped(self):
        # A refusal part beside text was dropped and
        # the text scored as the answer, and a text
        # part without text (or a part that is not an
        # object) beside text was dropped the same
        # way, scoring a partial reply as complete.
        # A blank refusal part and a non-text
        # modality part beside text stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for content in (
            [{"type": "text", "text": "one"}, {"type": "refusal", "refusal": "cannot help"}],
            [{"type": "refusal", "refusal": "cannot help"}],
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
            with self.assertRaisesRegex(RuntimeError, "returned a refusal"):
                client.complete("hello")
        for content in (
            [{"type": "text", "text": "one"}, {"type": "text", "text": 123}],
            [{"type": "text", "text": "one"}, {"type": "text"}],
            [{"type": "text", "text": "one"}, "junk"],
            [{"type": "text", "text": "one"}, {"type": "refusal"}],
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for content, expected in (
            ([{"type": "text", "text": "one"}, {"type": "refusal", "refusal": "  "}], "one"),
            ([{"type": "text", "text": "one"}, {"type": "image", "image": "x"}, {"type": "text", "text": "two"}], "onetwo"),
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
            self.assertEqual(client.complete("hello"), expected)

    def test_output_text_parts_are_read_as_answer_text(self):
        # A content part spelled output_text carries
        # answer text: ignoring it failed a reply made
        # only of such parts as having no text part and
        # dropped it beside a text part, scoring a
        # partial reply as complete. A malformed
        # output_text part is broken, not empty, and
        # image parts beside it stay ignored.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for content, expected in (
            ([{"type": "output_text", "text": "hello"}], "hello"),
            ([{"type": "text", "text": "one"}, {"type": "output_text", "text": "two"}], "onetwo"),
            ([{"type": "output_text", "text": "one"}, {"type": "image", "image": "x"}], "one"),
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
            self.assertEqual(client.complete("hello"), expected)
        for content in (
            [{"type": "text", "text": "one"}, {"type": "output_text", "text": 123}],
            [{"type": "output_text"}],
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")

    def test_non_text_refusal_field_and_typeless_parts_are_not_dropped(self):
        # A refusal field that is not text beside real
        # content was ignored, scoring a reply whose
        # refusal state cannot be read as a clean
        # answer, while a refusal part without text
        # already failed. A content part with a missing,
        # non-text or blank type beside text was dropped
        # the same way. Null or blank refusal fields and
        # named non-text modality parts stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for refusal in (123, {}, [], True, 0):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "refusal": refusal}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for message in (
            {"content": "answer", "refusal": None},
            {"content": "answer", "refusal": ""},
            {"content": "answer", "refusal": "  "},
            {"content": "answer"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            self.assertEqual(client.complete("hello"), "answer")
        for part in ({"text": "two"}, {"type": 123, "text": "two"}, {"type": None, "text": "two"}, {"type": "", "text": "two"}, {"type": "  ", "text": "two"}):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": [{"type": "text", "text": "one"}, part]}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": [{"type": "text", "text": "one"}, {"type": "audio", "audio": "x"}, {"type": "text", "text": "two"}]}}]}
        self.assertEqual(client.complete("hello"), "onetwo")

    def test_tool_call_message_is_named_not_scored(self):
        # A message carrying tool_calls or a legacy
        # function_call is tool-bound even when
        # finish_reason says stop or is omitted and text
        # sits beside the call: returning that text
        # scored it as the complete answer. Empty or
        # null call fields beside text stay accepted,
        # and malformed call fields are broken shapes.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        call = {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        for message in (
            {"content": "partial", "tool_calls": [call]},
            {"content": None, "tool_calls": [call]},
            {"content": "partial", "function_call": {"name": "f", "arguments": "{}"}},
        ):
            for finish in ("stop", None):
                choice = {"message": message}
                if finish is not None:
                    choice["finish_reason"] = finish
                self.handler.response_body = {"choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "carried a tool call"):
                    client.complete("hello")
        for message in (
            {"content": "answer", "tool_calls": []},
            {"content": "answer", "tool_calls": None},
            {"content": "answer", "function_call": None},
            {"content": "answer"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            self.assertEqual(client.complete("hello"), "answer")
        for message in (
            {"content": "answer", "tool_calls": "f"},
            {"content": "answer", "function_call": "f"},
            {"content": "answer", "function_call": {}},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")

    def test_error_payload_is_named_not_scored(self):
        # A reply carrying an error payload is a failed
        # request even when choices and text sit beside
        # it: returning that text scored the failure as
        # a clean answer, and an error-only reply failed
        # as a generic broken shape. The error payload
        # is not echoed, and a null or omitted error
        # field beside real text stays accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for body in (
            {"error": {"message": "secret failure detail"}, "choices": [{"finish_reason": "stop", "message": {"content": "answer"}}]},
            {"error": {"message": "secret failure detail"}},
            {"error": "secret failure detail", "choices": [{"finish_reason": "stop", "message": {"content": "answer"}}]},
        ):
            self.handler.response_body = body
            with self.assertRaisesRegex(RuntimeError, "returned an error") as caught:
                client.complete("hello")
            self.assertNotIn("secret failure detail", str(caught.exception))
        for body in (
            {"error": None, "choices": [{"finish_reason": "stop", "message": {"content": "answer"}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": "answer"}}]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_non_assistant_role_is_not_scored_as_answer(self):
        # Only an assistant message carries the model's
        # answer: text under a tool, user, miscased or
        # non-string role was returned and scored as the
        # model's response. The role value is not echoed,
        # and an assistant, omitted or null role beside
        # real text stays accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for role in ("tool", "user", "system", "Assistant", "", 123):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"role": role, "content": "answer"}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for message in (
            {"role": "assistant", "content": "answer"},
            {"role": None, "content": "answer"},
            {"content": "answer"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_blank_content_is_named_broken_not_empty_answer(self):
        # Blank string content, and a content list of
        # only blank text parts, carry no answer: they
        # were returned as an ordinary empty answer
        # while a textless content list already named
        # the broken shape. Padded real text, in string
        # or parts, is returned untouched.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for content in ("", "  ", [{"type": "text", "text": "  "}], [{"type": "output_text", "text": ""}]):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for content, expected in (
            ("  answer  ", "  answer  "),
            ([{"type": "text", "text": "  answer  "}], "  answer  "),
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
            self.assertEqual(client.complete("hello"), expected)

    def test_extra_choices_are_not_silently_dropped(self):
        # The request asks for one completion: a reply
        # carrying several choices was scored on the
        # first while the rest dropped silently, naming
        # no single answer. A single choice beside real
        # text stays accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        self.handler.response_body = {"choices": [
            {"index": 0, "finish_reason": "stop", "message": {"content": "first"}},
            {"index": 1, "finish_reason": "stop", "message": {"content": "second"}},
        ]}
        with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
            client.complete("hello")
        self.handler.response_body = {"choices": [{"index": 0, "finish_reason": "stop", "message": {"content": "answer"}}]}
        self.assertEqual(client.complete("hello"), "answer")

    def test_non_zero_choice_index_is_not_scored(self):
        # The sole choice of a one-completion reply is
        # index zero: a later index, or a malformed one,
        # was ignored and its text scored even though
        # the first completion is missing or the reply
        # shape cannot be read. Index zero, an omitted
        # index and a null index beside real text stay
        # accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for index in (1, -1, "0", 0.0, True, [], {}):
            self.handler.response_body = {"choices": [{"index": index, "finish_reason": "stop", "message": {"content": "answer"}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for choice in (
            {"index": 0, "finish_reason": "stop", "message": {"content": "answer"}},
            {"index": None, "finish_reason": "stop", "message": {"content": "answer"}},
            {"finish_reason": "stop", "message": {"content": "answer"}},
        ):
            self.handler.response_body = {"choices": [choice]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_response_identity_is_not_scored(self):
        # A model or object identity field present but
        # not usable text beside real content was ignored,
        # scoring a reply whose provenance cannot be read
        # under the requested model. Any non-blank identity
        # string stays accepted (endpoints canonicalise
        # model aliases), as do null and omitted fields.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"index": 0, "finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("model", "object"):
            for value in (123, "", "  ", [], {}, True):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
        for body in (
            {"model": "test-model", "object": "chat.completion", "choices": [choice]},
            {"model": "test-model-2026", "choices": [choice]},
            {"model": None, "object": None, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_message_audio_is_not_dropped(self):
        # An audio field that is not a non-empty object
        # beside real content was ignored, scoring a reply
        # whose audio state cannot be read as a clean
        # answer, while malformed call fields already
        # failed. A non-empty audio object beside text and
        # null or omitted audio fields stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for audio in ("junk", 123, [], {}, True):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "audio": audio}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for message in (
            {"content": "answer", "audio": {"id": "a1", "transcript": "answer"}},
            {"content": "answer", "audio": None},
            {"content": "answer"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_response_metadata_is_not_scored(self):
        # A response id, creation stamp or usage field
        # present but malformed beside real content was
        # ignored, scoring a reply whose provenance,
        # timing or token accounting cannot be read as a
        # clean answer. Valid, null and omitted metadata
        # beside real text stays accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"index": 0, "finish_reason": "stop", "message": {"content": "answer"}}
        for body in (
            {"id": 123, "choices": [choice]},
            {"id": "  ", "choices": [choice]},
            {"id": [], "choices": [choice]},
            {"created": "yesterday", "choices": [choice]},
            {"created": 1700000000.5, "choices": [choice]},
            {"created": True, "choices": [choice]},
            {"created": -1, "choices": [choice]},
            {"usage": "lots", "choices": [choice]},
            {"usage": [], "choices": [choice]},
            {"usage": {"prompt_tokens": "3"}, "choices": [choice]},
            {"usage": {"completion_tokens": -1}, "choices": [choice]},
            {"usage": {"total_tokens": True}, "choices": [choice]},
            {"usage": {"total_tokens": 5.0}, "choices": [choice]},
        ):
            self.handler.response_body = body
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {"id": "chatcmpl-1", "created": 1700000000, "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}, "choices": [choice]},
            {"id": None, "created": None, "usage": None, "choices": [choice]},
            {"usage": {}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_delta_beside_message_and_malformed_annotations_are_not_dropped(self):
        # A streaming delta beside the message named two
        # answer carriers and its words dropped silently,
        # and annotations that were not a list of objects
        # beside real text were ignored, scoring a reply
        # whose citation state cannot be read as clean.
        # A null or omitted delta and valid, empty, null
        # or omitted annotations stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for delta in ({"content": "other"}, "junk", {}, []):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "delta": delta, "message": {"content": "answer"}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for choice in (
            {"finish_reason": "stop", "delta": None, "message": {"content": "answer"}},
            {"finish_reason": "stop", "message": {"content": "answer"}},
        ):
            self.handler.response_body = {"choices": [choice]}
            self.assertEqual(client.complete("hello"), "answer")
        for message in (
            {"content": "answer", "annotations": "junk"},
            {"content": "answer", "annotations": [123]},
            {"content": "answer", "annotations": [{}]},
            {"content": [{"type": "text", "text": "answer", "annotations": "junk"}]},
            {"content": [{"type": "output_text", "text": "answer", "annotations": [123]}]},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for message in (
            {"content": "answer", "annotations": [{"type": "url_citation", "url_citation": {"url": "https://example.com"}}]},
            {"content": "answer", "annotations": []},
            {"content": "answer", "annotations": None},
            {"content": [{"type": "output_text", "text": "answer", "annotations": [{"type": "url_citation"}]}]},
            {"content": [{"type": "text", "text": "answer", "annotations": []}]},
            {"content": [{"type": "text", "text": "answer", "annotations": None}]},
            {"content": "answer"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_system_fingerprint_is_not_scored(self):
        # A system fingerprint present but not usable
        # text beside real content was ignored, scoring a
        # reply whose serving configuration cannot be read
        # as a clean answer, while a malformed response id
        # already failed. A non-blank fingerprint and null
        # or omitted fields stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"index": 0, "finish_reason": "stop", "message": {"content": "answer"}}
        for value in (123, "", "  ", [], {}, True):
            self.handler.response_body = {"system_fingerprint": value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {"system_fingerprint": "fp_abc123", "choices": [choice]},
            {"system_fingerprint": None, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_choice_logprobs_are_not_dropped(self):
        # A logprobs field that was not an object of token
        # probability entries beside real content was
        # ignored, scoring a reply whose probability state
        # cannot be read as a clean answer. Valid, empty,
        # null and omitted logprobs shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for logprobs in (
            "junk", 123, [], True,
            {"content": "junk"}, {"content": [123]}, {"content": [{}]},
            {"refusal": "junk"}, {"refusal": [{}]},
            {"content": [{"token": 123, "logprob": -0.5}]},
            {"content": [{"token": "a", "logprob": "high"}]},
            {"content": [{"token": "a", "logprob": True}]},
            {"content": [{"token": "a", "top_logprobs": "junk"}]},
            {"content": [{"token": "a", "top_logprobs": [{"token": "b", "logprob": "high"}]}]},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "logprobs": logprobs, "message": {"content": "answer"}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for choice in (
            {"finish_reason": "stop", "logprobs": {"content": [{"token": "answer", "logprob": -0.1, "bytes": [97], "top_logprobs": [{"token": "answer", "logprob": -0.1}]}]}, "message": {"content": "answer"}},
            {"finish_reason": "stop", "logprobs": {"content": None, "refusal": None}, "message": {"content": "answer"}},
            {"finish_reason": "stop", "logprobs": {"content": []}, "message": {"content": "answer"}},
            {"finish_reason": "stop", "logprobs": {}, "message": {"content": "answer"}},
            {"finish_reason": "stop", "logprobs": None, "message": {"content": "answer"}},
            {"finish_reason": "stop", "message": {"content": "answer"}},
        ):
            self.handler.response_body = {"choices": [choice]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_logprob_bytes_are_not_dropped(self):
        # A logprob entry whose bytes field was not a list
        # of byte values beside real content was ignored,
        # scoring a reply whose token encoding cannot be
        # read as a clean answer. Valid, empty, null and
        # omitted bytes shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for logprobs in (
            {"content": [{"token": "a", "logprob": -0.1, "bytes": "junk"}]},
            {"content": [{"token": "a", "bytes": 123}]},
            {"content": [{"token": "a", "bytes": True}]},
            {"content": [{"token": "a", "bytes": {}}]},
            {"content": [{"token": "a", "bytes": [256]}]},
            {"content": [{"token": "a", "bytes": [-1]}]},
            {"content": [{"token": "a", "bytes": [True]}]},
            {"content": [{"token": "a", "bytes": [97.0]}]},
            {"content": [{"token": "a", "bytes": ["a"]}]},
            {"content": [{"token": "a", "bytes": [None]}]},
            {"refusal": [{"token": "a", "bytes": "junk"}]},
            {"content": [{"token": "a", "top_logprobs": [{"token": "b", "bytes": "junk"}]}]},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "logprobs": logprobs, "message": {"content": "answer"}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for choice in (
            {"finish_reason": "stop", "logprobs": {"content": [{"token": "a", "logprob": -0.1, "bytes": [97, 0, 255], "top_logprobs": [{"token": "a", "bytes": [97]}]}]}, "message": {"content": "answer"}},
            {"finish_reason": "stop", "logprobs": {"content": [{"token": "a", "bytes": []}]}, "message": {"content": "answer"}},
            {"finish_reason": "stop", "logprobs": {"content": [{"token": "a", "bytes": None}]}, "message": {"content": "answer"}},
            {"finish_reason": "stop", "logprobs": {"content": [{"token": "a"}]}, "message": {"content": "answer"}},
            {"finish_reason": "stop", "message": {"content": "answer"}},
        ):
            self.handler.response_body = {"choices": [choice]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_usage_token_details_are_not_dropped(self):
        # Usage token-detail fields that were not objects
        # of non-negative counts beside real content were
        # ignored, scoring a reply whose detailed token
        # accounting cannot be read as a clean answer.
        # Valid, empty, null and omitted detail shapes
        # stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"index": 0, "finish_reason": "stop", "message": {"content": "answer"}}
        for usage in (
            {"prompt_tokens_details": "junk"},
            {"prompt_tokens_details": []},
            {"completion_tokens_details": 123},
            {"prompt_tokens_details": {"cached_tokens": "3"}},
            {"prompt_tokens_details": {"cached_tokens": -1}},
            {"prompt_tokens_details": {"audio_tokens": True}},
            {"completion_tokens_details": {"reasoning_tokens": 1.5}},
            {"completion_tokens_details": {"audio_tokens": -1}},
            {"completion_tokens_details": {"accepted_prediction_tokens": -2}},
            {"completion_tokens_details": {"rejected_prediction_tokens": "0"}},
        ):
            self.handler.response_body = {"usage": usage, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {"usage": {"prompt_tokens": 3, "prompt_tokens_details": {"cached_tokens": 2, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 1, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}}, "choices": [choice]},
            {"usage": {"prompt_tokens_details": {}, "completion_tokens_details": None}, "choices": [choice]},
            {"usage": {}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_audio_inner_fields_are_not_dropped(self):
        # Audio inner fields that were malformed beside
        # real content were ignored, scoring a reply whose
        # audio state cannot be read as a clean answer.
        # Valid, null and omitted inner fields stay
        # accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for audio in (
            {"id": 123}, {"id": "  "}, {"data": 123}, {"data": ""},
            {"transcript": 123}, {"transcript": []},
            {"expires_at": "soon"}, {"expires_at": -1},
            {"expires_at": True}, {"expires_at": 1.5},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "audio": audio}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for message in (
            {"content": "answer", "audio": {"id": "a1", "data": "AA==", "transcript": "answer", "expires_at": 1700000000}},
            {"content": "answer", "audio": {"id": None, "data": None, "transcript": None, "expires_at": None}},
            {"content": "answer", "audio": {"transcript": ""}},
            {"content": "answer", "audio": None},
            {"content": "answer"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_annotation_inner_fields_are_not_dropped(self):
        # Annotation inner fields that were malformed
        # beside real content (message-level and text
        # part-level) were ignored, scoring a reply whose
        # citation state cannot be read as a clean answer.
        # Valid, null and omitted inner fields stay
        # accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for annotations in (
            [{"type": 123}], [{"type": "  "}],
            [{"type": "url_citation", "url_citation": "junk"}],
            [{"type": "url_citation", "url_citation": {}}],
            [{"type": "url_citation", "url_citation": {"url": 123}}],
            [{"type": "url_citation", "url_citation": {"url": "https://example.com", "title": 123}}],
            [{"type": "url_citation", "url_citation": {"url": "https://example.com", "start_index": -1}}],
            [{"type": "url_citation", "url_citation": {"url": "https://example.com", "end_index": True}}],
            [{"type": "file_citation", "file_citation": {"file_id": 123}}],
            [{"type": "file_citation", "file_citation": {"file_id": "f1", "index": "0"}}],
            [{"type": "file_path", "file_path": []}],
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "annotations": annotations}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": [{"type": "output_text", "text": "answer", "annotations": [{"type": "url_citation", "url_citation": {"url": "https://example.com", "start_index": -1}}]}]}}]}
        with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
            client.complete("hello")
        for message in (
            {"content": "answer", "annotations": [{"type": "url_citation", "url_citation": {"url": "https://example.com", "title": "Example", "start_index": 0, "end_index": 6}}]},
            {"content": "answer", "annotations": [{"type": "file_citation", "file_citation": {"file_id": "f1", "filename": "a.txt", "index": 0}}]},
            {"content": "answer", "annotations": [{"type": None, "url_citation": None}]},
            {"content": [{"type": "text", "text": "answer", "annotations": [{"type": "url_citation"}]}]},
            {"content": "answer", "annotations": []},
            {"content": "answer", "annotations": None},
            {"content": "answer"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_service_tier_is_not_scored(self):
        # A service tier that was not usable text beside
        # real content was ignored, scoring a reply whose
        # serving class cannot be read as a clean answer.
        # Any non-blank tier, and a null or omitted tier,
        # stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for tier in (123, "", "  ", [], {}, True):
            self.handler.response_body = {"service_tier": tier, "choices": [{"finish_reason": "stop", "message": {"content": "answer"}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {"service_tier": "default", "choices": [{"finish_reason": "stop", "message": {"content": "answer"}}]},
            {"service_tier": "priority", "choices": [{"finish_reason": "stop", "message": {"content": "answer"}}]},
            {"service_tier": None, "choices": [{"finish_reason": "stop", "message": {"content": "answer"}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": "answer"}}]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_media_part_inner_fields_are_not_dropped(self):
        # Known media and file content parts whose carrier
        # or inner fields were malformed beside real text
        # were dropped silently, scoring a reply whose
        # modality state cannot be read as a clean answer.
        # Valid, null and omitted inner fields, and unknown
        # named part types, stay accepted beside text.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for part in (
            {"type": "image_url", "image_url": "junk"},
            {"type": "image_url", "image_url": {}},
            {"type": "image_url", "image_url": {"url": 123}},
            {"type": "image_url", "image_url": {"url": "  "}},
            {"type": "image_url", "image_url": {"url": "https://example.com/x.png", "detail": 123}},
            {"type": "input_audio", "input_audio": []},
            {"type": "input_audio", "input_audio": {"data": 123, "format": "wav"}},
            {"type": "input_audio", "input_audio": {"data": "AA==", "format": ""}},
            {"type": "file", "file": "junk"},
            {"type": "file", "file": {"file_id": 123}},
            {"type": "file", "file": {"file_data": 123, "filename": "a.txt"}},
            {"type": "file", "file": {"file_data": "AA==", "filename": 123}},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": [{"type": "text", "text": "answer"}, part]}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for part in (
            {"type": "image_url", "image_url": {"url": "https://example.com/x.png", "detail": "auto"}},
            {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}},
            {"type": "file", "file": {"file_id": "f1"}},
            {"type": "file", "file": {"file_data": "AA==", "filename": "a.txt"}},
            {"type": "image_url", "image_url": {"url": None, "detail": None}},
            {"type": "image_url", "image_url": None},
            {"type": "image_url"},
            {"type": "image", "image": "x"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": [{"type": "text", "text": "answer"}, part]}}]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_reasoning_content_is_not_dropped(self):
        # A reasoning field that was not text beside real
        # content was dropped silently, scoring a reply
        # whose reasoning state cannot be read as a clean
        # answer. Any text (even empty), and a null or
        # omitted field, stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for value in (123, 1.5, [], {}, True):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "reasoning_content": value}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for message in (
            {"content": "answer", "reasoning_content": "thinking"},
            {"content": "answer", "reasoning_content": ""},
            {"content": "answer", "reasoning_content": None},
            {"content": "answer"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_message_name_is_not_dropped(self):
        # A message name that was not usable text beside
        # real content was dropped silently, scoring a
        # reply whose speaker cannot be read as a clean
        # answer. Any non-blank name, and a null or
        # omitted name, stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for value in (123, "", "  ", [], {}, True):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "name": value}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for message in (
            {"content": "answer", "name": "assistant-name"},
            {"content": "answer", "name": None},
            {"content": "answer"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_reasoning_alias_is_not_dropped(self):
        # A reasoning alias that was not text beside real
        # content was dropped silently, scoring a reply
        # whose reasoning state cannot be read as a clean
        # answer. Any text (even empty), and a null or
        # omitted field, stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for value in (123, 1.5, [], {}, True):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "reasoning": value}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for message in (
            {"content": "answer", "reasoning": "thinking"},
            {"content": "answer", "reasoning": ""},
            {"content": "answer", "reasoning": None},
            {"content": "answer"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_tool_call_id_is_not_dropped(self):
        # A tool call identity that was not usable text
        # beside real content was dropped silently,
        # scoring a reply whose call cannot be traced as
        # a clean answer. Any non-blank identity, and a
        # null or omitted field, stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for value in (123, "", "  ", [], {}, True):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "tool_call_id": value}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for message in (
            {"content": "answer", "tool_call_id": "call_123"},
            {"content": "answer", "tool_call_id": None},
            {"content": "answer"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_reasoning_details_are_not_dropped(self):
        # Reasoning details that were not a list of
        # non-empty objects beside real content were
        # dropped silently, scoring a reply whose
        # reasoning state cannot be read as a clean
        # answer. A list of detail objects, an empty
        # list, and a null or omitted field stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for value in (123, "thinking", {}, True, [123], [[]], [{}]):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "reasoning_details": value}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for message in (
            {"content": "answer", "reasoning_details": [{"type": "reasoning.text", "text": "thinking"}]},
            {"content": "answer", "reasoning_details": []},
            {"content": "answer", "reasoning_details": None},
            {"content": "answer"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_native_finish_reason_is_not_dropped(self):
        # A native finish reason that was not usable
        # text beside real content was dropped silently,
        # scoring a reply whose stopping state cannot be
        # read as a clean answer. Any non-blank provider
        # spelling, and a null or omitted field, stay
        # accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for value in (123, "", "  ", [], {}, True):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "native_finish_reason": value, "message": {"content": "answer"}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for choice in (
            {"finish_reason": "stop", "native_finish_reason": "end_turn", "message": {"content": "answer"}},
            {"finish_reason": "stop", "native_finish_reason": None, "message": {"content": "answer"}},
            {"finish_reason": "stop", "message": {"content": "answer"}},
        ):
            self.handler.response_body = {"choices": [choice]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_thinking_is_not_dropped(self):
        # A thinking field that was not text beside real
        # content was dropped silently, scoring a reply
        # whose thinking state cannot be read as a clean
        # answer. Any text including empty, and a null or
        # omitted field, stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for value in (123, [], {}, True):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "thinking": value}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for message in (
            {"content": "answer", "thinking": "pondering"},
            {"content": "answer", "thinking": ""},
            {"content": "answer", "thinking": None},
            {"content": "answer"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_stop_reason_is_not_dropped(self):
        # A stop reason that was not usable text beside
        # real content was dropped silently, scoring a
        # reply whose stopping state cannot be read as a
        # clean answer. Any non-blank provider spelling,
        # and a null or omitted field, stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for value in (123, "", "  ", [], {}, True):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "stop_reason": value, "message": {"content": "answer"}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for choice in (
            {"finish_reason": "stop", "stop_reason": "end_turn", "message": {"content": "answer"}},
            {"finish_reason": "stop", "stop_reason": None, "message": {"content": "answer"}},
            {"finish_reason": "stop", "message": {"content": "answer"}},
        ):
            self.handler.response_body = {"choices": [choice]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citations_are_not_dropped(self):
        # Citations that were not a list of non-blank
        # text or non-empty objects with readable inner
        # fields beside real content were dropped
        # silently, scoring a reply whose citation state
        # cannot be read as a clean answer. Citation
        # text or objects, an empty list, and a null or
        # omitted field stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for value in (
            123, "x", {}, True,
            [123], [""], ["  "], [{}], [[]], [None], [True],
            [{"url": 123}], [{"url": "  "}], [{"title": 123}],
            [{"type": 123}], [{"file_id": []}],
            [{"start_index": -1}], [{"end_index": "6"}],
            [{"index": True}], [{"url_citation": {}}],
            [{"url_citation": {"url": 123}}],
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "citations": value}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for message in (
            {"content": "answer", "citations": ["https://example.com"]},
            {"content": "answer", "citations": [{"url": "https://example.com", "title": "Example", "start_index": 0, "end_index": 6}]},
            {"content": "answer", "citations": [{"type": "url_citation", "url_citation": {"url": "https://example.com"}}]},
            {"content": "answer", "citations": [{"title": ""}]},
            {"content": "answer", "citations": [{"url": None, "title": None, "index": None}]},
            {"content": "answer", "citations": []},
            {"content": "answer", "citations": None},
            {"content": "answer"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_choice_text_is_not_dropped(self):
        # A legacy choice text field that was not text
        # beside real content was dropped silently,
        # scoring a reply whose answer state cannot be
        # read as a clean answer. Any text including
        # empty, and a null or omitted field, stay
        # accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for value in (123, [], {}, True):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "text": value, "message": {"content": "answer"}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for choice in (
            {"finish_reason": "stop", "text": "answer", "message": {"content": "answer"}},
            {"finish_reason": "stop", "text": "", "message": {"content": "answer"}},
            {"finish_reason": "stop", "text": None, "message": {"content": "answer"}},
            {"finish_reason": "stop", "message": {"content": "answer"}},
        ):
            self.handler.response_body = {"choices": [choice]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_reasoning_details_inner_fields_are_not_dropped(self):
        # Reasoning detail objects whose inner fields
        # were malformed beside real content were dropped
        # silently, scoring a reply whose reasoning state
        # cannot be read as a clean answer. Valid, null
        # and omitted inner fields and unknown extra
        # fields stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for value in (
            [{"type": 123, "text": "thinking"}],
            [{"type": "", "text": "thinking"}],
            [{"type": "  ", "text": "thinking"}],
            [{"type": "reasoning.text", "text": 123}],
            [{"type": "reasoning.summary", "summary": []}],
            [{"type": "reasoning.encrypted", "data": {}}],
            [{"type": "reasoning.text", "text": "t", "id": ""}],
            [{"type": "reasoning.text", "text": "t", "format": 123}],
            [{"type": "reasoning.text", "text": "t", "signature": True}],
            [{"type": "reasoning.text", "text": "t", "index": -1}],
            [{"type": "reasoning.text", "text": "t", "index": "0"}],
            [{"type": "reasoning.text", "text": "t", "index": True}],
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "reasoning_details": value}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for message in (
            {"content": "answer", "reasoning_details": [{"type": "reasoning.text", "text": "thinking", "id": "r1", "format": "plain", "signature": "sig", "index": 0}]},
            {"content": "answer", "reasoning_details": [{"type": "reasoning.summary", "summary": "short"}]},
            {"content": "answer", "reasoning_details": [{"type": "reasoning.encrypted", "data": "blob"}]},
            {"content": "answer", "reasoning_details": [{"text": "thinking"}]},
            {"content": "answer", "reasoning_details": [{"type": "reasoning.text"}]},
            {"content": "answer", "reasoning_details": [{"type": None, "text": None, "index": None}]},
            {"content": "answer", "reasoning_details": [{"type": "reasoning.text", "text": "", "extra": {"x": 1}}]},
            {"content": "answer", "reasoning_details": []},
            {"content": "answer", "reasoning_details": None},
            {"content": "answer"},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "message": message}]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_legacy_logprobs_inner_fields_are_not_dropped(self):
        # Legacy logprobs parallel lists whose values
        # were malformed beside real content were dropped
        # silently, scoring a reply whose probability
        # state cannot be read as a clean answer. Valid
        # lists, null entries naming no probability,
        # empty lists, and null or omitted fields stay
        # accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for value in (
            {"tokens": "abc"},
            {"tokens": [123]},
            {"tokens": [None]},
            {"token_logprobs": "x"},
            {"token_logprobs": ["x"]},
            {"token_logprobs": [True]},
            {"top_logprobs": [123]},
            {"top_logprobs": [{"a": "x"}]},
            {"top_logprobs": [{"a": True}]},
            {"text_offset": "0"},
            {"text_offset": [-1]},
            {"text_offset": ["0"]},
            {"text_offset": [True]},
        ):
            self.handler.response_body = {"choices": [{"finish_reason": "stop", "logprobs": value, "message": {"content": "answer"}}]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for choice in (
            {"finish_reason": "stop", "logprobs": {"tokens": ["a", "b"], "token_logprobs": [None, -0.1], "top_logprobs": [None, {"b": -0.1}], "text_offset": [0, 1]}, "message": {"content": "answer"}},
            {"finish_reason": "stop", "logprobs": {"tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": []}, "message": {"content": "answer"}},
            {"finish_reason": "stop", "logprobs": {"tokens": None, "token_logprobs": None, "top_logprobs": None, "text_offset": None}, "message": {"content": "answer"}},
            {"finish_reason": "stop", "logprobs": {"extra": {"x": 1}}, "message": {"content": "answer"}},
            {"finish_reason": "stop", "logprobs": None, "message": {"content": "answer"}},
            {"finish_reason": "stop", "message": {"content": "answer"}},
        ):
            self.handler.response_body = {"choices": [choice]}
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_usage_input_output_fields_are_not_dropped(self):
        # Usage input/output token counts and token-detail
        # fields that were malformed beside real content
        # were ignored, scoring a reply whose token
        # accounting cannot be read as a clean answer.
        # Valid, empty, null, omitted and unknown-extra
        # shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"index": 0, "finish_reason": "stop", "message": {"content": "answer"}}
        for usage in (
            {"input_tokens": "3"},
            {"input_tokens": -1},
            {"output_tokens": True},
            {"output_tokens": 2.0},
            {"input_tokens_details": "junk"},
            {"input_tokens_details": []},
            {"output_tokens_details": 123},
            {"input_token_details": "junk"},
            {"output_token_details": []},
            {"input_tokens_details": {"cached_tokens": "2"}},
            {"input_tokens_details": {"audio_tokens": -1}},
            {"input_token_details": {"cache_read_tokens": True}},
            {"output_tokens_details": {"reasoning_tokens": 1.5}},
            {"output_tokens_details": {"text_tokens": -1}},
            {"output_token_details": {"reasoning_tokens": "1"}},
        ):
            self.handler.response_body = {"usage": usage, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {"usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5, "input_tokens_details": {"cached_tokens": 2, "audio_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 1}}, "choices": [choice]},
            {"usage": {"input_token_details": {"cached_tokens": 1}, "output_token_details": {"reasoning_tokens": 0}}, "choices": [choice]},
            {"usage": {"input_tokens": None, "output_tokens": None, "input_tokens_details": {"cached_tokens": None}, "output_tokens_details": None}, "choices": [choice]},
            {"usage": {"input_tokens_details": {}, "extra": {"x": 1}}, "choices": [choice]},
            {"usage": {}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_filter_and_finish_details_are_not_dropped(self):
        # Choice and prompt filter results and choice
        # finish details whose inner fields were
        # malformed beside real content were ignored,
        # scoring a reply whose safety or stopping state
        # cannot be read as a clean answer. Valid, empty,
        # null, omitted and unknown-extra shapes stay
        # accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for body in (
            {"choices": [{**choice, "content_filter_results": "junk"}]},
            {"choices": [{**choice, "content_filter_results": []}]},
            {"choices": [{**choice, "content_filter_results": {"hate": "junk"}}]},
            {"choices": [{**choice, "content_filter_results": {"hate": {"filtered": "yes"}}}]},
            {"choices": [{**choice, "content_filter_results": {"violence": {"severity": 123}}}]},
            {"choices": [{**choice, "content_filter_results": {"violence": {"severity": "  "}}}]},
            {"choices": [{**choice, "content_filter_results": {"jailbreak": {"detected": "no"}}}]},
            {"choices": [{**choice, "content_filter_results": {"protected_material_code": {"citation": "junk"}}}]},
            {"choices": [{**choice, "content_filter_results": {"protected_material_code": {"citation": {"URL": 123}}}}]},
            {"choices": [{**choice, "content_filter_results": {"error": "junk"}}]},
            {"choices": [{**choice, "content_filter_results": {"error": {"code": [], "message": "x"}}}]},
            {"prompt_filter_results": "junk", "choices": [choice]},
            {"prompt_filter_results": [123], "choices": [choice]},
            {"prompt_filter_results": [{}], "choices": [choice]},
            {"prompt_filter_results": [{"prompt_index": "0"}], "choices": [choice]},
            {"prompt_filter_results": [{"prompt_index": -1}], "choices": [choice]},
            {"prompt_filter_results": [{"prompt_index": True}], "choices": [choice]},
            {"prompt_filter_results": [{"prompt_index": 0, "content_filter_results": "junk"}], "choices": [choice]},
            {"prompt_filter_results": [{"prompt_index": 0, "content_filter_results": {"sexual": {"filtered": 1}}}], "choices": [choice]},
            {"choices": [{**choice, "finish_details": "junk"}]},
            {"choices": [{**choice, "finish_details": []}]},
            {"choices": [{**choice, "finish_details": {"type": 123}}]},
            {"choices": [{**choice, "finish_details": {"reason": "  "}}]},
            {"choices": [{**choice, "finish_details": {"stop_reason": []}}]},
            {"choices": [{**choice, "finish_details": {"filtered": "yes"}}]},
            {"choices": [{**choice, "finish_details": {"truncated": 0}}]},
        ):
            self.handler.response_body = body
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {"choices": [{**choice, "content_filter_results": {"hate": {"filtered": False, "severity": "safe"}, "jailbreak": {"filtered": False, "detected": False}, "protected_material_code": {"filtered": False, "detected": False, "citation": {"URL": "https://example.com", "license": "MIT"}}}}]},
            {"prompt_filter_results": [{"prompt_index": 0, "content_filter_results": {"violence": {"filtered": False, "severity": "safe"}}}], "choices": [choice]},
            {"choices": [{**choice, "finish_details": {"type": "stop", "reason": "stop", "filtered": False, "truncated": False}}]},
            {"prompt_filter_results": [], "choices": [{**choice, "content_filter_results": {}, "finish_details": {}}]},
            {"prompt_filter_results": None, "choices": [{**choice, "content_filter_results": None, "finish_details": None}]},
            {"prompt_filter_results": [{"prompt_index": None, "content_filter_results": None, "extra": {"x": 1}}], "choices": [{**choice, "content_filter_results": {"hate": None, "extra_category": {"anything": 1}}, "finish_details": {"type": None, "extra": {"x": 1}}}]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_thinking_blocks_are_not_dropped(self):
        # Thinking blocks whose shape or inner fields were
        # malformed beside real content were ignored,
        # scoring a reply whose thinking state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        def body(blocks):
            return {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "thinking_blocks": blocks}}]}
        for blocks in (
            "junk", [123], [{}],
            [{"type": 123, "thinking": "x"}],
            [{"type": "  ", "thinking": "x"}],
            [{"type": "thinking", "thinking": 123}],
            [{"type": "thinking", "thinking": "x", "signature": 123}],
            [{"type": "thinking", "thinking": "x", "signature": "  "}],
            [{"type": "redacted_thinking", "data": []}],
        ):
            self.handler.response_body = body(blocks)
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for blocks in (
            [{"type": "thinking", "thinking": "x", "signature": "sig"}],
            [{"type": "redacted_thinking", "data": "blob"}],
            [{"type": None, "thinking": "", "signature": None, "extra": {"x": 1}}],
            [], None,
        ):
            self.handler.response_body = body(blocks)
            self.assertEqual(client.complete("hello"), "answer")
        self.handler.response_body = {"choices": [{"message": {"content": "answer"}}]}
        self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_usage_cost_fields_are_not_dropped(self):
        # Usage cost, flag, breakdown, server-tool and
        # cache-creation fields whose shapes were malformed
        # beside real content were ignored, scoring a reply
        # whose cost state cannot be read as a clean answer.
        # Valid, empty, null, omitted and unknown-extra
        # shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for usage in (
            {"cost": "x"}, {"cost": -1}, {"cost": True},
            {"is_byok": "yes"}, {"is_byok": 1},
            {"cost_details": "junk"},
            {"cost_details": {"upstream_inference_cost": "x"}},
            {"cost_details": {"upstream_inference_prompt_cost": -0.5}},
            {"cost_details": {"upstream_inference_completions_cost": True}},
            {"server_tool_use": "junk"},
            {"server_tool_use": {"web_search_requests": "x"}},
            {"server_tool_use": {"web_fetch_requests": -1}},
            {"cache_creation": []},
            {"cache_creation": {"ephemeral_5m_input_tokens": 1.5}},
            {"cache_creation": {"ephemeral_1h_input_tokens": True}},
        ):
            self.handler.response_body = {"usage": usage, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for usage in (
            {"cost": 0, "is_byok": False,
             "cost_details": {"upstream_inference_cost": 0.001, "upstream_inference_prompt_cost": 0, "upstream_inference_completions_cost": 0.001},
             "server_tool_use": {"web_search_requests": 0, "web_fetch_requests": 2},
             "cache_creation": {"ephemeral_5m_input_tokens": 10, "ephemeral_1h_input_tokens": 0}},
            {"cost": None, "is_byok": None, "cost_details": None, "server_tool_use": None, "cache_creation": None},
            {"cost_details": {}, "server_tool_use": {}, "cache_creation": {}, "extra": {"x": 1}},
            {},
        ):
            self.handler.response_body = {"usage": usage, "choices": [choice]}
            self.assertEqual(client.complete("hello"), "answer")
        self.handler.response_body = {"choices": [choice]}
        self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_response_provenance_fields_are_not_dropped(self):
        # Routing provenance fields whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose serving route cannot be
        # read as a clean answer. Valid, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("provider", "request_id", "generation_id"):
            for value in (123, "  ", [], {}):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
        for body in (
            {"provider": "route-a", "request_id": "req-1", "generation_id": "gen-1", "choices": [choice]},
            {"provider": None, "request_id": None, "generation_id": None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_message_images_are_not_dropped(self):
        # Message images whose shape or inner fields were
        # malformed beside real content were ignored,
        # scoring a reply whose image state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        def body(images):
            return {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "images": images}}]}
        for images in (
            "junk", [123], [{}],
            [{"type": 123, "image_url": {"url": "data:x"}}],
            [{"type": "  ", "image_url": {"url": "data:x"}}],
            [{"type": "image_url", "image_url": "junk"}],
            [{"type": "image_url", "image_url": {}}],
            [{"type": "image_url", "image_url": {"url": 123}}],
            [{"type": "image_url", "image_url": {"url": "  "}}],
        ):
            self.handler.response_body = body(images)
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for images in (
            [{"type": "image_url", "image_url": {"url": "data:x"}}],
            [{"type": None, "image_url": None, "extra": {"x": 1}}],
            [{"image_url": {"url": None, "extra": 1}}],
            [], None,
        ):
            self.handler.response_body = body(images)
            self.assertEqual(client.complete("hello"), "answer")
        self.handler.response_body = {"choices": [{"message": {"content": "answer"}}]}
        self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_choice_stop_sequence_is_not_dropped(self):
        # A choice stop_sequence whose shape was
        # malformed beside real content was ignored,
        # scoring a reply whose stopping trigger cannot
        # be read as a clean answer. Valid, empty,
        # whitespace, null, omitted and unknown-extra
        # shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        def body(value):
            return {"choices": [{"finish_reason": "stop", "stop_sequence": value, "message": {"content": "answer"}}]}
        for value in (123, [], {}, True):
            self.handler.response_body = body(value)
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for value in ("END", "", "  ", "\n\n", None):
            self.handler.response_body = body(value)
            self.assertEqual(client.complete("hello"), "answer")
        self.handler.response_body = {"choices": [{"finish_reason": "stop", "extra": {"x": 1}, "message": {"content": "answer"}}]}
        self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_response_metadata_is_not_dropped(self):
        # Top-level metadata whose shape was malformed
        # beside real content was ignored, scoring a
        # reply whose attached state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for value in ("junk", 123, [], True):
            self.handler.response_body = {"metadata": value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {"metadata": {"trace": "t-1", "extra": {"x": 1}}, "choices": [choice]},
            {"metadata": {}, "choices": [choice]},
            {"metadata": None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_choice_and_message_metadata_are_not_dropped(self):
        # Choice-level and message-level metadata whose
        # shape was malformed beside real content was
        # ignored, scoring a reply whose attached state
        # cannot be read as a clean answer. Valid,
        # empty, null, omitted and unknown-extra shapes
        # stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        for value in ("junk", 123, [], True, 1.5):
            for body in (
                {"choices": [{"finish_reason": "stop", "metadata": value, "message": {"content": "answer"}}]},
                {"choices": [{"finish_reason": "stop", "message": {"content": "answer", "metadata": value}}]},
            ):
                self.handler.response_body = body
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
        for body in (
            {"choices": [{"finish_reason": "stop", "metadata": {"trace": "t-1", "extra": {"x": 1}}, "message": {"content": "answer", "metadata": {"k": [1]}}}]},
            {"choices": [{"finish_reason": "stop", "metadata": {}, "message": {"content": "answer", "metadata": {}}}]},
            {"choices": [{"finish_reason": "stop", "metadata": None, "extra": {"x": 1}, "message": {"content": "answer", "metadata": None}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": "answer"}}]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_warnings_and_matched_stop_are_not_dropped(self):
        # Top-level warnings and a choice matched_stop
        # whose shapes were malformed beside real
        # content were ignored, scoring a reply whose
        # warning or stopping state cannot be read as a
        # clean answer. Valid, empty, null, omitted and
        # unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for value in ("junk", 123, {}, True, [123], [[]], [{}], [""], ["  "], [None], [{"message": 123}], [{"message": " "}], [{"type": 123}], [{"code": []}], [{"code": -1}], [{"code": True}]):
            self.handler.response_body = {"warnings": value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {"warnings": ["slow"], "choices": [choice]},
            {"warnings": [{"message": "slow", "code": "w1", "extra": {"x": 1}}], "choices": [choice]},
            {"warnings": [{"message": "slow", "type": "perf", "code": 7}], "choices": [choice]},
            {"warnings": [{"code": 0}], "choices": [choice]},
            {"warnings": [], "choices": [choice]},
            {"warnings": None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
        def matched(value):
            return {"choices": [{"finish_reason": "stop", "matched_stop": value, "message": {"content": "answer"}}]}
        for value in (-1, True, 1.5, [], {}):
            self.handler.response_body = matched(value)
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for value in ("END", "", "  ", "\n\n", 0, 123, None):
            self.handler.response_body = matched(value)
            self.assertEqual(client.complete("hello"), "answer")
        self.handler.response_body = {"choices": [{"finish_reason": "stop", "extra": {"x": 1}, "message": {"content": "answer"}}]}
        self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_token_ids_and_prompt_logprobs_are_not_dropped(self):
        # A choice token_ids list and top-level
        # prompt_logprobs whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose token or probability state cannot
        # be read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        def with_token_ids(value):
            return {"choices": [{"finish_reason": "stop", "token_ids": value, "message": {"content": "answer"}}]}
        for value in ("junk", 123, {}, True, ["a"], [-1], [True], [1.5], [None]):
            self.handler.response_body = with_token_ids(value)
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for value in ([1, 2, 3], [0], [], None):
            self.handler.response_body = with_token_ids(value)
            self.assertEqual(client.complete("hello"), "answer")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for value in ("junk", 123, {}, True, [123], ["x"], [[]], [True], [{"1": 123}], [{"1": {"logprob": "x"}}], [{"1": {"logprob": True}}], [{"1": {"rank": -1}}], [{"1": {"rank": True}}], [{"1": {"decoded_token": 123}}]):
            self.handler.response_body = {"prompt_logprobs": value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {"prompt_logprobs": [None, {"1": {"logprob": -0.5, "rank": 1, "decoded_token": "a", "extra": {"x": 1}}}], "choices": [choice]},
            {"prompt_logprobs": [{"1": {}}], "choices": [choice]},
            {"prompt_logprobs": [{}], "choices": [choice]},
            {"prompt_logprobs": [None], "choices": [choice]},
            {"prompt_logprobs": [], "choices": [choice]},
            {"prompt_logprobs": None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_timings_and_citations_are_not_dropped(self):
        # Top-level timings and citations whose shapes
        # were malformed beside real content were
        # ignored, scoring a reply whose timing or
        # citation state cannot be read as a clean
        # answer. Valid, empty, null, omitted and
        # unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for value in ("junk", 123, [], True, {"prompt_n": -1}, {"prompt_n": True}, {"prompt_n": 1.5}, {"predicted_n": "x"}, {"cache_n": None, "prompt_ms": "x"}, {"prompt_ms": -1}, {"predicted_per_second": True}, {"draft_n_accepted": -1}):
            self.handler.response_body = {"timings": value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {"timings": {"cache_n": 0, "prompt_n": 10, "prompt_ms": 12.5, "prompt_per_token_ms": 1.25, "prompt_per_second": 800, "predicted_n": 5, "predicted_ms": 20, "predicted_per_token_ms": 4.0, "predicted_per_second": 250.0, "extra": {"x": 1}}, "choices": [choice]},
            {"timings": {"prompt_n": None, "prompt_ms": None}, "choices": [choice]},
            {"timings": {}, "choices": [choice]},
            {"timings": None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"title": 123}], [{"start_index": -1}], [{"url_citation": "junk"}]):
            self.handler.response_body = {"citations": value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {"citations": ["https://example.com"], "choices": [choice]},
            {"citations": [{"url": "https://example.com", "title": "Example", "start_index": 0, "end_index": 6, "extra": {"x": 1}}], "choices": [choice]},
            {"citations": [{"title": ""}], "choices": [choice]},
            {"citations": [{"url": None, "title": None, "index": None}], "choices": [choice]},
            {"citations": [], "choices": [choice]},
            {"citations": None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_results_and_sources_are_not_dropped(self):
        # Top-level search_results and sources whose
        # shapes were malformed beside real content
        # were ignored, scoring a reply whose evidence
        # state cannot be read as a clean answer.
        # Valid, empty, null, omitted and unknown-extra
        # shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("search_results", "sources"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_references_and_retrieval_results_are_not_dropped(self):
        # Top-level references and retrieval_results whose
        # shapes were malformed beside real content were
        # ignored, scoring a reply whose evidence state
        # cannot be read as a clean answer. Valid, empty,
        # null, omitted and unknown-extra shapes stay
        # accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("references", "retrieval_results"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_annotations_and_documents_are_not_dropped(self):
        # Top-level annotations and documents whose
        # shapes were malformed beside real content were
        # ignored, scoring a reply whose evidence state
        # cannot be read as a clean answer. Valid, empty,
        # null, omitted and unknown-extra shapes stay
        # accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("annotations", "documents"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_and_web_search_results_are_not_dropped(self):
        # Top-level grounding and web_search_results whose
        # shapes were malformed beside real content were
        # ignored, scoring a reply whose evidence state
        # cannot be read as a clean answer. Valid, empty,
        # null, omitted and unknown-extra shapes stay
        # accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("grounding", "web_search_results"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_evidence_and_context_are_not_dropped(self):
        # Top-level evidence and context whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("evidence", "context"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_retrieved_documents_and_chunks_are_not_dropped(self):
        # Top-level retrieved_documents and chunks whose
        # shapes were malformed beside real content were
        # ignored, scoring a reply whose evidence state
        # cannot be read as a clean answer. Valid, empty,
        # null, omitted and unknown-extra shapes stay
        # accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("retrieved_documents", "chunks"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_passages_and_grounding_metadata_are_not_dropped(self):
        # Top-level passages and grounding_metadata whose
        # shapes were malformed beside real content were
        # ignored, scoring a reply whose evidence state
        # cannot be read as a clean answer. Valid, empty,
        # null, omitted and unknown-extra shapes stay
        # accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {"passages": value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {"passages": ["https://example.com"], "choices": [choice]},
            {"passages": [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {"passages": [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {"passages": [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {"passages": [], "choices": [choice]},
            {"passages": None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
        for value in ("junk", 123, [], True, ["x"], {"web_search_queries": "junk"}, {"web_search_queries": [123]}, {"web_search_queries": [""]}, {"grounding_chunks": "junk"}, {"grounding_chunks": [123]}, {"grounding_chunks": [""]}, {"grounding_chunks": [{}]}, {"grounding_chunks": [{"url": 123}]}, {"grounding_chunks": [{"score": -1}]}, {"grounding_chunks": [{"web": "junk"}]}, {"grounding_chunks": [{"web": {}}]}, {"grounding_chunks": [{"web": {"uri": 123}}]}, {"grounding_chunks": [{"web": {"uri": ""}}]}, {"grounding_chunks": [{"retrieved_context": {"title": 123}}]}, {"grounding_supports": "junk"}, {"grounding_supports": [123]}, {"grounding_supports": [{"score": "x"}]}, {"grounding_supports": [{"grounding_chunk_indices": "junk"}]}, {"grounding_supports": [{"grounding_chunk_indices": [-1]}]}, {"grounding_supports": [{"grounding_chunk_indices": [True]}]}, {"grounding_supports": [{"confidence_scores": "junk"}]}, {"grounding_supports": [{"confidence_scores": ["x"]}]}, {"grounding_supports": [{"confidence_scores": [-1]}]}, {"search_entry_point": "junk"}, {"search_entry_point": 123}, {"search_entry_point": []}, {"search_entry_point": {"rendered_content": 123}}):
            self.handler.response_body = {"grounding_metadata": value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {"grounding_metadata": {"web_search_queries": ["query"], "grounding_chunks": [{"web": {"uri": "https://example.com", "title": "Example"}, "extra": {"x": 1}}], "grounding_supports": [{"segment": {"text": "text"}, "grounding_chunk_indices": [0], "confidence_scores": [0.9]}], "search_entry_point": {"rendered_content": "<div>text</div>"}, "extra": {"x": 1}}, "choices": [choice]},
            {"grounding_metadata": {"web_search_queries": [], "grounding_chunks": [], "grounding_supports": [], "search_entry_point": {}}, "choices": [choice]},
            {"grounding_metadata": {"web_search_queries": None, "grounding_chunks": None, "grounding_supports": None, "search_entry_point": None}, "choices": [choice]},
            {"grounding_metadata": {}, "choices": [choice]},
            {"grounding_metadata": None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_retrieved_passages_and_source_documents_are_not_dropped(self):
        # Top-level retrieved_passages and source_documents
        # whose shapes were malformed beside real content
        # were ignored, scoring a reply whose evidence
        # state cannot be read as a clean answer. Valid,
        # empty, null, omitted and unknown-extra shapes
        # stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("retrieved_passages", "source_documents"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_supporting_evidence_and_retrieved_context_are_not_dropped(self):
        # Top-level supporting_evidence and
        # retrieved_context whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("supporting_evidence", "retrieved_context"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_retrieved_chunks_and_supporting_documents_are_not_dropped(self):
        # Top-level retrieved_chunks and
        # supporting_documents whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot
        # be read as a clean answer. Valid, empty,
        # null, omitted and unknown-extra shapes stay
        # accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("retrieved_chunks", "supporting_documents"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_context_chunks_and_source_passages_are_not_dropped(self):
        # Top-level context_chunks and source_passages
        # whose shapes were malformed beside real content
        # were ignored, scoring a reply whose evidence
        # state cannot be read as a clean answer. Valid,
        # empty, null, omitted and unknown-extra shapes
        # stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("context_chunks", "source_passages"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_supporting_passages_and_retrieved_sources_are_not_dropped(self):
        # Top-level supporting_passages and
        # retrieved_sources whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("supporting_passages", "retrieved_sources"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_source_chunks_and_context_documents_are_not_dropped(self):
        # Top-level source_chunks and
        # context_documents whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("source_chunks", "context_documents"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_supporting_chunks_and_retrieved_evidence_are_not_dropped(self):
        # Top-level supporting_chunks and
        # retrieved_evidence whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("supporting_chunks", "retrieved_evidence"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_supporting_sources_and_context_passages_are_not_dropped(self):
        # Top-level supporting_sources and
        # context_passages whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("supporting_sources", "context_passages"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_source_evidence_and_context_evidence_are_not_dropped(self):
        # Top-level source_evidence and
        # context_evidence whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("source_evidence", "context_evidence"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_context_sources_and_evidence_chunks_are_not_dropped(self):
        # Top-level context_sources and
        # evidence_chunks whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("context_sources", "evidence_chunks"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_evidence_sources_and_evidence_passages_are_not_dropped(self):
        # Top-level evidence_sources and
        # evidence_passages whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("evidence_sources", "evidence_passages"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_evidence_documents_and_evidence_references_are_not_dropped(self):
        # Top-level evidence_documents and
        # evidence_references whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("evidence_documents", "evidence_references"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_context_references_and_source_references_are_not_dropped(self):
        # Top-level context_references and
        # source_references whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("context_references", "source_references"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_supporting_references_and_retrieved_references_are_not_dropped(self):
        # Top-level supporting_references and
        # retrieved_references whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("supporting_references", "retrieved_references"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_context_citations_and_source_citations_are_not_dropped(self):
        # Top-level context_citations and
        # source_citations whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("context_citations", "source_citations"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_evidence_citations_and_retrieval_references_are_not_dropped(self):
        # Top-level evidence_citations and
        # retrieval_references whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("evidence_citations", "retrieval_references"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_supporting_citations_and_retrieved_citations_are_not_dropped(self):
        # Top-level supporting_citations and
        # retrieved_citations whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("supporting_citations", "retrieved_citations"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_retrieval_citations_and_retrieval_sources_are_not_dropped(self):
        # Top-level retrieval_citations and
        # retrieval_sources whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("retrieval_citations", "retrieval_sources"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_retrieval_documents_and_retrieval_passages_are_not_dropped(self):
        # Top-level retrieval_documents and
        # retrieval_passages whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("retrieval_documents", "retrieval_passages"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_retrieval_chunks_and_retrieval_evidence_are_not_dropped(self):
        # Top-level retrieval_chunks and
        # retrieval_evidence whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("retrieval_chunks", "retrieval_evidence"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_retrieval_context_and_retrieval_annotations_are_not_dropped(self):
        # Top-level retrieval_context and
        # retrieval_annotations whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("retrieval_context", "retrieval_annotations"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_context_results_and_context_annotations_are_not_dropped(self):
        # Top-level context_results and
        # context_annotations whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("context_results", "context_annotations"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_source_results_and_source_annotations_are_not_dropped(self):
        # Top-level source_results and
        # source_annotations whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("source_results", "source_annotations"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_retrieved_results_and_retrieved_annotations_are_not_dropped(self):
        # Top-level retrieved_results and
        # retrieved_annotations whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("retrieved_results", "retrieved_annotations"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_supporting_results_and_supporting_annotations_are_not_dropped(self):
        # Top-level supporting_results and
        # supporting_annotations whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("supporting_results", "supporting_annotations"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_evidence_results_and_evidence_annotations_are_not_dropped(self):
        # Top-level evidence_results and
        # evidence_annotations whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("evidence_results", "evidence_annotations"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_results_and_grounding_annotations_are_not_dropped(self):
        # Top-level grounding_results and
        # grounding_annotations whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("grounding_results", "grounding_annotations"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citation_results_and_citation_annotations_are_not_dropped(self):
        # Top-level citation_results and
        # citation_annotations whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("citation_results", "citation_annotations"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citation_sources_and_citation_documents_are_not_dropped(self):
        # Top-level citation_sources and
        # citation_documents whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("citation_sources", "citation_documents"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citation_references_and_citation_passages_are_not_dropped(self):
        # Top-level citation_references and
        # citation_passages whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("citation_references", "citation_passages"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citation_chunks_and_citation_evidence_are_not_dropped(self):
        # Top-level citation_chunks and
        # citation_evidence whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("citation_chunks", "citation_evidence"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citation_context_and_grounding_sources_are_not_dropped(self):
        # Top-level citation_context and
        # grounding_sources whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("citation_context", "grounding_sources"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_documents_and_grounding_context_are_not_dropped(self):
        # Top-level grounding_documents and
        # grounding_context whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("grounding_documents", "grounding_context"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_evidence_and_grounding_references_are_not_dropped(self):
        # Top-level grounding_evidence and
        # grounding_references whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("grounding_evidence", "grounding_references"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_passages_and_grounding_chunks_are_not_dropped(self):
        # Top-level grounding_passages and
        # grounding_chunks whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("grounding_passages", "grounding_chunks"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_citations_and_supporting_context_are_not_dropped(self):
        # Top-level grounding_citations and
        # supporting_context whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("grounding_citations", "supporting_context"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_evidence_context_and_source_context_are_not_dropped(self):
        # Top-level evidence_context and
        # source_context whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("evidence_context", "source_context"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_context_and_web_search_context_are_not_dropped(self):
        # Top-level search_context and
        # web_search_context whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("search_context", "web_search_context"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_sources_and_search_documents_are_not_dropped(self):
        # Top-level search_sources and
        # search_documents whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("search_sources", "search_documents"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_evidence_and_search_references_are_not_dropped(self):
        # Top-level search_evidence and
        # search_references whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("search_evidence", "search_references"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_citations_and_search_chunks_are_not_dropped(self):
        # Top-level search_citations and
        # search_chunks whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("search_citations", "search_chunks"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_entry_point_and_search_passages_are_not_dropped(self):
        # Top-level search_entry_point and
        # search_passages whose shapes were malformed
        # beside real content were ignored, scoring a
        # reply whose evidence state cannot be read as
        # a clean answer. Valid, empty, null, omitted
        # and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        for field in ("search_entry_point", "search_passages"):
            for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
                self.handler.response_body = {field: value, "choices": [choice]}
                with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                    client.complete("hello")
            for body in (
                {field: ["https://example.com"], "choices": [choice]},
                {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
                {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
                {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
                {field: [], "choices": [choice]},
                {field: None, "extra": {"x": 1}, "choices": [choice]},
                {"choices": [choice]},
            ):
                self.handler.response_body = body
                self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_annotations_are_not_dropped(self):
        # Top-level search_annotations whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_annotations"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["https://example.com"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_top_level_search_entry_point_object_form(self):
        # A top-level search_entry_point spelled as the
        # entry-point object grounding_metadata carries,
        # with rendered content, was rejected outright
        # beside real content, while an object whose
        # rendered content is not text was dropped
        # silently: both name a broken evidence state.
        # The list, empty-list, null and omitted shapes
        # stay accepted, as do readable object forms.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_entry_point"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}], {"rendered_content": 123}, {"rendered_content": True}, {"rendered_content": ["<div>"]}, {"rendered_content": {"html": "x"}}):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: {"rendered_content": "<div>text</div>"}, "choices": [choice]},
            {field: {"rendered_content": "<div>text</div>", "extra": {"x": 1}}, "choices": [choice]},
            {field: {"rendered_content": ""}, "choices": [choice]},
            {field: {"rendered_content": None}, "choices": [choice]},
            {field: {"extra": {"x": 1}}, "choices": [choice]},
            {field: ["https://example.com"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_queries_are_not_dropped(self):
        # Top-level search_queries whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_queries"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_web_search_queries_are_not_dropped(self):
        # Top-level web_search_queries whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "web_search_queries"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_snippets_are_not_dropped(self):
        # Top-level search_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_highlights_are_not_dropped(self):
        # Top-level search_highlights whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_highlights"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_links_are_not_dropped(self):
        # Top-level search_links whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_links"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_answers_are_not_dropped(self):
        # Top-level search_answers whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_answers"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_summary_are_not_dropped(self):
        # Top-level search_summary whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_summary"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_excerpts_are_not_dropped(self):
        # Top-level search_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_findings_are_not_dropped(self):
        # Top-level search_findings whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_findings"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_quotes_are_not_dropped(self):
        # Top-level search_quotes whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_quotes"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_facts_are_not_dropped(self):
        # Top-level search_facts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_facts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_claims_are_not_dropped(self):
        # Top-level search_claims whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_claims"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_overview_are_not_dropped(self):
        # Top-level search_overview whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_overview"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_notes_are_not_dropped(self):
        # Top-level search_notes whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_notes"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_insights_are_not_dropped(self):
        # Top-level search_insights whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_insights"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_records_are_not_dropped(self):
        # Top-level search_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_items_are_not_dropped(self):
        # Top-level search_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_hits_are_not_dropped(self):
        # Top-level search_hits whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_hits"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_data_are_not_dropped(self):
        # Top-level search_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_details_are_not_dropped(self):
        # Top-level search_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_matches_are_not_dropped(self):
        # Top-level search_matches whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_matches"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_entries_are_not_dropped(self):
        # Top-level search_entries whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_entries"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_extracts_are_not_dropped(self):
        # Top-level search_extracts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_extracts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_search_proofs_are_not_dropped(self):
        # Top-level search_proofs whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "search_proofs"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_extracts_are_not_dropped(self):
        # Top-level grounding_extracts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "grounding_extracts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_proofs_are_not_dropped(self):
        # Top-level grounding_proofs whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "grounding_proofs"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citation_extracts_are_not_dropped(self):
        # Top-level citation_extracts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "citation_extracts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citation_proofs_are_not_dropped(self):
        # Top-level citation_proofs whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "citation_proofs"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_source_extracts_are_not_dropped(self):
        # Top-level source_extracts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "source_extracts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_source_proofs_are_not_dropped(self):
        # Top-level source_proofs whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "source_proofs"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_evidence_extracts_are_not_dropped(self):
        # Top-level evidence_extracts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "evidence_extracts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_evidence_proofs_are_not_dropped(self):
        # Top-level evidence_proofs whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "evidence_proofs"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_reference_extracts_are_not_dropped(self):
        # Top-level reference_extracts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "reference_extracts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_reference_proofs_are_not_dropped(self):
        # Top-level reference_proofs whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "reference_proofs"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_retrieval_extracts_are_not_dropped(self):
        # Top-level retrieval_extracts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "retrieval_extracts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_retrieval_proofs_are_not_dropped(self):
        # Top-level retrieval_proofs whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "retrieval_proofs"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_context_extracts_are_not_dropped(self):
        # Top-level context_extracts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "context_extracts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_context_proofs_are_not_dropped(self):
        # Top-level context_proofs whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "context_proofs"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_supporting_extracts_are_not_dropped(self):
        # Top-level supporting_extracts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supporting_extracts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_supporting_proofs_are_not_dropped(self):
        # Top-level supporting_proofs whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supporting_proofs"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_data_are_not_dropped(self):
        # Top-level grounding_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "grounding_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_details_are_not_dropped(self):
        # Top-level grounding_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "grounding_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citation_matches_are_not_dropped(self):
        # Top-level citation_matches whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "citation_matches"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citation_entries_are_not_dropped(self):
        # Top-level citation_entries whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "citation_entries"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_matches_are_not_dropped(self):
        # Top-level grounding_matches whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "grounding_matches"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_entries_are_not_dropped(self):
        # Top-level grounding_entries whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "grounding_entries"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_snippets_are_not_dropped(self):
        # Top-level grounding_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "grounding_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_excerpts_are_not_dropped(self):
        # Top-level grounding_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "grounding_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citation_data_are_not_dropped(self):
        # Top-level citation_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "citation_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citation_details_are_not_dropped(self):
        # Top-level citation_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "citation_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citation_snippets_are_not_dropped(self):
        # Top-level citation_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "citation_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citation_excerpts_are_not_dropped(self):
        # Top-level citation_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "citation_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_items_are_not_dropped(self):
        # Top-level grounding_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "grounding_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_grounding_records_are_not_dropped(self):
        # Top-level grounding_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "grounding_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citation_items_are_not_dropped(self):
        # Top-level citation_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "citation_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_citation_records_are_not_dropped(self):
        # Top-level citation_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "citation_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_evidence_items_are_not_dropped(self):
        # Top-level evidence_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "evidence_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_evidence_records_are_not_dropped(self):
        # Top-level evidence_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "evidence_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_source_items_are_not_dropped(self):
        # Top-level source_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "source_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_source_records_are_not_dropped(self):
        # Top-level source_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "source_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_reference_items_are_not_dropped(self):
        # Top-level reference_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "reference_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_reference_records_are_not_dropped(self):
        # Top-level reference_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "reference_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_supporting_items_are_not_dropped(self):
        # Top-level supporting_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supporting_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_supporting_records_are_not_dropped(self):
        # Top-level supporting_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supporting_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_reference_data_are_not_dropped(self):
        # Top-level reference_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "reference_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_reference_details_are_not_dropped(self):
        # Top-level reference_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "reference_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_reference_snippets_are_not_dropped(self):
        # Top-level reference_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "reference_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_reference_excerpts_are_not_dropped(self):
        # Top-level reference_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "reference_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_supporting_data_are_not_dropped(self):
        # Top-level supporting_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supporting_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_supporting_details_are_not_dropped(self):
        # Top-level supporting_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supporting_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_supporting_snippets_are_not_dropped(self):
        # Top-level supporting_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supporting_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_supporting_excerpts_are_not_dropped(self):
        # Top-level supporting_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supporting_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_evidence_data_are_not_dropped(self):
        # Top-level evidence_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "evidence_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_evidence_details_are_not_dropped(self):
        # Top-level evidence_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "evidence_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_evidence_snippets_are_not_dropped(self):
        # Top-level evidence_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "evidence_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_evidence_excerpts_are_not_dropped(self):
        # Top-level evidence_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "evidence_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_source_data_are_not_dropped(self):
        # Top-level source_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "source_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_source_details_are_not_dropped(self):
        # Top-level source_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "source_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_source_snippets_are_not_dropped(self):
        # Top-level source_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "source_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_source_excerpts_are_not_dropped(self):
        # Top-level source_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "source_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_backing_items_are_not_dropped(self):
        # Top-level backing_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "backing_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_backing_records_are_not_dropped(self):
        # Top-level backing_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "backing_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_backing_data_are_not_dropped(self):
        # Top-level backing_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "backing_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_backing_details_are_not_dropped(self):
        # Top-level backing_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "backing_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_backing_snippets_are_not_dropped(self):
        # Top-level backing_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "backing_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_backing_excerpts_are_not_dropped(self):
        # Top-level backing_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "backing_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_proof_items_are_not_dropped(self):
        # Top-level proof_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "proof_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_proof_records_are_not_dropped(self):
        # Top-level proof_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "proof_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_proof_data_are_not_dropped(self):
        # Top-level proof_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "proof_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_proof_details_are_not_dropped(self):
        # Top-level proof_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "proof_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_proof_snippets_are_not_dropped(self):
        # Top-level proof_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "proof_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_proof_excerpts_are_not_dropped(self):
        # Top-level proof_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "proof_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_document_items_are_not_dropped(self):
        # Top-level document_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "document_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_document_records_are_not_dropped(self):
        # Top-level document_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "document_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_document_data_are_not_dropped(self):
        # Top-level document_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "document_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_document_details_are_not_dropped(self):
        # Top-level document_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "document_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_document_snippets_are_not_dropped(self):
        # Top-level document_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "document_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_document_excerpts_are_not_dropped(self):
        # Top-level document_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "document_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_attachment_items_are_not_dropped(self):
        # Top-level attachment_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "attachment_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_attachment_records_are_not_dropped(self):
        # Top-level attachment_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "attachment_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_attachment_data_are_not_dropped(self):
        # Top-level attachment_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "attachment_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_attachment_details_are_not_dropped(self):
        # Top-level attachment_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "attachment_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_attachment_snippets_are_not_dropped(self):
        # Top-level attachment_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "attachment_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_attachment_excerpts_are_not_dropped(self):
        # Top-level attachment_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "attachment_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")

    def test_malformed_file_items_are_not_dropped(self):
        # Top-level file_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "file_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_file_records_are_not_dropped(self):
        # Top-level file_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "file_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_file_details_are_not_dropped(self):
        # Top-level file_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "file_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_file_snippets_are_not_dropped(self):
        # Top-level file_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "file_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_file_data_are_not_dropped(self):
        # Top-level file_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "file_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_file_excerpts_are_not_dropped(self):
        # Top-level file_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "file_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_media_items_are_not_dropped(self):
        # Top-level media_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "media_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_media_records_are_not_dropped(self):
        # Top-level media_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "media_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_media_data_are_not_dropped(self):
        # Top-level media_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "media_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_media_details_are_not_dropped(self):
        # Top-level media_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "media_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_media_snippets_are_not_dropped(self):
        # Top-level media_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "media_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_media_excerpts_are_not_dropped(self):
        # Top-level media_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "media_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_upload_items_are_not_dropped(self):
        # Top-level upload_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "upload_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_upload_records_are_not_dropped(self):
        # Top-level upload_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "upload_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_upload_data_are_not_dropped(self):
        # Top-level upload_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "upload_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_upload_details_are_not_dropped(self):
        # Top-level upload_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "upload_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_upload_snippets_are_not_dropped(self):
        # Top-level upload_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "upload_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_upload_excerpts_are_not_dropped(self):
        # Top-level upload_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "upload_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_image_items_are_not_dropped(self):
        # Top-level image_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "image_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_image_records_are_not_dropped(self):
        # Top-level image_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "image_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_image_data_are_not_dropped(self):
        # Top-level image_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "image_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_image_details_are_not_dropped(self):
        # Top-level image_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "image_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_image_snippets_are_not_dropped(self):
        # Top-level image_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "image_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_image_excerpts_are_not_dropped(self):
        # Top-level image_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "image_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_audio_items_are_not_dropped(self):
        # Top-level audio_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "audio_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_audio_records_are_not_dropped(self):
        # Top-level audio_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "audio_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_audio_data_are_not_dropped(self):
        # Top-level audio_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "audio_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_audio_details_are_not_dropped(self):
        # Top-level audio_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "audio_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_audio_snippets_are_not_dropped(self):
        # Top-level audio_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "audio_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_audio_excerpts_are_not_dropped(self):
        # Top-level audio_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "audio_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_video_items_are_not_dropped(self):
        # Top-level video_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "video_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_video_records_are_not_dropped(self):
        # Top-level video_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "video_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_video_data_are_not_dropped(self):
        # Top-level video_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "video_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_video_details_are_not_dropped(self):
        # Top-level video_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "video_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_video_snippets_are_not_dropped(self):
        # Top-level video_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "video_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_video_excerpts_are_not_dropped(self):
        # Top-level video_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "video_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_spreadsheet_items_are_not_dropped(self):
        # Top-level spreadsheet_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "spreadsheet_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_spreadsheet_records_are_not_dropped(self):
        # Top-level spreadsheet_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "spreadsheet_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_spreadsheet_data_are_not_dropped(self):
        # Top-level spreadsheet_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "spreadsheet_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_spreadsheet_details_are_not_dropped(self):
        # Top-level spreadsheet_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "spreadsheet_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_spreadsheet_snippets_are_not_dropped(self):
        # Top-level spreadsheet_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "spreadsheet_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_spreadsheet_excerpts_are_not_dropped(self):
        # Top-level spreadsheet_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "spreadsheet_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_presentation_items_are_not_dropped(self):
        # Top-level presentation_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "presentation_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_presentation_records_are_not_dropped(self):
        # Top-level presentation_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "presentation_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_presentation_data_are_not_dropped(self):
        # Top-level presentation_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "presentation_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_presentation_details_are_not_dropped(self):
        # Top-level presentation_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "presentation_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_presentation_snippets_are_not_dropped(self):
        # Top-level presentation_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "presentation_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_presentation_excerpts_are_not_dropped(self):
        # Top-level presentation_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "presentation_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_note_items_are_not_dropped(self):
        # Top-level note_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "note_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_note_records_are_not_dropped(self):
        # Top-level note_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "note_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_note_data_are_not_dropped(self):
        # Top-level note_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "note_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_note_details_are_not_dropped(self):
        # Top-level note_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "note_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_note_snippets_are_not_dropped(self):
        # Top-level note_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "note_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_note_excerpts_are_not_dropped(self):
        # Top-level note_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "note_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_memo_items_are_not_dropped(self):
        # Top-level memo_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "memo_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_memo_records_are_not_dropped(self):
        # Top-level memo_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "memo_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_memo_data_are_not_dropped(self):
        # Top-level memo_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "memo_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_memo_details_are_not_dropped(self):
        # Top-level memo_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "memo_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_memo_snippets_are_not_dropped(self):
        # Top-level memo_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "memo_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_memo_excerpts_are_not_dropped(self):
        # Top-level memo_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "memo_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_journal_items_are_not_dropped(self):
        # Top-level journal_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "journal_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_journal_records_are_not_dropped(self):
        # Top-level journal_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "journal_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_journal_data_are_not_dropped(self):
        # Top-level journal_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "journal_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_journal_details_are_not_dropped(self):
        # Top-level journal_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "journal_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_journal_snippets_are_not_dropped(self):
        # Top-level journal_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "journal_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_journal_excerpts_are_not_dropped(self):
        # Top-level journal_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "journal_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_diary_items_are_not_dropped(self):
        # Top-level diary_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "diary_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_diary_records_are_not_dropped(self):
        # Top-level diary_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "diary_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_diary_data_are_not_dropped(self):
        # Top-level diary_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "diary_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_diary_details_are_not_dropped(self):
        # Top-level diary_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "diary_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_diary_snippets_are_not_dropped(self):
        # Top-level diary_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "diary_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_diary_excerpts_are_not_dropped(self):
        # Top-level diary_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "diary_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_log_items_are_not_dropped(self):
        # Top-level log_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "log_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_log_records_are_not_dropped(self):
        # Top-level log_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "log_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_log_data_are_not_dropped(self):
        # Top-level log_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "log_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_log_details_are_not_dropped(self):
        # Top-level log_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "log_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_log_snippets_are_not_dropped(self):
        # Top-level log_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "log_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_log_excerpts_are_not_dropped(self):
        # Top-level log_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "log_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_record_items_are_not_dropped(self):
        # Top-level record_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "record_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_record_records_are_not_dropped(self):
        # Top-level record_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "record_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_record_data_are_not_dropped(self):
        # Top-level record_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "record_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_record_details_are_not_dropped(self):
        # Top-level record_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "record_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_record_snippets_are_not_dropped(self):
        # Top-level record_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "record_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_record_excerpts_are_not_dropped(self):
        # Top-level record_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "record_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_archive_items_are_not_dropped(self):
        # Top-level archive_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "archive_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_archive_records_are_not_dropped(self):
        # Top-level archive_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "archive_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_archive_data_are_not_dropped(self):
        # Top-level archive_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "archive_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_archive_details_are_not_dropped(self):
        # Top-level archive_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "archive_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_archive_snippets_are_not_dropped(self):
        # Top-level archive_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "archive_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_archive_excerpts_are_not_dropped(self):
        # Top-level archive_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "archive_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_vault_items_are_not_dropped(self):
        # Top-level vault_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "vault_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_vault_records_are_not_dropped(self):
        # Top-level vault_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "vault_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_vault_data_are_not_dropped(self):
        # Top-level vault_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "vault_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_vault_details_are_not_dropped(self):
        # Top-level vault_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "vault_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_vault_snippets_are_not_dropped(self):
        # Top-level vault_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "vault_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_vault_excerpts_are_not_dropped(self):
        # Top-level vault_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "vault_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_store_items_are_not_dropped(self):
        # Top-level store_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "store_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_store_records_are_not_dropped(self):
        # Top-level store_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "store_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_store_data_are_not_dropped(self):
        # Top-level store_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "store_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_store_details_are_not_dropped(self):
        # Top-level store_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "store_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_store_snippets_are_not_dropped(self):
        # Top-level store_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "store_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_store_excerpts_are_not_dropped(self):
        # Top-level store_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "store_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_storage_items_are_not_dropped(self):
        # Top-level storage_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "storage_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_storage_records_are_not_dropped(self):
        # Top-level storage_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "storage_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_storage_data_are_not_dropped(self):
        # Top-level storage_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "storage_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_storage_details_are_not_dropped(self):
        # Top-level storage_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "storage_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_storage_snippets_are_not_dropped(self):
        # Top-level storage_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "storage_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_storage_excerpts_are_not_dropped(self):
        # Top-level storage_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "storage_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_backup_data_are_not_dropped(self):
        # Top-level backup_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "backup_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_backup_details_are_not_dropped(self):
        # Top-level backup_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "backup_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_backup_snippets_are_not_dropped(self):
        # Top-level backup_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "backup_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_backup_excerpts_are_not_dropped(self):
        # Top-level backup_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "backup_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_backup_items_are_not_dropped(self):
        # Top-level backup_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "backup_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_backup_records_are_not_dropped(self):
        # Top-level backup_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "backup_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_snapshot_items_are_not_dropped(self):
        # Top-level snapshot_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "snapshot_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_snapshot_records_are_not_dropped(self):
        # Top-level snapshot_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "snapshot_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_snapshot_data_are_not_dropped(self):
        # Top-level snapshot_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "snapshot_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_snapshot_details_are_not_dropped(self):
        # Top-level snapshot_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "snapshot_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_snapshot_snippets_are_not_dropped(self):
        # Top-level snapshot_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "snapshot_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_snapshot_excerpts_are_not_dropped(self):
        # Top-level snapshot_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "snapshot_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_restore_items_are_not_dropped(self):
        # Top-level restore_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "restore_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_restore_records_are_not_dropped(self):
        # Top-level restore_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "restore_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_restore_data_are_not_dropped(self):
        # Top-level restore_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "restore_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_restore_details_are_not_dropped(self):
        # Top-level restore_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "restore_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_restore_snippets_are_not_dropped(self):
        # Top-level restore_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "restore_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_restore_excerpts_are_not_dropped(self):
        # Top-level restore_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "restore_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_mirror_items_are_not_dropped(self):
        # Top-level mirror_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "mirror_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_mirror_records_are_not_dropped(self):
        # Top-level mirror_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "mirror_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_mirror_data_are_not_dropped(self):
        # Top-level mirror_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "mirror_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_mirror_details_are_not_dropped(self):
        # Top-level mirror_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "mirror_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_mirror_snippets_are_not_dropped(self):
        # Top-level mirror_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "mirror_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_mirror_excerpts_are_not_dropped(self):
        # Top-level mirror_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "mirror_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_replica_items_are_not_dropped(self):
        # Top-level replica_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "replica_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_replica_records_are_not_dropped(self):
        # Top-level replica_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "replica_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_replica_data_are_not_dropped(self):
        # Top-level replica_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "replica_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_replica_details_are_not_dropped(self):
        # Top-level replica_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "replica_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_replica_snippets_are_not_dropped(self):
        # Top-level replica_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "replica_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_replica_excerpts_are_not_dropped(self):
        # Top-level replica_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "replica_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_duplicate_items_are_not_dropped(self):
        # Top-level duplicate_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "duplicate_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_duplicate_records_are_not_dropped(self):
        # Top-level duplicate_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "duplicate_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_duplicate_data_are_not_dropped(self):
        # Top-level duplicate_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "duplicate_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_duplicate_details_are_not_dropped(self):
        # Top-level duplicate_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "duplicate_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_duplicate_snippets_are_not_dropped(self):
        # Top-level duplicate_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "duplicate_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_duplicate_excerpts_are_not_dropped(self):
        # Top-level duplicate_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "duplicate_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_echo_items_are_not_dropped(self):
        # Top-level echo_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "echo_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_echo_records_are_not_dropped(self):
        # Top-level echo_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "echo_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_echo_data_are_not_dropped(self):
        # Top-level echo_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "echo_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_echo_details_are_not_dropped(self):
        # Top-level echo_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "echo_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_echo_snippets_are_not_dropped(self):
        # Top-level echo_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "echo_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_echo_excerpts_are_not_dropped(self):
        # Top-level echo_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "echo_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_fallback_items_are_not_dropped(self):
        # Top-level fallback_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "fallback_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_fallback_records_are_not_dropped(self):
        # Top-level fallback_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "fallback_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_fallback_data_are_not_dropped(self):
        # Top-level fallback_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "fallback_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_fallback_details_are_not_dropped(self):
        # Top-level fallback_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "fallback_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_fallback_snippets_are_not_dropped(self):
        # Top-level fallback_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "fallback_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_fallback_excerpts_are_not_dropped(self):
        # Top-level fallback_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "fallback_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_reserve_items_are_not_dropped(self):
        # Top-level reserve_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "reserve_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_reserve_records_are_not_dropped(self):
        # Top-level reserve_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "reserve_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_reserve_data_are_not_dropped(self):
        # Top-level reserve_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "reserve_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_reserve_details_are_not_dropped(self):
        # Top-level reserve_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "reserve_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_reserve_snippets_are_not_dropped(self):
        # Top-level reserve_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "reserve_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_reserve_excerpts_are_not_dropped(self):
        # Top-level reserve_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "reserve_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_standby_items_are_not_dropped(self):
        # Top-level standby_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "standby_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_standby_records_are_not_dropped(self):
        # Top-level standby_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "standby_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_standby_data_are_not_dropped(self):
        # Top-level standby_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "standby_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_standby_details_are_not_dropped(self):
        # Top-level standby_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "standby_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_standby_snippets_are_not_dropped(self):
        # Top-level standby_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "standby_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_standby_excerpts_are_not_dropped(self):
        # Top-level standby_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "standby_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_spare_items_are_not_dropped(self):
        # Top-level spare_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "spare_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_spare_records_are_not_dropped(self):
        # Top-level spare_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "spare_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_spare_data_are_not_dropped(self):
        # Top-level spare_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "spare_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_spare_details_are_not_dropped(self):
        # Top-level spare_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "spare_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_spare_snippets_are_not_dropped(self):
        # Top-level spare_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "spare_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_spare_excerpts_are_not_dropped(self):
        # Top-level spare_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "spare_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_auxiliary_items_are_not_dropped(self):
        # Top-level auxiliary_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "auxiliary_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_auxiliary_records_are_not_dropped(self):
        # Top-level auxiliary_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "auxiliary_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_auxiliary_data_are_not_dropped(self):
        # Top-level auxiliary_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "auxiliary_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_auxiliary_details_are_not_dropped(self):
        # Top-level auxiliary_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "auxiliary_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_auxiliary_snippets_are_not_dropped(self):
        # Top-level auxiliary_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "auxiliary_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_auxiliary_excerpts_are_not_dropped(self):
        # Top-level auxiliary_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "auxiliary_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_supplementary_items_are_not_dropped(self):
        # Top-level supplementary_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supplementary_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_supplementary_records_are_not_dropped(self):
        # Top-level supplementary_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supplementary_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_supplementary_data_are_not_dropped(self):
        # Top-level supplementary_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supplementary_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_supplementary_details_are_not_dropped(self):
        # Top-level supplementary_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supplementary_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_supplementary_snippets_are_not_dropped(self):
        # Top-level supplementary_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supplementary_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_supplementary_excerpts_are_not_dropped(self):
        # Top-level supplementary_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supplementary_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_ancillary_items_are_not_dropped(self):
        # Top-level ancillary_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "ancillary_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_ancillary_records_are_not_dropped(self):
        # Top-level ancillary_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "ancillary_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_ancillary_data_are_not_dropped(self):
        # Top-level ancillary_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "ancillary_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_ancillary_details_are_not_dropped(self):
        # Top-level ancillary_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "ancillary_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_ancillary_snippets_are_not_dropped(self):
        # Top-level ancillary_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "ancillary_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_ancillary_excerpts_are_not_dropped(self):
        # Top-level ancillary_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "ancillary_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_extra_items_are_not_dropped(self):
        # Top-level extra_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "extra_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_extra_records_are_not_dropped(self):
        # Top-level extra_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "extra_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_extra_data_are_not_dropped(self):
        # Top-level extra_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "extra_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_extra_details_are_not_dropped(self):
        # Top-level extra_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "extra_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_extra_snippets_are_not_dropped(self):
        # Top-level extra_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "extra_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_extra_excerpts_are_not_dropped(self):
        # Top-level extra_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "extra_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_additional_items_are_not_dropped(self):
        # Top-level additional_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "additional_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_additional_records_are_not_dropped(self):
        # Top-level additional_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "additional_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_additional_data_are_not_dropped(self):
        # Top-level additional_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "additional_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_additional_details_are_not_dropped(self):
        # Top-level additional_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "additional_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_additional_snippets_are_not_dropped(self):
        # Top-level additional_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "additional_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_additional_excerpts_are_not_dropped(self):
        # Top-level additional_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "additional_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_further_items_are_not_dropped(self):
        # Top-level further_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "further_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_further_records_are_not_dropped(self):
        # Top-level further_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "further_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_further_data_are_not_dropped(self):
        # Top-level further_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "further_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_further_details_are_not_dropped(self):
        # Top-level further_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "further_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_further_snippets_are_not_dropped(self):
        # Top-level further_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "further_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_further_excerpts_are_not_dropped(self):
        # Top-level further_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "further_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_more_items_are_not_dropped(self):
        # Top-level more_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "more_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_more_records_are_not_dropped(self):
        # Top-level more_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "more_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_more_data_are_not_dropped(self):
        # Top-level more_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "more_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_more_details_are_not_dropped(self):
        # Top-level more_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "more_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_more_snippets_are_not_dropped(self):
        # Top-level more_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "more_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_more_excerpts_are_not_dropped(self):
        # Top-level more_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "more_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_other_items_are_not_dropped(self):
        # Top-level other_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "other_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_other_records_are_not_dropped(self):
        # Top-level other_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "other_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_other_data_are_not_dropped(self):
        # Top-level other_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "other_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_other_details_are_not_dropped(self):
        # Top-level other_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "other_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_other_snippets_are_not_dropped(self):
        # Top-level other_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "other_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_other_excerpts_are_not_dropped(self):
        # Top-level other_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "other_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_remaining_items_are_not_dropped(self):
        # Top-level remaining_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "remaining_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_remaining_records_are_not_dropped(self):
        # Top-level remaining_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "remaining_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_remaining_data_are_not_dropped(self):
        # Top-level remaining_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "remaining_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_remaining_details_are_not_dropped(self):
        # Top-level remaining_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "remaining_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_remaining_snippets_are_not_dropped(self):
        # Top-level remaining_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "remaining_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_remaining_excerpts_are_not_dropped(self):
        # Top-level remaining_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "remaining_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_leftover_items_are_not_dropped(self):
        # Top-level leftover_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "leftover_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_leftover_records_are_not_dropped(self):
        # Top-level leftover_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "leftover_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_leftover_data_are_not_dropped(self):
        # Top-level leftover_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "leftover_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_leftover_details_are_not_dropped(self):
        # Top-level leftover_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "leftover_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_leftover_snippets_are_not_dropped(self):
        # Top-level leftover_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "leftover_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_leftover_excerpts_are_not_dropped(self):
        # Top-level leftover_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "leftover_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_residual_items_are_not_dropped(self):
        # Top-level residual_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "residual_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_residual_records_are_not_dropped(self):
        # Top-level residual_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "residual_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_residual_data_are_not_dropped(self):
        # Top-level residual_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "residual_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_residual_details_are_not_dropped(self):
        # Top-level residual_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "residual_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_residual_snippets_are_not_dropped(self):
        # Top-level residual_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "residual_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_residual_excerpts_are_not_dropped(self):
        # Top-level residual_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "residual_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_outstanding_items_are_not_dropped(self):
        # Top-level outstanding_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "outstanding_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_outstanding_records_are_not_dropped(self):
        # Top-level outstanding_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "outstanding_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_outstanding_data_are_not_dropped(self):
        # Top-level outstanding_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "outstanding_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_outstanding_details_are_not_dropped(self):
        # Top-level outstanding_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "outstanding_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_outstanding_snippets_are_not_dropped(self):
        # Top-level outstanding_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "outstanding_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_outstanding_excerpts_are_not_dropped(self):
        # Top-level outstanding_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "outstanding_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_supplemental_items_are_not_dropped(self):
        # Top-level supplemental_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supplemental_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_supplemental_records_are_not_dropped(self):
        # Top-level supplemental_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supplemental_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_supplemental_data_are_not_dropped(self):
        # Top-level supplemental_data whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supplemental_data"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_supplemental_details_are_not_dropped(self):
        # Top-level supplemental_details whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supplemental_details"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_supplemental_snippets_are_not_dropped(self):
        # Top-level supplemental_snippets whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supplemental_snippets"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_supplemental_excerpts_are_not_dropped(self):
        # Top-level supplemental_excerpts whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "supplemental_excerpts"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_secondary_items_are_not_dropped(self):
        # Top-level secondary_items whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "secondary_items"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_malformed_secondary_records_are_not_dropped(self):
        # Top-level secondary_records whose shapes were
        # malformed beside real content were ignored,
        # scoring a reply whose evidence state cannot be
        # read as a clean answer. Valid, empty, null,
        # omitted and unknown-extra shapes stay accepted.
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        choice = {"finish_reason": "stop", "message": {"content": "answer"}}
        field = "secondary_records"
        for value in ("junk", 123, {}, True, [123], [""], ["  "], [[]], [None], [{}], [{"url": 123}], [{"url": ""}], [{"link": 123}], [{"link": ""}], [{"title": 123}], [{"snippet": 123}], [{"content": 123}], [{"score": "x"}], [{"score": -1}], [{"score": True}], [{"rank": -1}], [{"rank": 1.5}], [{"index": -1}]):
            self.handler.response_body = {field: value, "choices": [choice]}
            with self.assertRaisesRegex(RuntimeError, "unexpected chat-completions"):
                client.complete("hello")
        for body in (
            {field: ["what is gravity"], "choices": [choice]},
            {field: [{"url": "https://example.com", "link": "https://example.com", "title": "Example", "snippet": "text", "content": "body", "score": 0.9, "rank": 1, "index": 0, "extra": {"x": 1}}], "choices": [choice]},
            {field: [{"title": "", "snippet": "", "score": 0, "rank": 0}], "choices": [choice]},
            {field: [{"url": None, "link": None, "title": None, "snippet": None, "score": None, "rank": None}], "choices": [choice]},
            {field: [], "choices": [choice]},
            {field: None, "extra": {"x": 1}, "choices": [choice]},
            {"choices": [choice]},
        ):
            self.handler.response_body = body
            self.assertEqual(client.complete("hello"), "answer")
    def test_http_error_is_reported_without_body_leak(self):
        self.handler.status = 401
        client = OpenAICompatibleClient(base_url=self.base, model="test-model")
        with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
            client.complete("hello")
    def test_redirects_are_not_followed(self):
        self.handler.redirect_to = "http://127.0.0.1:1/steal"
        client = OpenAICompatibleClient(base_url=self.base, model="test-model", api_key="do-not-forward")
        with self.assertRaisesRegex(RuntimeError, "HTTP 302"):
            client.complete("hello")

    def test_cli_evaluates_sample_dataset_and_writes_report(self):
        self.handler.response_body = {"choices": [{"message": {"content": "TLS provides encryption and authentication. DNS maps a domain name to an IP address. A 404 means not found."}}]}
        repo_root = Path(__file__).parents[1]
        dataset = repo_root / "data" / "sample.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report.json"
            environ = {
                "GRAVION_BASE_URL": self.base,
                "GRAVION_MODEL": "mock-model",
                "GRAVION_API_KEY": "",
            }
            argv = ["gravion-trainner", "evaluate", "--dataset", str(dataset), "--output", str(output)]
            with patch.dict(os.environ, environ, clear=False), patch("sys.argv", argv):
                self.assertEqual(trainner_main(), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["case_count"], 3)
            self.assertEqual(report["average_score"], 1.0)
            self.assertEqual(report["model"], "mock-model")

    def test_cli_evaluate_names_failed_case_in_printed_output(self):
        # The command used to print only the compact
        # accuracy numbers, so a client failure on one
        # case stayed hidden behind the accuracy and
        # only the JSON report named it: the printed
        # output must name each failed case with its
        # failure type, in case order.
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                if "TLS" in body["messages"][0]["content"]:
                    self.send_response(500)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                payload = json.dumps({"choices": [{"message": {"content": "TLS provides encryption and names resolve."}}]})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload.encode())

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dataset = root / "dataset.jsonl"
                dataset.write_text(
                    "\n".join(
                        json.dumps(
                            {
                                "id": case_id,
                                "prompt": prompt,
                                "expected_contains": [phrase],
                            }
                        )
                        for case_id, prompt, phrase in (
                            ("c1", "Explain TLS", "encryption"),
                            ("c2", "Explain DNS", "names"),
                        )
                    ),
                    encoding="utf-8",
                )
                output = root / "report.json"
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = trainner_main(
                        [
                            "evaluate",
                            "--dataset",
                            str(dataset),
                            "--output",
                            str(output),
                            "--base-url",
                            f"http://127.0.0.1:{server.server_port}/v1",
                            "--model",
                            "model-a",
                        ]
                    )
                self.assertEqual(code, 0)
                self.assertIn("Failures: c1 (RuntimeError)", stdout.getvalue())
                report = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(report["results"][0]["failure"], "RuntimeError")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

class TrainnerValidationTests(unittest.TestCase):
    def test_rejects_empty_expected_phrase_list(self):
        with self.assertRaisesRegex(ValueError, "non-empty list"):
            score_output("any text", [])
    def test_rejects_empty_evaluation_list(self):
        with self.assertRaisesRegex(ValueError, "At least one"):
            evaluate([], FakeClient())
    def test_rejects_remote_plain_http_endpoint(self):
        with self.assertRaisesRegex(ValueError, "HTTPS for remote"):
            OpenAICompatibleClient(base_url="http://api.example.com/v1", model="test")
    def test_allows_loopback_plain_http_endpoint(self):
        client = OpenAICompatibleClient(base_url="http://localhost:11434/v1", model="local-model")
        self.assertEqual(client.model, "local-model")
    def test_timeout_accepts_decimal_and_fraction(self):
        # A Decimal or Fraction timeout is a stored
        # number, as the gates accept: it is judged on
        # the stored value and kept as the float the
        # transport takes.
        client = OpenAICompatibleClient(base_url="https://api.example.com/v1", model="test", timeout=Decimal("5"))
        self.assertEqual(client.timeout, 5.0)
        client = OpenAICompatibleClient(base_url="https://api.example.com/v1", model="test", timeout=Fraction(3, 2))
        self.assertEqual(client.timeout, 1.5)
        with self.assertRaisesRegex(ValueError, "timeout"):
            OpenAICompatibleClient(base_url="https://api.example.com/v1", model="test", timeout=Decimal("NaN"))
        with self.assertRaisesRegex(ValueError, "timeout"):
            OpenAICompatibleClient(base_url="https://api.example.com/v1", model="test", timeout=Fraction(1, 2))
    def test_timeout_accepts_float_and_rejects_non_finite_float(self):
        # A float timeout is judged on its stored
        # value like a Decimal or Fraction one: a
        # finite float is kept as the transport
        # timeout, and a NaN or infinite float fails
        # as the range verdict instead of crashing.
        client = OpenAICompatibleClient(base_url="https://api.example.com/v1", model="test", timeout=2.5)
        self.assertEqual(client.timeout, 2.5)
        for bad_timeout in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaisesRegex(ValueError, "timeout"):
                OpenAICompatibleClient(base_url="https://api.example.com/v1", model="test", timeout=bad_timeout)
    def test_rejects_query_string_and_fragment(self):
        with self.assertRaisesRegex(ValueError, "query string or fragment"):
            OpenAICompatibleClient(base_url="https://api.example.com/v1?token=x", model="test")
    def test_rejects_non_string_client_arguments(self):
        # A non-string base_url or model is malformed
        # input, not a string to trim: it must fail as
        # a ValueError like every other client
        # validation instead of leaking a raw
        # AttributeError or TypeError from the string
        # handling.
        with self.assertRaisesRegex(ValueError, "base_url must be a string"):
            OpenAICompatibleClient(base_url=123, model="test")
        with self.assertRaisesRegex(ValueError, "base_url must be a string"):
            OpenAICompatibleClient(base_url=b"https://api.example.com/v1", model="test")
        with self.assertRaisesRegex(ValueError, "model must be a string"):
            OpenAICompatibleClient(base_url="https://api.example.com/v1", model=123)
        # The key travels in an Authorization header, so
        # whitespace or control characters in it fail at
        # construction instead of breaking the header.
        with self.assertRaisesRegex(ValueError, "whitespace or control"):
            OpenAICompatibleClient(
                base_url="https://api.example.com/v1", model="test", api_key="bad key"
            )
        with self.assertRaisesRegex(ValueError, "whitespace or control"):
            OpenAICompatibleClient(
                base_url="https://api.example.com/v1", model="test", api_key="bad\nkey"
            )
        # urlsplit silently strips tab/newline bytes, so
        # a base_url carrying them would parse as a
        # different endpoint than the one stated.
        with self.assertRaisesRegex(ValueError, "whitespace or control"):
            OpenAICompatibleClient(
                base_url="https://api.example.com/v1\n", model="test"
            )
        with self.assertRaisesRegex(ValueError, "control characters"):
            OpenAICompatibleClient(
                base_url="https://api.example.com/v1", model="bad\nmodel"
            )
        # Outer padding trims, but whitespace inside the
        # identifier names no single model an endpoint
        # can resolve.
        with self.assertRaisesRegex(ValueError, "whitespace or control"):
            OpenAICompatibleClient(
                base_url="https://api.example.com/v1", model="bad model"
            )
        padded = OpenAICompatibleClient(
            base_url="https://api.example.com/v1", model="  test-model  "
        )
        self.assertEqual(padded.model, "test-model")
        # Format characters are invisible in every
        # listing, so an endpoint, model or key
        # carrying one impersonates the clean spelling
        # while naming a different host, model or
        # credential: reject them as project and case
        # identities already do.
        with self.assertRaisesRegex(ValueError, "whitespace or control"):
            OpenAICompatibleClient(
                base_url="https://api\u200b.example.com/v1", model="test"
            )
        with self.assertRaisesRegex(ValueError, "whitespace or control"):
            OpenAICompatibleClient(
                base_url="https://api.example.com/v1", model="te\u200bst"
            )
        with self.assertRaisesRegex(ValueError, "whitespace or control"):
            OpenAICompatibleClient(
                base_url="https://api.example.com/v1", model="te\u00adst"
            )
        with self.assertRaisesRegex(ValueError, "whitespace or control"):
            OpenAICompatibleClient(
                base_url="https://api.example.com/v1",
                model="test",
                api_key="bad\u200bkey",
            )

    def test_report_names_model_in_folded_form(self):
        # A duck-typed client may carry a padded model
        # spelling; the report must name the folded
        # form, not file results under padded text.
        class StubClient:
            model = "  stub  model  "

            def complete(self, prompt):
                return "the answer"

        cases = [EvalCase("c1", "prompt", ["answer"], "chat")]
        report = evaluate(cases, StubClient())
        self.assertEqual(report["model"], "stub model")

    def test_evaluate_rejects_invisible_model_name(self):
        # A duck-typed client bypasses the endpoint
        # client's identity checks: a model name with
        # an invisible character would file the report
        # under a spelling impersonating the clean
        # model name.
        class StubClient:
            model = "stub\u200b-model"

            def complete(self, prompt):
                return "the answer"

        cases = [EvalCase("c1", "prompt", ["answer"], "chat")]
        with self.assertRaisesRegex(ValueError, "invisible"):
            evaluate(cases, StubClient())

    def test_rejects_empty_expected_phrase_in_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text(json.dumps({"id": "x", "prompt": "p", "expected_contains": [""]}) + "\n")
            with self.assertRaisesRegex(ValueError, "non-empty strings"):
                load_dataset(path)


class MalformedEndpointTests(unittest.TestCase):
    """A malformed HTTP response must surface as a clean RuntimeError, not a raw traceback."""

    @staticmethod
    def _serve_once(payload):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]

        def run():
            try:
                conn, _ = server.accept()
            except OSError:
                return
            try:
                conn.settimeout(2)
                try:
                    conn.recv(65536)
                except OSError:
                    pass
                conn.sendall(payload)
            except OSError:
                pass
            finally:
                conn.close()

        thread = Thread(target=run, daemon=True)
        thread.start()
        return server, port, thread

    def test_malformed_status_line_raises_runtime_error(self):
        server, port, thread = self._serve_once(b"NOT-HTTP GARBAGE\r\n\r\n")
        try:
            client = OpenAICompatibleClient(base_url=f"http://127.0.0.1:{port}/v1", model="test-model", timeout=5)
            with self.assertRaisesRegex(RuntimeError, "Model endpoint request failed"):
                client.complete("hello")
        finally:
            server.close()
            thread.join(timeout=2)

    def test_duplicate_response_keys_raise_runtime_error(self):
        # A response repeating "choices" keeps only its
        # last value under a plain decode; the client
        # must name the broken response instead of
        # scoring whichever copy survived.
        body = (
            b'{"choices": [{"message": {"content": "first"}}],'
            b' "choices": [{"message": {"content": "second"}}]}'
        )
        payload = (
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
        )
        server, port, thread = self._serve_once(payload)
        try:
            client = OpenAICompatibleClient(base_url=f"http://127.0.0.1:{port}/v1", model="test-model", timeout=5)
            with self.assertRaisesRegex(RuntimeError, "Model endpoint request failed"):
                client.complete("hello")
        finally:
            server.close()
            thread.join(timeout=2)

    def test_cli_reports_a_malformed_endpoint_without_a_traceback(self):
        server, port, thread = self._serve_once(b"NOT-HTTP GARBAGE\r\n\r\n")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                dataset = Path(tmp) / "d.jsonl"
                dataset.write_text(json.dumps({"id": "x", "prompt": "p", "expected_contains": ["ok"]}) + "\n")
                output = Path(tmp) / "report.json"
                environ = {
                    "GRAVION_BASE_URL": f"http://127.0.0.1:{port}/v1",
                    "GRAVION_MODEL": "mock-model",
                    "GRAVION_API_KEY": "",
                }
                argv = ["gravion-trainner", "evaluate", "--dataset", str(dataset), "--output", str(output)]
                with patch.dict(os.environ, environ, clear=False), patch("sys.argv", argv):
                    self.assertEqual(trainner_main(), 2)
        finally:
            server.close()
            thread.join(timeout=2)

    def test_loads_dataset_with_utf8_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.jsonl"
            row = json.dumps({"id": "a", "prompt": "p", "expected_contains": ["ok"]}) + "\n"
            path.write_bytes(b"\xef\xbb\xbf" + row.encode("utf-8"))
            self.assertEqual(load_dataset(path)[0].case_id, "a")


class ScoreOutputPaddingTests(unittest.TestCase):
    def test_padded_phrase_matches_like_the_bare_phrase(self):
        result = score_output("The IP address is listed.", [" ip address "])
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["missing"], [])

    def test_internal_whitespace_runs_fold_in_phrase_and_output(self):
        result = score_output("The capital is New\nYork today.", ["new  york"])
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["missing"], [])


class CaseIdWhitespaceFoldTests(unittest.TestCase):
    def test_case_ids_differing_only_by_whitespace_runs_are_duplicates(self):
        # "case 1" beside "case  1" is one case listed
        # twice, as "Case-1" beside "case-1" already is.
        import tempfile

        rows = (
            '{"id": "case 1", "prompt": "p", "expected_contains": ["x"]}\n'
            '{"id": "case  1", "prompt": "q", "expected_contains": ["y"]}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.jsonl"
            path.write_text(rows, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(path)


class LookalikeIdentityTests(unittest.TestCase):
    def test_dataset_rejects_cyrillic_lookalike_case_id(self):
        # A Cyrillic lookalike letter reads as the
        # Latin letter it resembles in listings yet
        # compares as a different case, so it
        # impersonates the clean id while comparing
        # as a different case, as an invisible
        # character does.
        rows = (
            '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
            '{"id": "c\u0430se-2", "prompt": "q", "expected_contains": ["y"]}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.jsonl"
            path.write_text(rows, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Cyrillic lookalike"):
                load_dataset(path)

    def test_dataset_rejects_greek_lookalike_case_id(self):
        # A Greek lookalike letter reads as the
        # Latin letter it resembles in listings yet
        # compares as a different case, so it
        # impersonates the clean id the same way.
        rows = (
            '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
            '{"id": "c\u03b1se-2", "prompt": "q", "expected_contains": ["y"]}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.jsonl"
            path.write_text(rows, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Greek lookalike"):
                load_dataset(path)

    def test_dataset_rejects_cyrillic_and_greek_lookalike_intent(self):
        # A lookalike letter in an intent splits
        # one intent into two groups nobody can
        # tell apart in a listing, as an invisible
        # character does.
        for bad_intent in ("ch\u0430t", "ch\u03b1t"):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"], '
                f'"intent": "{bad_intent}"}}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "lookalike"):
                    load_dataset(path)

    def test_fingerprint_and_dedupe_reject_lookalike_intent_and_id(self):
        # Direct callers bypassing the loader get
        # the same verdicts instead of a fingerprint
        # or dedup report naming cases nobody can
        # tell apart.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        with self.assertRaisesRegex(ValueError, "Cyrillic lookalike"):
            case_fingerprint(EvalCase("a", "p", ["x"], "ch\u0430t"))
        with self.assertRaisesRegex(ValueError, "Greek lookalike"):
            case_fingerprint(EvalCase("a", "p", ["x"], "ch\u03b1t"))
        with self.assertRaisesRegex(ValueError, "Cyrillic lookalike"):
            dedupe_cases([EvalCase("c\u0430se-1", "p", ["x"], "chat")])
        with self.assertRaisesRegex(ValueError, "Greek lookalike"):
            dedupe_cases([EvalCase("c\u03b1se-1", "p", ["x"], "chat")])
        with self.assertRaisesRegex(ValueError, "Cyrillic lookalike"):
            dedupe_cases([EvalCase("a", "p", ["x"], "ch\u0430t")])

    def test_dataset_rejects_fullwidth_case_id(self):
        # A fullwidth letter or digit reads as the
        # ASCII letter or digit in listings yet
        # compares as a different case, so it
        # impersonates the clean id while comparing
        # as a different case, as a lookalike letter
        # does. Fullwidth digits impersonate the
        # same way as fullwidth letters.
        rows = (
            '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
            '{"id": "\uff43ase-2", "prompt": "q", "expected_contains": ["y"]}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.jsonl"
            path.write_text(rows, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fullwidth"):
                load_dataset(path)
        rows = (
            '{"id": "case-\uff11", "prompt": "p", "expected_contains": ["x"]}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.jsonl"
            path.write_text(rows, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fullwidth"):
                load_dataset(path)

    def test_dataset_rejects_fullwidth_intent(self):
        # A fullwidth letter in an intent splits one
        # intent into two groups nobody can tell
        # apart in a listing, as a lookalike letter
        # does.
        rows = (
            '{"id": "case-1", "prompt": "p", "expected_contains": ["x"], '
            '"intent": "\uff43hat"}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.jsonl"
            path.write_text(rows, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fullwidth"):
                load_dataset(path)

    def test_fingerprint_and_dedupe_reject_fullwidth_intent_and_id(self):
        # Direct callers bypassing the loader get
        # the same verdicts instead of a fingerprint
        # or dedup report naming cases nobody can
        # tell apart.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        with self.assertRaisesRegex(ValueError, "fullwidth"):
            case_fingerprint(EvalCase("a", "p", ["x"], "\uff43hat"))
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            dedupe_cases([EvalCase("\uff43ase-1", "p", ["x"], "chat")])
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            dedupe_cases([EvalCase("a", "p", ["x"], "\uff43hat")])

    def test_dataset_rejects_compatibility_folding_impostors(self):
        # A halfwidth Katakana form, small form
        # variant, CJK radical, Kangxi radical,
        # enclosed letter or mathematical alphanumeric
        # reads as the plain spelling in listings yet
        # compares as a different case, so each
        # impersonates the clean id the same way a
        # fullwidth letter does.
        for bad_char, family in (
            ("\uff71", "halfwidth Katakana"),
            ("\ufe50", "small form variant"),
            ("\u2e80", "CJK radical supplement"),
            ("\u2f00", "Kangxi radical"),
            ("\u2460", "enclosed"),
            ("\U0001d400", "mathematical"),
        ):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "c' + bad_char + 'se-2", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_dataset(path)

    def test_fingerprint_and_dedupe_reject_compatibility_folding_impostors(self):
        # Direct callers bypassing the loader get
        # the same verdicts instead of a fingerprint
        # or dedup report naming cases nobody can
        # tell apart.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, family in (
            ("\uff71", "halfwidth Katakana"),
            ("\ufe50", "small form variant"),
            ("\u2e80", "CJK radical supplement"),
            ("\u2f00", "Kangxi radical"),
            ("\u2460", "enclosed"),
            ("\U0001d400", "mathematical"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                case_fingerprint(EvalCase("a", "p", ["x"], "ch" + bad_char + "t"))
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase("c" + bad_char + "se-1", "p", ["x"], "chat")])

    def test_dataset_fingerprint_and_dedupe_reject_new_compatibility_families(self):
        # A Roman numeral, superscript or subscript,
        # ordinal indicator, ligature, letterlike symbol
        # or squared letter reads as the plain spelling
        # in listings yet compares as a different case,
        # so each impersonates the clean id the same way
        # a fullwidth letter does.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, family in (
            ("\u2163", "Roman numeral"),
            ("\u00b2", "superscript or subscript"),
            ("\u00aa", "ordinal indicator"),
            ("\ufb01", "ligature"),
            ("\u2116", "letterlike symbol"),
            ("\U0001f130", "squared"),
        ):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "c' + bad_char + 'se-2", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_dataset(path)
            with self.assertRaisesRegex(ValueError, family):
                case_fingerprint(EvalCase("a", "p", ["x"], "ch" + bad_char + "t"))
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase("c" + bad_char + "se-1", "p", ["x"], "chat")])

    def test_dataset_fingerprint_and_dedupe_reject_enclosed_cjk_and_squared_latin_abbreviations(self):
        # An enclosed CJK form or squared Latin
        # abbreviation reads as the plain digits or
        # letters in listings yet compares as a
        # different case, so each impersonates the
        # clean id the same way an enclosed letter
        # does; project identities already rejected
        # both families, while plain ASCII stays valid.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, family in (
            ("\u3251", "enclosed CJK"),
            ("\u32bf", "enclosed CJK"),
            ("\u3371", "squared Latin abbreviation"),
            ("\u33ff", "squared Latin abbreviation"),
        ):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "c' + bad_char + 'se-2", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_dataset(path)
            with self.assertRaisesRegex(ValueError, family):
                case_fingerprint(EvalCase("a", "p", ["x"], "ch" + bad_char + "t"))
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase("c" + bad_char + "se-1", "p", ["x"], "chat")])

    def test_dataset_fingerprint_and_dedupe_reject_vertical_presentation_forms(self):
        # A vertical presentation form reads as the
        # plain punctuation in listings yet compares
        # as a different case, so it impersonates the
        # clean id; project identities already
        # rejected the family, the vertical colon
        # still fails as a colon, and plain ASCII
        # punctuation stays valid.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, family in (
            ("\ufe10", "vertical presentation form"),
            ("\ufe15", "vertical presentation form"),
            ("\ufe19", "vertical presentation form"),
            ("\ufe13", "colon"),
        ):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "c' + bad_char + 'se-2", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_dataset(path)
            with self.assertRaisesRegex(ValueError, family):
                case_fingerprint(EvalCase("a", "p", ["x"], "ch" + bad_char + "t"))
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase("c" + bad_char + "se-1", "p", ["x"], "chat")])

    def test_dataset_fingerprint_and_dedupe_reject_enclosed_supplement_and_segmented_digits(self):
        # An enclosed supplement digit or zero,
        # parenthesized Latin letter or segmented
        # digit reads as the plain digit or letter
        # in listings yet compares as a different
        # case, so each impersonates the clean id;
        # project identities already rejected all
        # four families, while plain ASCII stays
        # valid.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, family in (
            ("\U0001f100", "enclosed supplement digit"),
            ("\U0001f10b", "enclosed supplement zero"),
            ("\U0001f110", "parenthesized Latin"),
            ("\U0001fbf0", "segmented digit"),
        ):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "c' + bad_char + 'se-2", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_dataset(path)
            with self.assertRaisesRegex(ValueError, family):
                case_fingerprint(EvalCase("a", "p", ["x"], "ch" + bad_char + "t"))
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase("c" + bad_char + "se-1", "p", ["x"], "chat")])

    def test_dataset_fingerprint_and_dedupe_reject_cjk_vertical_and_ellipsis_forms(self):
        # A CJK vertical form or ellipsis reads as
        # the plain punctuation in listings yet
        # compares as a different case, so it
        # impersonates the clean id; project
        # identities already rejected both
        # families, the wavy low line still fails
        # as an underscore, and plain ASCII
        # punctuation stays valid.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, family in (
            ("\ufe30", "CJK vertical form"),
            ("\ufe35", "CJK vertical form"),
            ("\ufe4f", "underscore"),
            ("\u2025", "ellipsis"),
            ("\u2026", "ellipsis"),
        ):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "c' + bad_char + 'se-2", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_dataset(path)
            with self.assertRaisesRegex(ValueError, family):
                case_fingerprint(EvalCase("a", "p", ["x"], "ch" + bad_char + "t"))
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase("c" + bad_char + "se-1", "p", ["x"], "chat")])

    def test_dataset_fingerprint_and_dedupe_reject_fullwidth_angle_equals_rupee(self):
        # A fullwidth angle bracket, a
        # double-colon-equal or three
        # consecutive equals sign, or the
        # rupee sign folds to the plain ASCII
        # spelling yet compares as a different
        # case, so it impersonates the clean
        # id, while plain ASCII stays valid.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, family in (
            ("\uff1c", "angle"),
            ("\uff1e", "angle"),
            ("\u2a74", "equals"),
            ("\u2a76", "equals"),
            ("\u20a8", "currency"),
        ):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "c' + bad_char + 'se-2", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_dataset(path)
            with self.assertRaisesRegex(ValueError, family):
                case_fingerprint(EvalCase("a", "p", ["x"], "ch" + bad_char + "t"))
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase("c" + bad_char + "se-1", "p", ["x"], "chat")])

    def test_dataset_fingerprint_and_dedupe_reject_enclosing_and_non_ascii_digits(self):
        # A combining enclosing mark or a
        # non-ASCII decimal digit reads as the
        # plain spelling in listings yet
        # compares as a different case, so it
        # impersonates the clean id; project
        # identities already rejected both
        # families, while plain ASCII stays
        # valid.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, family in (
            ("\u20e3", "enclosing mark"),
            ("\u0488", "enclosing mark"),
            ("\u0660", "non-ASCII digit"),
            ("\u0966", "non-ASCII digit"),
        ):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "c' + bad_char + 'se-2", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_dataset(path)
            with self.assertRaisesRegex(ValueError, family):
                case_fingerprint(EvalCase("a", "p", ["x"], "ch" + bad_char + "t"))
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase("c" + bad_char + "se-1", "p", ["x"], "chat")])

    def test_dataset_fingerprint_and_dedupe_reject_symbol_markers(self):
        # A bullet, star, check, arrow,
        # geometric, heart or fullwidth
        # currency marker reads as a separator
        # or status badge in listings yet
        # compares as a different case, so it
        # impersonates the clean id; project
        # identities already rejected all of
        # these families, while plain ASCII
        # stays valid.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, family in (
            ("\u00b7", "bullet"),
            ("\u2022", "bullet"),
            ("\u2605", "star"),
            ("\u2610", "check"),
            ("\u2713", "check"),
            ("\u2190", "arrow"),
            ("\u25a0", "geometric"),
            ("\u2661", "heart"),
            ("\u2764", "heart"),
            ("\uffe0", "currency"),
            ("\uffe5", "currency"),
        ):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "c' + bad_char + 'se-2", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_dataset(path)
            with self.assertRaisesRegex(ValueError, family):
                case_fingerprint(EvalCase("a", "p", ["x"], "ch" + bad_char + "t"))
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase("c" + bad_char + "se-1", "p", ["x"], "chat")])

    def test_dataset_fingerprint_and_dedupe_reject_negative_enclosed_and_regional_forms(self):
        # A dingbat circled digit, negative circled
        # or squared letter, squared word or
        # regional indicator reads as the plain
        # digit or letters in listings yet compares
        # as a different case, so each impersonates
        # the clean id; project identities already
        # rejected all of these families, while
        # plain ASCII stays valid.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, family in (
            ("\u2776", "dingbat circled"),
            ("\u2793", "dingbat circled"),
            ("\U0001f150", "negative circled"),
            ("\U0001f170", "negative squared"),
            ("\U0001f18a", "negative squared abbreviation"),
            ("\U0001f191", "squared word"),
            ("\U0001f1e6", "regional indicator"),
            ("\U0001f12a", "enclosed supplement letter"),
        ):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "c' + bad_char + 'se-2", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_dataset(path)
            with self.assertRaisesRegex(ValueError, family):
                case_fingerprint(EvalCase("a", "p", ["x"], "ch" + bad_char + "t"))
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase("c" + bad_char + "se-1", "p", ["x"], "chat")])

    def test_dataset_fingerprint_and_dedupe_reject_fraction_and_presentation_forms(self):
        # A vulgar fraction or presentation form
        # reads as the plain spelling in listings
        # yet compares as a different case, so it
        # impersonates the clean id; project
        # identities already rejected both
        # families, the byte order mark still
        # fails as invisible, and plain ASCII
        # stays valid.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, family in (
            ("\u00bc", "fraction"),
            ("\u2150", "fraction"),
            ("\ufb13", "presentation form"),
            ("\ufb50", "arabic presentation form"),
            ("\ufe70", "arabic presentation form"),
            ("\ufeff", "invisible"),
        ):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "c' + bad_char + 'se-2", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_dataset(path)
            with self.assertRaisesRegex(ValueError, family):
                case_fingerprint(EvalCase("a", "p", ["x"], "ch" + bad_char + "t"))
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase("c" + bad_char + "se-1", "p", ["x"], "chat")])

    def test_dataset_fingerprint_and_dedupe_reject_lookalike_letters(self):
        # A small capital, IPA extension, spacing
        # modifier or Latin Extended letter reads as the
        # plain Latin letter it resembles in listings yet
        # compares as a different case, so each
        # impersonates the clean id the same way a
        # lookalike letter does.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, family in (
            ("\u1d00", "small capital"),
            ("\u0259", "IPA extension"),
            ("\u02b0", "spacing modifier"),
            ("\u0101", "Latin Extended-A"),
            ("\u1e01", "Latin Extended Additional"),
        ):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "c' + bad_char + 'se-2", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_dataset(path)
            with self.assertRaisesRegex(ValueError, family):
                case_fingerprint(EvalCase("a", "p", ["x"], "ch" + bad_char + "t"))
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase("c" + bad_char + "se-1", "p", ["x"], "chat")])

    def test_dataset_fingerprint_and_dedupe_reject_dot_slash_whitespace_and_decomposed(self):
        # A dot-shaped or slash-shaped character reads as
        # the separator in listings yet compares as a
        # different case, a non-plain-space whitespace
        # character renders as a plain space, and a
        # decomposed spelling renders as the composed
        # spelling, so each impersonates the clean id or
        # intent the same way a lookalike letter does.
        # The loader, the fingerprint and the dedupe all
        # reject them, so a direct caller bypassing the
        # loader gets the same verdicts.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_id, bad_intent, family in (
            ("case\u20242", "chat\u2024support", "dot"),
            ("case\ufe522", "chat\ufe52support", "dot"),
            ("case\uff0f2", "chat\uff0fsupport", "slash"),
            ("case\u00a02", "chat\u00a0support", "whitespace"),
            # A combining acute beside a plain "e" is
            # decomposed only where the base letter has
            # a composed form, so the decomposed
            # spelling is a full "cafe" with the accent
            # beside its "e", not an accent beside a
            # "t" that has no composed form.
            ("cafe\u0301-2", "cafe\u0301", "decomposed"),
        ):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "' + bad_id + '", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_dataset(path)
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"], '
                '"intent": "' + bad_intent + '"}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_dataset(path)
            with self.assertRaisesRegex(ValueError, family):
                case_fingerprint(EvalCase("a", "p", ["x"], bad_intent))
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase(bad_id, "p", ["x"], "chat")])
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase("a", "p", ["x"], bad_intent)])

    def test_dataset_fingerprint_and_dedupe_reject_dash_impostors(self):
        # A dash-shaped character reads as the hyphen
        # separator in listings yet compares as a
        # different case, so it impersonates the clean
        # id or intent the same way a dot impostor does:
        # the loader, the fingerprint and the dedupe all
        # reject it, while a plain hyphen-minus stays a
        # usable id and intent. The hyphen bullet, two-em
        # and three-em dashes are dash-shaped too, even
        # though the first is other punctuation and the
        # last two are newer dash punctuation.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, pattern in (
            ("\u2010", "dash impersonator"),            ("\u2011", "dash impersonator"),            ("\u2012", "dash impersonator"),            ("\u2013", "dash impersonator"),            ("\u2014", "dash impersonator"),            ("\u2015", "dash impersonator"),            ("\u2212", "dash impersonator"),            ("\ufe58", "dash impersonator"),            ("\ufe63", "dash impersonator"),            ("\uff0d", "dash impersonator"),            ("\u2043", "dash impersonator"),            ("\u2e3a", "dash impersonator"),            ("\u2e3b", "dash impersonator"),        ):
            bad_id = "case" + bad_char + "2"
            bad_intent = "chat" + bad_char + "support"
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "' + bad_id + '", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    load_dataset(path)
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"], '
                '"intent": "' + bad_intent + '"}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    load_dataset(path)
            with self.assertRaisesRegex(ValueError, pattern):
                case_fingerprint(EvalCase("a", "p", ["x"], bad_intent))
            with self.assertRaisesRegex(ValueError, pattern):
                dedupe_cases([EvalCase(bad_id, "p", ["x"], "chat")])
            with self.assertRaisesRegex(ValueError, pattern):
                dedupe_cases([EvalCase("a", "p", ["x"], bad_intent)])
        rows = (
            '{"id": "case-1", "prompt": "p", "expected_contains": ["x"], '
            '"intent": "chat-support"}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.jsonl"
            path.write_text(rows, encoding="utf-8")
            self.assertEqual(len(load_dataset(path)), 1)

    def test_dataset_fingerprint_and_dedupe_reject_underscore_quote_and_asterisk_impostors(self):
        # A non-ASCII underscore, typographic quote
        # or asterisk-shaped symbol reads as the
        # separator, quote or wildcard character in
        # listings yet compares as a different case, so
        # it impersonates the clean id or intent the
        # same way a dash impostor does: the loader,
        # the fingerprint and the dedupe all reject it,
        # while a plain ASCII underscore or apostrophe
        # stays a usable id and intent. The
        # modifier-letter apostrophes fail with the
        # quote reason, not the spacing-modifier one.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, pattern in (
            ("\uff3f", "underscore impersonator"),
            ("\u203f", "underscore impersonator"),
            ("\u2040", "underscore impersonator"),
            ("\ufe4f", "underscore impersonator"),
            ("\u2017", "underscore impersonator"),
            ("\u2019", "quote impersonator"),
            ("\u201c", "quote impersonator"),
            ("\u02b9", "quote impersonator"),
            ("\u02ba", "quote impersonator"),
            ("\u02bb", "quote impersonator"),
            ("\u02bc", "quote impersonator"),
            ("\u201a", "quote impersonator"),
            ("\u201e", "quote impersonator"),
            ("\uff02", "quote impersonator"),
            ("\uff07", "quote impersonator"),
            ("\u2032", "quote impersonator"),
            ("\u204e", "asterisk impersonator"),
            ("\u00ab", "quote impersonator"),
            ("\u00bb", "quote impersonator"),
            ("\u05f3", "quote impersonator"),
            ("\u05f4", "quote impersonator"),
            ("\u201b", "quote impersonator"),
            ("\u201f", "quote impersonator"),
            ("\u275b", "quote impersonator"),
            ("\u275c", "quote impersonator"),
            ("\u275d", "quote impersonator"),
            ("\u275e", "quote impersonator"),
            ("\u275f", "quote impersonator"),
            ("\u2760", "quote impersonator"),
            ("\u2e42", "quote impersonator"),
            ("\u301d", "quote impersonator"),
            ("\u301e", "quote impersonator"),
            ("\u301f", "quote impersonator"),
            ("\u2217", "asterisk impersonator"),
            ("\u2731", "asterisk impersonator"),
            ("\uff0a", "asterisk impersonator"),
            ("\uff08", "parenthesis impersonator"),
            ("\uff09", "parenthesis impersonator"),
            ("\uff5f", "parenthesis impersonator"),
            ("\uff60", "parenthesis impersonator"),
            ("\u2768", "parenthesis impersonator"),
            ("\u2769", "parenthesis impersonator"),
            ("\u27ee", "parenthesis impersonator"),
            ("\u27ef", "parenthesis impersonator"),
            ("\u2985", "parenthesis impersonator"),
            ("\u2986", "parenthesis impersonator"),
            ("\u2e28", "parenthesis impersonator"),
            ("\u2e29", "parenthesis impersonator"),
            ("\uff3b", "bracket impersonator"),
            ("\uff3d", "bracket impersonator"),
            ("\u3010", "bracket impersonator"),
            ("\u3011", "bracket impersonator"),
            ("\u3014", "bracket impersonator"),
            ("\u3015", "bracket impersonator"),
            ("\u3016", "bracket impersonator"),
            ("\u3017", "bracket impersonator"),
            ("\u301a", "bracket impersonator"),
            ("\u301b", "bracket impersonator"),
            ("\u27e6", "bracket impersonator"),
            ("\u27e7", "bracket impersonator"),
            ("\u298b", "bracket impersonator"),
            ("\u298c", "bracket impersonator"),
            ("\u2772", "bracket impersonator"),
            ("\u2773", "bracket impersonator"),
            ("\u2e26", "bracket impersonator"),
            ("\u2e27", "bracket impersonator"),
            ("\uff5b", "brace impersonator"),
            ("\uff5d", "brace impersonator"),
            ("\u2983", "brace impersonator"),
            ("\u2984", "brace impersonator"),
            ("\u2774", "brace impersonator"),
            ("\u2775", "brace impersonator"),
            ("\u3008", "angle impersonator"),
            ("\u3009", "angle impersonator"),
            ("\u300a", "angle impersonator"),
            ("\u300b", "angle impersonator"),
            ("\u27e8", "angle impersonator"),
            ("\u27e9", "angle impersonator"),
            ("\u29fc", "angle impersonator"),
            ("\u29fd", "angle impersonator"),
            ("\u2039", "angle impersonator"),
            ("\u203a", "angle impersonator"),
            ("\u02c2", "angle impersonator"),
            ("\u02c3", "angle impersonator"),
            ("\u276e", "angle impersonator"),
            ("\u276f", "angle impersonator"),
        ):
            bad_id = "case" + bad_char + "2"
            bad_intent = "chat" + bad_char + "support"
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "' + bad_id + '", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    load_dataset(path)
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"], '
                '"intent": "' + bad_intent + '"}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    load_dataset(path)
            with self.assertRaisesRegex(ValueError, pattern):
                case_fingerprint(EvalCase("a", "p", ["x"], bad_intent))
            with self.assertRaisesRegex(ValueError, pattern):
                dedupe_cases([EvalCase(bad_id, "p", ["x"], "chat")])
            with self.assertRaisesRegex(ValueError, pattern):
                dedupe_cases([EvalCase("a", "p", ["x"], bad_intent)])
        rows = (
            '{"id": "case_1", "prompt": "p", "expected_contains": ["x"], '
            '"intent": "don\'t"}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.jsonl"
            path.write_text(rows, encoding="utf-8")
            self.assertEqual(len(load_dataset(path)), 1)

    def test_dataset_fingerprint_and_dedupe_reject_pipe_tilde_caret_hash_ampersand_question_exclamation_plus_cross_division_grave_impostors(self):
        # A pipe-, tilde-, caret-, hash-, ampersand-,
        # question-, exclamation-, plus-, cross-,
        # division- or grave-shaped character reads as
        # the separator or marker in listings yet
        # compares as a different case, so it
        # impersonates the clean id or intent the same
        # way an angle impostor does: the loader, the
        # fingerprint and the dedupe all reject it,
        # while a plain ASCII pipe or tilde stays a
        # usable id and intent. The dental click and
        # modifier-letter vertical lines fail with the
        # pipe reason, not the Latin Extended-B or
        # spacing-modifier one, the turned ampersand
        # with the ampersand reason, not the
        # letterlike-symbol one, and the combining
        # tilde with the tilde reason, not the
        # decomposed one.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, pattern in (
            ("\uff5c", "pipe impersonator"),
            ("\u2223", "pipe impersonator"),
            ("\u2016", "pipe impersonator"),
            ("\u2758", "pipe impersonator"),
            ("\u23b8", "pipe impersonator"),
            ("\u01c0", "pipe impersonator"),
            ("\u02c8", "pipe impersonator"),
            ("\u02cc", "pipe impersonator"),
            ("\uff5e", "tilde impersonator"),
            ("\u223c", "tilde impersonator"),
            ("\u223d", "tilde impersonator"),
            ("\ufe4b", "tilde impersonator"),
            ("\u0303", "tilde impersonator"),
            ("\uff3e", "caret impersonator"),
            ("\u2038", "caret impersonator"),
            ("\u2303", "caret impersonator"),
            ("\uff03", "hash impersonator"),
            ("\u266f", "hash impersonator"),
            ("\u2317", "hash impersonator"),
            ("\uff06", "ampersand impersonator"),
            ("\u204a", "ampersand impersonator"),
            ("\u214b", "ampersand impersonator"),
            ("\uff1f", "question impersonator"),
            ("\u00bf", "question impersonator"),
            ("\u2047", "question impersonator"),
            ("\u2048", "question impersonator"),
            ("\u203d", "question impersonator"),
            ("\uff01", "exclamation impersonator"),
            ("\u00a1", "exclamation impersonator"),
            ("\u203c", "exclamation impersonator"),
            ("\u2049", "exclamation impersonator"),
            ("\uff0b", "plus impersonator"),
            ("\u229e", "plus impersonator"),
            ("\u2795", "plus impersonator"),
            ("\u271a", "plus impersonator"),
            ("\u271b", "plus impersonator"),
            ("\u00d7", "cross impersonator"),
            ("\u2715", "cross impersonator"),
            ("\u2716", "cross impersonator"),
            ("\u2717", "cross impersonator"),
            ("\u2718", "cross impersonator"),
            ("\u2a2f", "cross impersonator"),
            ("\u271c", "cross impersonator"),
            ("\u2629", "cross impersonator"),
            ("\u00f7", "division impersonator"),
            ("\u27cc", "division impersonator"),
            ("\uff40", "grave impersonator"),
            ("\u2035", "grave impersonator"),
            ("\uff0c", "comma impersonator"),
            ("\u3001", "comma impersonator"),
            ("\u060c", "comma impersonator"),
            ("\uff64", "comma impersonator"),
            ("\u2e32", "comma impersonator"),
            ("\u2e34", "comma impersonator"),
            ("\uff04", "dollar impersonator"),
            ("\uff05", "percent impersonator"),
            ("\u066a", "percent impersonator"),
            ("\u2030", "percent impersonator"),
            ("\u2031", "percent impersonator"),
            ("\uff1d", "equals impersonator"),
            ("\u2248", "equals impersonator"),
            ("\u2261", "equals impersonator"),
            ("\u2550", "equals impersonator"),
            ("\u2a75", "equals impersonator"),
            ("\uff20", "at-sign impersonator"),
            ("\uff3c", "backslash impersonator"),
            ("\u2216", "backslash impersonator"),
        ):
            bad_id = "case" + bad_char + "2"
            bad_intent = "chat" + bad_char + "support"
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "' + bad_id + '", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    load_dataset(path)
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"], '
                '"intent": "' + bad_intent + '"}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    load_dataset(path)
            with self.assertRaisesRegex(ValueError, pattern):
                case_fingerprint(EvalCase("a", "p", ["x"], bad_intent))
            with self.assertRaisesRegex(ValueError, pattern):
                dedupe_cases([EvalCase(bad_id, "p", ["x"], "chat")])
            with self.assertRaisesRegex(ValueError, pattern):
                dedupe_cases([EvalCase("a", "p", ["x"], bad_intent)])
        rows = (
            '{"id": "case|1", "prompt": "p", "expected_contains": ["x"], '
            '"intent": "chat~support"}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.jsonl"
            path.write_text(rows, encoding="utf-8")
            self.assertEqual(len(load_dataset(path)), 1)

    def test_dataset_rejects_comma_dollar_percent_equals_at_and_backslash_impostor_field_text(self):
        # A comma-, dollar-, percent-, equals-,
        # at-sign- or backslash-shaped character in a
        # dataset text field (intent, module, route,
        # expected intent or expected route) reads as
        # the separator or marker in listings yet
        # compares as a different identity, so it splits
        # one intent into two groups the same way a
        # grave impostor does. A plain comma, dollar
        # sign, percent sign, equals sign, commercial
        # at or backslash stays valid in a field.
        for bad_char, family in (
            ("\uff0c", "comma"),
            ("\u3001", "comma"),
            ("\u060c", "comma"),
            ("\uff64", "comma"),
            ("\u2e32", "comma"),
            ("\u2e34", "comma"),
            ("\uff04", "dollar"),
            ("\uff05", "percent"),
            ("\u066a", "percent"),
            ("\u2030", "percent"),
            ("\u2031", "percent"),
            ("\uff1d", "equals"),
            ("\u2248", "equals"),
            ("\u2261", "equals"),
            ("\u2550", "equals"),
            ("\u2a75", "equals"),
            ("\uff20", "at-sign"),
            ("\uff3c", "backslash"),
            ("\u2216", "backslash"),
        ):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"], '
                '"route": "chat' + bad_char + 'support"}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_dataset(path)
        rows = (
            '{"id": "case-1", "prompt": "p", "expected_contains": ["x"], '
            '"route": "chat,support"}\n'
            '{"id": "case-2", "prompt": "q", "expected_contains": ["y"], '
            '"route": "chat$support"}\n'
            '{"id": "case-3", "prompt": "r", "expected_contains": ["z"], '
            '"route": "chat%support"}\n'
            '{"id": "case-4", "prompt": "s", "expected_contains": ["w"], '
            '"route": "chat=support"}\n'
            '{"id": "case-5", "prompt": "t", "expected_contains": ["v"], '
            '"route": "chat@support"}\n'
            '{"id": "case-6", "prompt": "u", "expected_contains": ["u"], '
            '"route": "chat\\\\support"}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.jsonl"
            path.write_text(rows, encoding="utf-8")
            self.assertEqual(len(load_dataset(path)), 6)

    def test_dataset_fingerprint_and_dedupe_reject_colon_and_semicolon_impostor_identities(self):
        # A colon- or semicolon-shaped character in a
        # case id, intent or dataset text field reads
        # as the port or parameter separator in
        # listings yet compares as a different
        # identity, so it impersonates the clean
        # spelling the same way a comma impostor
        # does; the endpoint checks already rejected
        # both families, but the identity checks
        # carried neither. A plain colon or
        # semicolon stays valid in every site.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char, family in (
            ("\uff1a", "colon"), ("\u2236", "colon"),
            ("\u0589", "colon"), ("\ufe13", "colon"),
            ("\uff1b", "semicolon"), ("\u061b", "semicolon"),
            ("\u1364", "semicolon"), ("\u204f", "semicolon"),
            ("\u236e", "semicolon"), ("\u2e35", "semicolon"),
        ):
            bad_id = "case" + bad_char + "2"
            bad_intent = "chat" + bad_char + "support"
            for rows in (
                '{"id": "' + bad_id + '", "prompt": "p", '
                '"expected_contains": ["x"]}\n',
                '{"id": "case-1", "prompt": "p", '
                '"expected_contains": ["x"], "route": "'
                + bad_intent + '"}\n',
            ):
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "dataset.jsonl"
                    path.write_text(rows, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, family):
                        load_dataset(path)
            with self.assertRaisesRegex(ValueError, family):
                case_fingerprint(EvalCase("a", "p", ["x"], bad_intent))
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase(bad_id, "p", ["x"], "chat")])
            with self.assertRaisesRegex(ValueError, family):
                dedupe_cases([EvalCase("a", "p", ["x"], bad_intent)])
        rows = (
            '{"id": "case:1", "prompt": "p", "expected_contains": ["x"], '
            '"intent": "chat:support", "route": "chat:support"}\n'
            '{"id": "case;2", "prompt": "q", "expected_contains": ["y"], '
            '"intent": "chat;support", "route": "chat;support"}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.jsonl"
            path.write_text(rows, encoding="utf-8")
            self.assertEqual(len(load_dataset(path)), 2)
        self.assertTrue(
            case_fingerprint(EvalCase("a", "p", ["x"], "chat:support"))
        )
        kept, _ = dedupe_cases(
            [EvalCase("case;1", "p", ["x"], "chat;support")]
        )
        self.assertEqual(len(kept), 1)

    def test_client_and_evaluate_reject_new_compatibility_and_lookalike_model_names(self):
        # A model name carrying a Roman numeral,
        # superscript, ordinal indicator, ligature,
        # letterlike symbol, squared letter, small
        # capital, IPA extension, spacing modifier or
        # Latin Extended letter reads as the plain
        # spelling in listings yet names a different
        # model at the endpoint, so the endpoint client
        # and the evaluate guard both reject it before
        # any case runs, while a clean model name works.
        calls = []

        for bad_model, family in (
            ("gpt-\u2163", "Roman numeral"),
            ("model\u00b2", "superscript or subscript"),
            ("model\u00aa", "ordinal indicator"),
            ("\ufb01nal-model", "ligature"),
            ("model-\u2116", "letterlike symbol"),
            ("model-\U0001f130", "squared"),
            ("gr\u1d00vion-model", "small capital"),
            ("model-\u0259", "IPA extension"),
            ("model-\u0101", "Latin Extended-A"),
            ("model-\u02b0", "spacing modifier"),
            ("model-\u1e01", "Latin Extended Additional"),
        ):

            class LookalikeModelClient:
                model = bad_model

                def complete(self, prompt):
                    calls.append(prompt)
                    return "the expectedphrase appears here"

            case = EvalCase("c1", "say the word", ["expectedphrase"], "chat")
            with self.assertRaisesRegex(ValueError, family):
                evaluate([case], LookalikeModelClient())
            with self.assertRaisesRegex(ValueError, family):
                OpenAICompatibleClient(
                    base_url="http://localhost:9/v1",
                    model=bad_model,
                    api_key="<redacted>",
                )
        self.assertEqual(calls, [])
        client = OpenAICompatibleClient(
            base_url="http://localhost:9/v1", model="gravion-1", api_key="<redacted>"
        )
        self.assertEqual(client.model, "gravion-1")

    def test_non_lookalike_cyrillic_and_greek_letters_stay_valid(self):
        # Only the letters that look like Latin
        # letters or digits are rejected; other
        # Cyrillic and Greek letters stay valid
        # identities.
        rows = (
            '{"id": "case-\u0436", "prompt": "p", "expected_contains": ["x"], "intent": "\u044f"}\n'
            '{"id": "case-\u03b8", "prompt": "q", "expected_contains": ["y"], "intent": "\u03bb"}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.jsonl"
            path.write_text(rows, encoding="utf-8")
            cases = load_dataset(path)
        self.assertEqual([case.case_id for case in cases], ["case-\u0436", "case-\u03b8"])

    def test_dataset_rejects_blank_rendering_case_id_and_intent(self):
        # A blank-rendering character shows as nothing
        # in listings yet compares as a different case
        # or intent, so it impersonates the clean
        # spelling the same way an invisible character
        # does. A variation selector and a combining
        # grapheme joiner both render blank.
        for bad_char in ("\ufe0f", "\u034f"):
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"]}\n'
                '{"id": "c' + bad_char + 'se-2", "prompt": "q", "expected_contains": ["y"]}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "blank-rendering"):
                    load_dataset(path)
            rows = (
                '{"id": "case-1", "prompt": "p", "expected_contains": ["x"], '
                f'"intent": "ch{bad_char}t"}}\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "dataset.jsonl"
                path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "blank-rendering"):
                    load_dataset(path)

    def test_fingerprint_and_dedupe_reject_blank_rendering_intent_and_id(self):
        # Direct callers bypassing the loader get
        # the same verdicts instead of a fingerprint
        # or dedup report naming cases nobody can
        # tell apart.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        for bad_char in ("\ufe0f", "\u034f"):
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                case_fingerprint(EvalCase("a", "p", ["x"], "ch" + bad_char + "t"))
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                dedupe_cases([EvalCase("c" + bad_char + "se-1", "p", ["x"], "chat")])
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                dedupe_cases([EvalCase("a", "p", ["x"], "ch" + bad_char + "t")])


class TokenlessPromptFingerprintTests(unittest.TestCase):
    def test_distinct_tokenless_prompts_are_not_exact_duplicates(self):
        # Prompts with no word tokens ("???" vs "!!!")
        # tokenize to the empty string; fingerprinting
        # that alone would dedupe two different cases as
        # exact duplicates.
        from gravion_trainner.evaluator import case_fingerprint, dedupe_cases

        question = EvalCase("a", "???", ["x"], "chat")
        bang = EvalCase("b", "!!!", ["y"], "chat")
        self.assertNotEqual(case_fingerprint(question), case_fingerprint(bang))
        cases = [question, bang, EvalCase("c", "???", ["x"], "chat")]
        kept, report = dedupe_cases(cases)
        self.assertEqual([case.case_id for case in kept], ["a", "b"])
        self.assertEqual(report["removed"], 1)
        self.assertEqual(report["duplicates"][0]["kind"], "exact")


class EvaluateClientModelTests(unittest.TestCase):
    def test_evaluate_requires_a_usable_model_name_before_running(self):
        # The report names the model that produced
        # every output: a client without a usable
        # model name must fail before any case runs,
        # not crash on the report after every case
        # already ran or file results under a name
        # nobody can review.
        calls = []

        class NoModelClient:
            def complete(self, prompt):
                calls.append(prompt)
                return "the expectedphrase appears here"

        class BadModelClient:
            model = 123

            def complete(self, prompt):
                calls.append(prompt)
                return "the expectedphrase appears here"

        class BlankModelClient:
            model = "   "

            def complete(self, prompt):
                calls.append(prompt)
                return "the expectedphrase appears here"

        case = EvalCase("c1", "say the word", ["expectedphrase"], "chat")
        for client in (NoModelClient(), BadModelClient(), BlankModelClient()):
            with self.assertRaises(ValueError):
                evaluate([case], client)
        self.assertEqual(calls, [])

    def test_evaluate_rejects_fullwidth_model_name_before_running(self):
        # A fullwidth letter in the model name reads
        # as the ASCII spelling in the report yet files
        # the results under a different model, so it
        # fails before any case runs, as an invisible
        # character does.
        calls = []

        class FullwidthModelClient:
            model = "\uff46ake-model"

            def complete(self, prompt):
                calls.append(prompt)
                return "the expectedphrase appears here"

        case = EvalCase("c1", "say the word", ["expectedphrase"], "chat")
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            evaluate([case], FullwidthModelClient())
        self.assertEqual(calls, [])

    def test_evaluate_rejects_compatibility_folding_model_name_before_running(self):
        # A mathematical alphanumeric in the model
        # name reads as the plain spelling in the
        # report yet files the results under a
        # different model, so it fails before any case
        # runs, as a fullwidth letter does.
        calls = []

        class MathModelClient:
            model = "\U0001d400ake-model"

            def complete(self, prompt):
                calls.append(prompt)
                return "the expectedphrase appears here"

        case = EvalCase("c1", "say the word", ["expectedphrase"], "chat")
        with self.assertRaisesRegex(ValueError, "mathematical"):
            evaluate([case], MathModelClient())
        self.assertEqual(calls, [])

    def test_evaluate_rejects_cyrillic_and_greek_lookalike_model_names(self):
        # A lookalike letter in the model name reads as
        # the Latin letter or digit it resembles in the
        # report yet files the results under a different
        # model, so it fails before any case runs, as a
        # fullwidth letter does. The endpoint client
        # rejects the same names instead of sending a
        # lookalike model identifier to the endpoint,
        # while a non-lookalike Cyrillic or Greek letter
        # stays a usable model name.
        calls = []

        for bad_model, family in (
            ("сhat-model", "Cyrillic lookalike"),
            ("\u03b1lpha-model", "Greek lookalike"),
        ):

            class LookalikeModelClient:
                model = bad_model

                def complete(self, prompt):
                    calls.append(prompt)
                    return "the expectedphrase appears here"

            case = EvalCase("c1", "say the word", ["expectedphrase"], "chat")
            with self.assertRaisesRegex(ValueError, family):
                evaluate([case], LookalikeModelClient())
            with self.assertRaisesRegex(ValueError, family):
                OpenAICompatibleClient(
                    base_url="http://localhost:9/v1",
                    model=bad_model,
                    api_key="key",
                )
        self.assertEqual(calls, [])
        client = OpenAICompatibleClient(
            base_url="http://localhost:9/v1", model="ж-model", api_key="key"
        )
        self.assertEqual(client.model, "ж-model")

    def test_evaluate_rejects_blank_rendering_model_name_before_running(self):
        # A blank-rendering character in the model name
        # shows as nothing in the report yet files the
        # results under a different model, so it fails
        # before any case runs, as a lookalike letter
        # does. The endpoint client rejects the same
        # names instead of sending a blank-rendering
        # model identifier to the endpoint.
        calls = []

        for bad_model in ("ch\ufe0fat-model", "ch\u034fat-model"):

            class BlankModelClient:
                model = bad_model

                def complete(self, prompt):
                    calls.append(prompt)
                    return "the expectedphrase appears here"

            case = EvalCase("c1", "say the word", ["expectedphrase"], "chat")
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                evaluate([case], BlankModelClient())
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                OpenAICompatibleClient(
                    base_url="http://localhost:9/v1",
                    model=bad_model,
                    api_key="key",
                )
        self.assertEqual(calls, [])


    def test_client_rejects_fullwidth_and_compatibility_model_name(self):
        # The evaluate guard already rejects the same
        # names from a duck-typed client, but the
        # endpoint client itself accepted them and
        # would send a fullwidth or compatibility
        # folding model identifier to the endpoint,
        # filing results under a model nobody can
        # match to the endpoint, as a lookalike
        # letter does. A non-folding letter stays a
        # usable model name.
        for bad_model, family in (
            ("\uff46ullwidth-model", "fullwidth"),
            ("model-\uff11\uff12\uff13", "fullwidth"),
            ("\U0001d400ath-model", "mathematical"),
            ("\u24d6nclosed-model", "enclosed"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                OpenAICompatibleClient(
                    base_url="http://localhost:9/v1",
                    model=bad_model,
                    api_key="key",
                )
        client = OpenAICompatibleClient(
            base_url="http://localhost:9/v1", model="plain-model", api_key="key"
        )
        self.assertEqual(client.model, "plain-model")

    def test_client_rejects_homograph_base_url_hostname(self):
        # A lookalike, fullwidth, dot-variant or
        # compatibility-folding character in the host
        # reads as the stated endpoint in listings yet
        # names a different host, so the API key
        # would travel to an endpoint nobody can
        # match to the one stated, as a lookalike
        # model name does. A plain hostname stays
        # usable.
        for bad_url, family in (
            ("https://\u0430pi.example.com/v1", "Cyrillic lookalike"),
            ("https://\uff45xample.com/v1", "fullwidth"),
            ("https://example\u3002com/v1", "dot impersonator"),
            ("https://example\uff0ecom/v1", "dot impersonator"),
            ("https://\U0001d400xample.com/v1", "mathematical"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                OpenAICompatibleClient(
                    base_url=bad_url, model="plain-model", api_key="key"
                )
    def test_client_and_evaluate_reject_decomposed_model_name(self):
        # A decomposed spelling (a base letter beside
        # its combining mark) renders as the composed
        # spelling in listings yet compares as a
        # different model, so it files results under a
        # model nobody can match to the endpoint, as a
        # fullwidth letter does. The endpoint client
        # rejects it instead of sending it, the
        # evaluate guard rejects the same name from a
        # duck-typed client before any case runs, and
        # the composed spelling stays a usable model
        # name.
        calls = []

        class DecomposedModelClient:
            model = "cafe\u0301-model"

            def complete(self, prompt):
                calls.append(prompt)
                return "the expectedphrase appears here"

        case = EvalCase("c1", "say the word", ["expectedphrase"], "chat")
        with self.assertRaisesRegex(ValueError, "decomposed"):
            evaluate([case], DecomposedModelClient())
        with self.assertRaisesRegex(ValueError, "decomposed"):
            OpenAICompatibleClient(
                base_url="http://localhost:9/v1",
                model="cafe\u0301-model",
                api_key="key",
            )
        self.assertEqual(calls, [])
        client = OpenAICompatibleClient(
            base_url="http://localhost:9/v1",
            model="caf\u00e9-model",
            api_key="key",
        )
        self.assertEqual(client.model, "caf\u00e9-model")

    def test_client_and_evaluate_reject_dot_and_slash_impostor_model_names(self):
        # A dot- or slash-shaped character in the
        # model name reads as the separator in
        # listings yet names a different model at the
        # endpoint, so it files results under a model
        # nobody can match to the endpoint, as a
        # decomposed spelling does. The endpoint
        # client rejects it instead of sending it,
        # the evaluate guard rejects the same name
        # from a duck-typed client before any case
        # runs, and a plain slash and dot stay usable
        # model-name separators.
        calls = []

        class ImpostorModelClient:
            def __init__(self, model):
                self.model = model

            def complete(self, prompt):
                calls.append(prompt)
                return "the expectedphrase appears here"

        case = EvalCase("c1", "say the word", ["expectedphrase"], "chat")
        for bad_model, family in (
            ("gpt\uff0f4", "slash impersonator"),
            ("gpt\u20444", "slash impersonator"),
            ("gpt\u22154", "slash impersonator"),
            ("gpt\u30024", "dot impersonator"),
            ("gpt\u20244", "dot impersonator"),
            ("gpt\uff0e4", "dot impersonator"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                evaluate([case], ImpostorModelClient(bad_model))
            with self.assertRaisesRegex(ValueError, family):
                OpenAICompatibleClient(
                    base_url="http://localhost:9/v1",
                    model=bad_model,
                    api_key="<redacted>",
                )
        self.assertEqual(calls, [])
        client = OpenAICompatibleClient(
            base_url="http://localhost:9/v1", model="org/model-1.0", api_key="k"
        )
        self.assertEqual(client.model, "org/model-1.0")

    def test_client_and_evaluate_reject_dash_impostor_model_names(self):
        # A dash-shaped character in the model name
        # reads as the hyphen separator in listings
        # yet names a different model at the endpoint,
        # so it files results under a model nobody can
        # match to the endpoint, as a dot or slash
        # impostor does: the endpoint client rejects
        # it instead of sending it, the evaluate guard
        # rejects the same name from a duck-typed
        # client before any case runs, and a plain
        # hyphen-minus stays a usable model-name
        # separator.
        calls = []

        class DashImpostorModelClient:
            def __init__(self, model):
                self.model = model

            def complete(self, prompt):
                calls.append(prompt)
                return "the expectedphrase appears here"

        case = EvalCase("c1", "say the word", ["expectedphrase"], "chat")
        for bad_model in (
            "gpt\u20104",
            "gpt\u20114",
            "gpt\u20124",
            "gpt\u20134",
            "gpt\u20144",
            "gpt\u20154",
            "gpt\u22124",
            "gpt\uff0d4",
            "gpt\u20434",
            "gpt\u2e3a4",
            "gpt\u2e3b4",
        ):
            with self.assertRaisesRegex(ValueError, "dash impersonator"):
                evaluate([case], DashImpostorModelClient(bad_model))
            with self.assertRaisesRegex(ValueError, "dash impersonator"):
                OpenAICompatibleClient(
                    base_url="http://localhost:9/v1",
                    model=bad_model,
                    api_key="<redacted>",
                )
        self.assertEqual(calls, [])
        client = OpenAICompatibleClient(
            base_url="http://localhost:9/v1", model="gpt-4", api_key="k"
        )
        self.assertEqual(client.model, "gpt-4")

    def test_client_and_evaluate_reject_underscore_quote_and_asterisk_impostor_model_names(self):
        # A non-ASCII underscore, typographic quote
        # or asterisk-shaped symbol in the model name
        # reads as the separator, quote or wildcard
        # in listings yet names a different model at
        # the endpoint, so it files results under a
        # model nobody can match to the endpoint, as
        # a dot or slash impostor does. The endpoint
        # client rejects it instead of sending it,
        # the evaluate guard rejects the same name
        # from a duck-typed client before any case
        # runs, and a plain ASCII asterisk stays a
        # usable model-name character. The
        # modifier-letter apostrophes fail with the
        # quote reason, not the spacing-modifier one.
        calls = []

        class QuoteAsteriskImpostorModelClient:
            def __init__(self, model):
                self.model = model

            def complete(self, prompt):
                calls.append(prompt)
                return "the expectedphrase appears here"

        case = EvalCase("c1", "say the word", ["expectedphrase"], "chat")
        for bad_model, family in (
            ("gpt\uff3f4", "underscore impersonator"),
            ("gpt\u20174", "underscore impersonator"),
            ("gpt\u20194", "quote impersonator"),
            ("gpt\u201c4", "quote impersonator"),
            ("gpt\u02b94", "quote impersonator"),
            ("gpt\u02ba4", "quote impersonator"),
            ("gpt\u02bb4", "quote impersonator"),
            ("gpt\u02bc4", "quote impersonator"),
            ("gpt\u201a4", "quote impersonator"),
            ("gpt\u201e4", "quote impersonator"),
            ("gpt\uff024", "quote impersonator"),
            ("gpt\uff074", "quote impersonator"),
            ("gpt\u20324", "quote impersonator"),
            ("gpt\u00ab4", "quote impersonator"),
            ("gpt\u00bb4", "quote impersonator"),
            ("gpt\u05f34", "quote impersonator"),
            ("gpt\u05f44", "quote impersonator"),
            ("gpt\u201b4", "quote impersonator"),
            ("gpt\u201f4", "quote impersonator"),
            ("gpt\u275b4", "quote impersonator"),
            ("gpt\u275c4", "quote impersonator"),
            ("gpt\u275d4", "quote impersonator"),
            ("gpt\u275e4", "quote impersonator"),
            ("gpt\u275f4", "quote impersonator"),
            ("gpt\u27604", "quote impersonator"),
            ("gpt\u2e424", "quote impersonator"),
            ("gpt\u301d4", "quote impersonator"),
            ("gpt\u301e4", "quote impersonator"),
            ("gpt\u301f4", "quote impersonator"),
            ("gpt\u204e4", "asterisk impersonator"),
            ("gpt\u22174", "asterisk impersonator"),
            ("gpt\u27314", "asterisk impersonator"),
            ("gpt\uff0a4", "asterisk impersonator"),
            ("gpt\uff084", "parenthesis impersonator"),
            ("gpt\uff094", "parenthesis impersonator"),
            ("gpt\uff5f4", "parenthesis impersonator"),
            ("gpt\uff604", "parenthesis impersonator"),
            ("gpt\u27684", "parenthesis impersonator"),
            ("gpt\u27694", "parenthesis impersonator"),
            ("gpt\u27ee4", "parenthesis impersonator"),
            ("gpt\u27ef4", "parenthesis impersonator"),
            ("gpt\u29854", "parenthesis impersonator"),
            ("gpt\u29864", "parenthesis impersonator"),
            ("gpt\u2e284", "parenthesis impersonator"),
            ("gpt\u2e294", "parenthesis impersonator"),
            ("gpt\uff3b4", "bracket impersonator"),
            ("gpt\uff3d4", "bracket impersonator"),
            ("gpt\u30104", "bracket impersonator"),
            ("gpt\u30114", "bracket impersonator"),
            ("gpt\u30144", "bracket impersonator"),
            ("gpt\u30154", "bracket impersonator"),
            ("gpt\u30164", "bracket impersonator"),
            ("gpt\u30174", "bracket impersonator"),
            ("gpt\u301a4", "bracket impersonator"),
            ("gpt\u301b4", "bracket impersonator"),
            ("gpt\u27e64", "bracket impersonator"),
            ("gpt\u27e74", "bracket impersonator"),
            ("gpt\u298b4", "bracket impersonator"),
            ("gpt\u298c4", "bracket impersonator"),
            ("gpt\u27724", "bracket impersonator"),
            ("gpt\u27734", "bracket impersonator"),
            ("gpt\u2e264", "bracket impersonator"),
            ("gpt\u2e274", "bracket impersonator"),
            ("gpt\uff5b4", "brace impersonator"),
            ("gpt\uff5d4", "brace impersonator"),
            ("gpt\u29834", "brace impersonator"),
            ("gpt\u29844", "brace impersonator"),
            ("gpt\u27744", "brace impersonator"),
            ("gpt\u27754", "brace impersonator"),
            ("gpt\u30084", "angle impersonator"),
            ("gpt\u30094", "angle impersonator"),
            ("gpt\u300a4", "angle impersonator"),
            ("gpt\u300b4", "angle impersonator"),
            ("gpt\u27e84", "angle impersonator"),
            ("gpt\u27e94", "angle impersonator"),
            ("gpt\u29fc4", "angle impersonator"),
            ("gpt\u29fd4", "angle impersonator"),
            ("gpt\u20394", "angle impersonator"),
            ("gpt\u203a4", "angle impersonator"),
            ("gpt\u02c24", "angle impersonator"),
            ("gpt\u02c34", "angle impersonator"),
            ("gpt\u276e4", "angle impersonator"),
            ("gpt\u276f4", "angle impersonator"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                evaluate([case], QuoteAsteriskImpostorModelClient(bad_model))
            with self.assertRaisesRegex(ValueError, family):
                OpenAICompatibleClient(
                    base_url="http://localhost:9/v1",
                    model=bad_model,
                    api_key="k",
                )
        self.assertEqual(calls, [])
        client = OpenAICompatibleClient(
            base_url="http://localhost:9/v1", model="gpt-4*1", api_key="k"
        )
        self.assertEqual(client.model, "gpt-4*1")

    def test_client_and_evaluate_reject_pipe_tilde_caret_hash_ampersand_question_exclamation_plus_cross_division_grave_impostor_model_names(self):
        # A pipe-, tilde-, caret-, hash-, ampersand-,
        # question-, exclamation-, plus-, cross-,
        # division- or grave-shaped character in the
        # model name reads as the separator or marker
        # in listings yet names a different model at
        # the endpoint, so it files results under a
        # model nobody can match to the endpoint, as
        # an angle impostor does. The endpoint client
        # rejects it instead of sending it, the
        # evaluate guard rejects the same name from a
        # duck-typed client before any case runs, and
        # a plain ASCII pipe stays a usable
        # model-name character. The dental click and
        # modifier-letter vertical lines fail with the
        # pipe reason, not the Latin Extended-B or
        # spacing-modifier one, the turned ampersand
        # with the ampersand reason, not the
        # letterlike-symbol one, and the combining
        # tilde with the tilde reason, not the
        # decomposed one.
        calls = []

        class PipeImpostorModelClient:
            def __init__(self, model):
                self.model = model

            def complete(self, prompt):
                calls.append(prompt)
                return "the expectedphrase appears here"

        case = EvalCase("c1", "say the word", ["expectedphrase"], "chat")
        for bad_model, family in (
            ("gpt\uff5c4", "pipe impersonator"),
            ("gpt\u22234", "pipe impersonator"),
            ("gpt\u20164", "pipe impersonator"),
            ("gpt\u27584", "pipe impersonator"),
            ("gpt\u23b84", "pipe impersonator"),
            ("gpt\u01c04", "pipe impersonator"),
            ("gpt\u02c84", "pipe impersonator"),
            ("gpt\u02cc4", "pipe impersonator"),
            ("gpt\uff5e4", "tilde impersonator"),
            ("gpt\u223c4", "tilde impersonator"),
            ("gpt\u223d4", "tilde impersonator"),
            ("gpt\ufe4b4", "tilde impersonator"),
            ("gpt\u03034", "tilde impersonator"),
            ("gpt\uff3e4", "caret impersonator"),
            ("gpt\u20384", "caret impersonator"),
            ("gpt\u23034", "caret impersonator"),
            ("gpt\uff034", "hash impersonator"),
            ("gpt\u266f4", "hash impersonator"),
            ("gpt\u23174", "hash impersonator"),
            ("gpt\uff064", "ampersand impersonator"),
            ("gpt\u204a4", "ampersand impersonator"),
            ("gpt\u214b4", "ampersand impersonator"),
            ("gpt\uff1f4", "question impersonator"),
            ("gpt\u00bf4", "question impersonator"),
            ("gpt\u20474", "question impersonator"),
            ("gpt\u20484", "question impersonator"),
            ("gpt\u203d4", "question impersonator"),
            ("gpt\uff014", "exclamation impersonator"),
            ("gpt\u00a14", "exclamation impersonator"),
            ("gpt\u203c4", "exclamation impersonator"),
            ("gpt\u20494", "exclamation impersonator"),
            ("gpt\uff0b4", "plus impersonator"),
            ("gpt\u229e4", "plus impersonator"),
            ("gpt\u27954", "plus impersonator"),
            ("gpt\u271a4", "plus impersonator"),
            ("gpt\u271b4", "plus impersonator"),
            ("gpt\u00d74", "cross impersonator"),
            ("gpt\u27154", "cross impersonator"),
            ("gpt\u27164", "cross impersonator"),
            ("gpt\u27174", "cross impersonator"),
            ("gpt\u27184", "cross impersonator"),
            ("gpt\u2a2f4", "cross impersonator"),
            ("gpt\u271c4", "cross impersonator"),
            ("gpt\u26294", "cross impersonator"),
            ("gpt\u00f74", "division impersonator"),
            ("gpt\u27cc4", "division impersonator"),
            ("gpt\uff404", "grave impersonator"),
            ("gpt\u20354", "grave impersonator"),
            ("gpt\uff0c4", "comma impersonator"),
            ("gpt\u30014", "comma impersonator"),
            ("gpt\u060c4", "comma impersonator"),
            ("gpt\uff644", "comma impersonator"),
            ("gpt\u2e324", "comma impersonator"),
            ("gpt\u2e344", "comma impersonator"),
            ("gpt\uff044", "dollar impersonator"),
            ("gpt\uff054", "percent impersonator"),
            ("gpt\u066a4", "percent impersonator"),
            ("gpt\u20304", "percent impersonator"),
            ("gpt\u20314", "percent impersonator"),
            ("gpt\uff1d4", "equals impersonator"),
            ("gpt\u22484", "equals impersonator"),
            ("gpt\u22614", "equals impersonator"),
            ("gpt\u25504", "equals impersonator"),
            ("gpt\u2a754", "equals impersonator"),
            ("gpt\uff204", "at-sign impersonator"),
            ("gpt\uff3c4", "backslash impersonator"),
            ("gpt\u22164", "backslash impersonator"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                evaluate([case], PipeImpostorModelClient(bad_model))
            with self.assertRaisesRegex(ValueError, family):
                OpenAICompatibleClient(
                    base_url="http://localhost:9/v1",
                    model=bad_model,
                    api_key="k",
                )
        self.assertEqual(calls, [])
        client = OpenAICompatibleClient(
            base_url="http://localhost:9/v1", model="gpt-4|1", api_key="k"
        )
        self.assertEqual(client.model, "gpt-4|1")

    def test_evaluate_rejects_whitespace_impostor_model_name_before_running(self):
        # A space separator that is not a plain space
        # reads as a space in the report yet names a
        # different model, and the report folds it to
        # a plain space, hiding the difference
        # entirely, while the endpoint client rejects
        # every whitespace character in a model name:
        # it fails before any case runs, as an
        # invisible character does. A plain padded or
        # double-spaced spelling stays accepted and
        # folds in the report, as before.
        calls = []

        class WhitespaceModelClient:
            def __init__(self, model):
                self.model = model

            def complete(self, prompt):
                calls.append(prompt)
                return "the expectedphrase appears here"

        case = EvalCase("c1", "say the word", ["expectedphrase"], "chat")
        for bad_model in ("gpt\u00a04", "gpt\u20034", "gpt\u30004"):
            with self.assertRaisesRegex(
                ValueError, "whitespace impersonator"
            ):
                evaluate([case], WhitespaceModelClient(bad_model))
        self.assertEqual(calls, [])
        report = evaluate([case], WhitespaceModelClient("  gpt  4  "))
        self.assertEqual(report["model"], "gpt 4")
        self.assertEqual(len(calls), 1)

    def test_client_rejects_decomposed_hostname_and_slash_and_dot_impostors(self):
        # A decomposed hostname renders as the composed
        # spelling yet names a different host, a one dot
        # leader reads as the dotted spelling yet names
        # different labels, and a slash-shaped character
        # reads as a path separator yet names a different
        # host, so the API key would travel to an
        # endpoint nobody can match to the one stated,
        # as a lookalike letter does. A fullwidth slash
        # already fails the endpoint parse; it now fails
        # with the hostname verdict instead of the
        # stdlib message. A composed hostname stays
        # usable.
        for bad_url, family in (
            ("https://api.exa\u0301mple.com/v1", "decomposed"),
            ("https://api\u2024example.com/v1", "dot impersonator"),
            ("https://api\u2571example.com/v1", "slash impersonator"),
            ("https://api\u2019example.com/v1", "quote impersonator"),
            ("https://api\u2217example.com/v1", "asterisk impersonator"),
            ("https://api\uff08example.com/v1", "parenthesis impersonator"),
            ("https://api\uff09example.com/v1", "parenthesis impersonator"),
            ("https://api\uff5fexample.com/v1", "parenthesis impersonator"),
            ("https://api\uff60example.com/v1", "parenthesis impersonator"),
            ("https://api\u2768example.com/v1", "parenthesis impersonator"),
            ("https://api\u2769example.com/v1", "parenthesis impersonator"),
            ("https://api\u27eeexample.com/v1", "parenthesis impersonator"),
            ("https://api\u27efexample.com/v1", "parenthesis impersonator"),
            ("https://api\u2985example.com/v1", "parenthesis impersonator"),
            ("https://api\u2986example.com/v1", "parenthesis impersonator"),
            ("https://api\u2e28example.com/v1", "parenthesis impersonator"),
            ("https://api\u2e29example.com/v1", "parenthesis impersonator"),
            ("https://api\uff3bexample.com/v1", "bracket impersonator"),
            ("https://api\uff3dexample.com/v1", "bracket impersonator"),
            ("https://api\u3010example.com/v1", "bracket impersonator"),
            ("https://api\u3011example.com/v1", "bracket impersonator"),
            ("https://api\u3014example.com/v1", "bracket impersonator"),
            ("https://api\u3015example.com/v1", "bracket impersonator"),
            ("https://api\u3016example.com/v1", "bracket impersonator"),
            ("https://api\u3017example.com/v1", "bracket impersonator"),
            ("https://api\u301aexample.com/v1", "bracket impersonator"),
            ("https://api\u301bexample.com/v1", "bracket impersonator"),
            ("https://api\u27e6example.com/v1", "bracket impersonator"),
            ("https://api\u27e7example.com/v1", "bracket impersonator"),
            ("https://api\u298bexample.com/v1", "bracket impersonator"),
            ("https://api\u298cexample.com/v1", "bracket impersonator"),
            ("https://api\u2772example.com/v1", "bracket impersonator"),
            ("https://api\u2773example.com/v1", "bracket impersonator"),
            ("https://api\u2e26example.com/v1", "bracket impersonator"),
            ("https://api\u2e27example.com/v1", "bracket impersonator"),
            ("https://api\uff5bexample.com/v1", "brace impersonator"),
            ("https://api\uff5dexample.com/v1", "brace impersonator"),
            ("https://api\u2983example.com/v1", "brace impersonator"),
            ("https://api\u2984example.com/v1", "brace impersonator"),
            ("https://api\u2774example.com/v1", "brace impersonator"),
            ("https://api\u2775example.com/v1", "brace impersonator"),
            ("https://api\u3008example.com/v1", "angle impersonator"),
            ("https://api\u3009example.com/v1", "angle impersonator"),
            ("https://api\u300aexample.com/v1", "angle impersonator"),
            ("https://api\u300bexample.com/v1", "angle impersonator"),
            ("https://api\u27e8example.com/v1", "angle impersonator"),
            ("https://api\u27e9example.com/v1", "angle impersonator"),
            ("https://api\u29fcexample.com/v1", "angle impersonator"),
            ("https://api\u29fdexample.com/v1", "angle impersonator"),
            ("https://api\u2039example.com/v1", "angle impersonator"),
            ("https://api\u203aexample.com/v1", "angle impersonator"),
            ("https://api\u02c2example.com/v1", "angle impersonator"),
            ("https://api\u02c3example.com/v1", "angle impersonator"),
            ("https://api\u276eexample.com/v1", "angle impersonator"),
            ("https://api\u276fexample.com/v1", "angle impersonator"),
            ("https://api.example.com\uff0fv1", "hostname is invalid"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                OpenAICompatibleClient(
                    base_url=bad_url, model="plain-model", api_key="key"
                )
        client = OpenAICompatibleClient(
            base_url="https://api.ex\u00e1mple.com/v1",
            model="plain-model",
            api_key="key",
        )
        self.assertEqual(client.base_url, "https://api.ex\u00e1mple.com/v1")

    def test_client_rejects_impostor_base_url_path(self):
        # The hostname checks cover only the host, so
        # a lookalike, fullwidth, dot-variant,
        # compatibility-folding, blank-rendering,
        # decomposed or slash-shaped character in the
        # path reads as the stated path yet routes the
        # request (and the API key) to a different path,
        # as a homograph hostname does. A path carrying
        # legitimate composed non-ASCII text stays
        # usable.
        for bad_url, family in (
            ("https://api.example.com/\u04301", "Cyrillic lookalike"),
            ("https://api.example.com/\u03b11", "Greek lookalike"),
            ("https://api.example.com/\uff561", "fullwidth"),
            ("https://api.example.com/v\uff11", "fullwidth"),
            ("https://api.example.com/v1\u3002x", "dot impersonator"),
            ("https://api.example.com/\U0001d4631", "mathematical"),
            ("https://api.example.com/v1\ufe0fx", "blank-rendering"),
            ("https://api.example.com/cafe\u0301", "decomposed"),
            ("https://api.example.com/\uff0fv1", "slash impersonator"),
            ("https://api.example.com/\u2044v1", "slash impersonator"),
            ("https://api.example.com/\u2019v1", "quote impersonator"),
            ("https://api.example.com/\u00abv1", "quote impersonator"),
            ("https://api.example.com/\u00bbv1", "quote impersonator"),
            ("https://api.example.com/\u05f3v1", "quote impersonator"),
            ("https://api.example.com/\u05f4v1", "quote impersonator"),
            ("https://api.example.com/\u201bv1", "quote impersonator"),
            ("https://api.example.com/\u201fv1", "quote impersonator"),
            ("https://api.example.com/\u275bv1", "quote impersonator"),
            ("https://api.example.com/\u275cv1", "quote impersonator"),
            ("https://api.example.com/\u275dv1", "quote impersonator"),
            ("https://api.example.com/\u275ev1", "quote impersonator"),
            ("https://api.example.com/\u275fv1", "quote impersonator"),
            ("https://api.example.com/\u2760v1", "quote impersonator"),
            ("https://api.example.com/\u2e42v1", "quote impersonator"),
            ("https://api.example.com/\u301dv1", "quote impersonator"),
            ("https://api.example.com/\u301ev1", "quote impersonator"),
            ("https://api.example.com/\u301fv1", "quote impersonator"),
            ("https://api.example.com/\u2217v1", "asterisk impersonator"),
            ("https://api.example.com/\uff08v1", "parenthesis impersonator"),
            ("https://api.example.com/\uff09v1", "parenthesis impersonator"),
            ("https://api.example.com/\uff5fv1", "parenthesis impersonator"),
            ("https://api.example.com/\uff60v1", "parenthesis impersonator"),
            ("https://api.example.com/\u2768v1", "parenthesis impersonator"),
            ("https://api.example.com/\u2769v1", "parenthesis impersonator"),
            ("https://api.example.com/\u27eev1", "parenthesis impersonator"),
            ("https://api.example.com/\u27efv1", "parenthesis impersonator"),
            ("https://api.example.com/\u2985v1", "parenthesis impersonator"),
            ("https://api.example.com/\u2986v1", "parenthesis impersonator"),
            ("https://api.example.com/\u2e28v1", "parenthesis impersonator"),
            ("https://api.example.com/\u2e29v1", "parenthesis impersonator"),
            ("https://api.example.com/\uff3bv1", "bracket impersonator"),
            ("https://api.example.com/\uff3dv1", "bracket impersonator"),
            ("https://api.example.com/\u3010v1", "bracket impersonator"),
            ("https://api.example.com/\u3011v1", "bracket impersonator"),
            ("https://api.example.com/\u3014v1", "bracket impersonator"),
            ("https://api.example.com/\u3015v1", "bracket impersonator"),
            ("https://api.example.com/\u3016v1", "bracket impersonator"),
            ("https://api.example.com/\u3017v1", "bracket impersonator"),
            ("https://api.example.com/\u301av1", "bracket impersonator"),
            ("https://api.example.com/\u301bv1", "bracket impersonator"),
            ("https://api.example.com/\u27e6v1", "bracket impersonator"),
            ("https://api.example.com/\u27e7v1", "bracket impersonator"),
            ("https://api.example.com/\u298bv1", "bracket impersonator"),
            ("https://api.example.com/\u298cv1", "bracket impersonator"),
            ("https://api.example.com/\u2772v1", "bracket impersonator"),
            ("https://api.example.com/\u2773v1", "bracket impersonator"),
            ("https://api.example.com/\u2e26v1", "bracket impersonator"),
            ("https://api.example.com/\u2e27v1", "bracket impersonator"),
            ("https://api.example.com/\uff5bv1", "brace impersonator"),
            ("https://api.example.com/\uff5dv1", "brace impersonator"),
            ("https://api.example.com/\u2983v1", "brace impersonator"),
            ("https://api.example.com/\u2984v1", "brace impersonator"),
            ("https://api.example.com/\u2774v1", "brace impersonator"),
            ("https://api.example.com/\u2775v1", "brace impersonator"),
            ("https://api.example.com/\u3008v1", "angle impersonator"),
            ("https://api.example.com/\u3009v1", "angle impersonator"),
            ("https://api.example.com/\u300av1", "angle impersonator"),
            ("https://api.example.com/\u300bv1", "angle impersonator"),
            ("https://api.example.com/\u27e8v1", "angle impersonator"),
            ("https://api.example.com/\u27e9v1", "angle impersonator"),
            ("https://api.example.com/\u29fcv1", "angle impersonator"),
            ("https://api.example.com/\u29fdv1", "angle impersonator"),
            ("https://api.example.com/\u2039v1", "angle impersonator"),
            ("https://api.example.com/\u203av1", "angle impersonator"),
            ("https://api.example.com/\u02c2v1", "angle impersonator"),
            ("https://api.example.com/\u02c3v1", "angle impersonator"),
            ("https://api.example.com/\u276ev1", "angle impersonator"),
            ("https://api.example.com/\u276fv1", "angle impersonator"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                OpenAICompatibleClient(
                    base_url=bad_url, model="plain-model", api_key="key"
                )
        client = OpenAICompatibleClient(
            base_url="https://api.example.com/v1/caf\u00e9",
            model="plain-model",
            api_key="key",
        )
        self.assertEqual(client.base_url, "https://api.example.com/v1/caf\u00e9")

    def test_client_rejects_colon_and_semicolon_impostor_base_url_host_and_path(self):
        # A colon- or semicolon-shaped character in the host or path
        # reads as the port or parameter separator in listings yet
        # names a different host or routes the request to a different
        # path, so the API key would travel to an endpoint nobody can
        # match to the one stated, as a bracket impostor does. The
        # fullwidth colon and the vertical colon already fail the
        # endpoint parse in the host, so they are named as colons
        # only in the path. A plain ASCII colon port and a plain
        # ASCII semicolon path segment stay usable.
        for bad_url, family in (
            ("https://api\u2236example.com/v1", "colon impersonator"),
            ("https://api\u0589example.com/v1", "colon impersonator"),
            ("https://api.example.com\u22368080/v1", "colon impersonator"),
            ("https://api.example.com\u05898080/v1", "colon impersonator"),
            ("https://api.example.com/v1\uff1ax", "colon impersonator"),
            ("https://api.example.com/v1\u2236x", "colon impersonator"),
            ("https://api.example.com/v1\u0589x", "colon impersonator"),
            ("https://api.example.com/v1\ufe13x", "colon impersonator"),
            ("https://api\uff1bexample.com/v1", "semicolon impersonator"),
            ("https://api\u061bexample.com/v1", "semicolon impersonator"),
            ("https://api\u1364example.com/v1", "semicolon impersonator"),
            ("https://api\u204fexample.com/v1", "semicolon impersonator"),
            ("https://api\u236eexample.com/v1", "semicolon impersonator"),
            ("https://api\u2e35example.com/v1", "semicolon impersonator"),
            ("https://api.example.com\uff1b8080/v1", "semicolon impersonator"),
            ("https://api.example.com\u061b8080/v1", "semicolon impersonator"),
            ("https://api.example.com/v1\uff1bx", "semicolon impersonator"),
            ("https://api.example.com/v1\u061bx", "semicolon impersonator"),
            ("https://api.example.com/v1\u1364x", "semicolon impersonator"),
            ("https://api.example.com/v1\u204fx", "semicolon impersonator"),
            ("https://api.example.com/v1\u236ex", "semicolon impersonator"),
            ("https://api.example.com/v1\u2e35x", "semicolon impersonator"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                OpenAICompatibleClient(
                    base_url=bad_url, model="plain-model", api_key="key"
                )
        client = OpenAICompatibleClient(
            base_url="https://api.example.com:8080/v1",
            model="plain-model",
            api_key="key",
        )
        self.assertEqual(client.base_url, "https://api.example.com:8080/v1")
        client = OpenAICompatibleClient(
            base_url="https://api.example.com/v1;x",
            model="plain-model",
            api_key="key",
        )
        self.assertEqual(client.base_url, "https://api.example.com/v1;x")

    def test_client_and_evaluate_reject_colon_and_semicolon_impostor_model_names(self):
        # A colon- or semicolon-shaped character in
        # the model name reads as the port or
        # parameter separator in listings yet names
        # a different model at the endpoint, so the
        # endpoint client and the evaluate guard
        # both reject it before any case runs, as a
        # comma impostor does. A plain colon or
        # semicolon stays a usable model name.
        calls = []

        class ImpostorModelClient:
            def __init__(self, model):
                self.model = model

            def complete(self, prompt):
                calls.append(prompt)
                return "x"

        case = EvalCase("c1", "say the word", ["x"], "chat")
        for bad_char, family in (
            ("\uff1a", "colon"), ("\u2236", "colon"),
            ("\u0589", "colon"), ("\ufe13", "colon"),
            ("\uff1b", "semicolon"), ("\u061b", "semicolon"),
            ("\u1364", "semicolon"), ("\u204f", "semicolon"),
            ("\u236e", "semicolon"), ("\u2e35", "semicolon"),
        ):
            bad_model = "gpt" + bad_char + "4"
            with self.assertRaisesRegex(ValueError, family):
                evaluate([case], ImpostorModelClient(bad_model))
            with self.assertRaisesRegex(ValueError, family):
                OpenAICompatibleClient(
                    base_url="http://localhost:9/v1", model=bad_model
                )
        self.assertEqual(calls, [])
        for plain_model in ("gpt:4", "gpt;4"):
            client = OpenAICompatibleClient(
                base_url="http://localhost:9/v1", model=plain_model
            )
            self.assertEqual(client.model, plain_model)
            report = evaluate([case], ImpostorModelClient(plain_model))
            self.assertEqual(report["model"], plain_model)

    def test_client_rejects_comma_dollar_percent_equals_at_and_backslash_impostor_base_url_host_and_path(self):
        # A comma-, dollar-, percent-, equals-,
        # at-sign- or backslash-shaped character in
        # the host or path reads as the list
        # separator, currency marker, format marker,
        # assignment separator, mention marker or
        # path separator in listings yet names a
        # different host or routes the request to a
        # different path, so the API key would travel
        # to an endpoint nobody can match to the one
        # stated, as a semicolon or grave impostor
        # does; the identity checks already rejected
        # all six families, but the endpoint checks
        # carried none of them. The fullwidth
        # commercial at already fails the endpoint
        # parse in the host, so it is named as an
        # at-sign only in the path. A plain comma,
        # dollar sign, percent sign or equals sign
        # stays usable in host and path, and a plain
        # commercial at, colon or semicolon stays
        # usable in the path.
        for bad_char, family in (
            ("\uff0c", "comma"), ("\u3001", "comma"),
            ("\u060c", "comma"), ("\uff64", "comma"),
            ("\u2e32", "comma"), ("\u2e34", "comma"),
            ("\uff04", "dollar"),
            ("\uff05", "percent"), ("\u066a", "percent"),
            ("\u2030", "percent"), ("\u2031", "percent"),
            ("\uff1d", "equals"), ("\u2248", "equals"),
            ("\u2261", "equals"), ("\u2550", "equals"),
            ("\u2a75", "equals"),
            ("\uff20", "at-sign"),
            ("\uff3c", "backslash"), ("\u2216", "backslash"),
        ):
            bad_urls = [
                "https://api.example.com/v" + bad_char + "1"
            ]
            if bad_char == "\uff20":
                bad_urls.append(
                    "https://api" + bad_char + "example.com/v1"
                )
                families = ("at-sign impersonator", "hostname is invalid")
            else:
                bad_urls.append(
                    "https://api" + bad_char + "example.com/v1"
                )
                families = (family + " impersonator",) * 2
            for bad_url, pattern in zip(bad_urls, families):
                with self.assertRaisesRegex(ValueError, pattern):
                    OpenAICompatibleClient(
                        base_url=bad_url, model="plain-model"
                    )
        for plain_url in (
            "https://api,example.com/v,1",
            "https://api$example.com/v$1",
            "https://api%example.com/v%1",
            "https://api=example.com/v=1",
            "https://api.example.com/v@1",
            "https://api.example.com:8080/v:1;x",
        ):
            client = OpenAICompatibleClient(
                base_url=plain_url, model="plain-model"
            )
            self.assertEqual(client.base_url, plain_url)

    def test_client_rejects_pipe_tilde_caret_hash_ampersand_question_exclamation_plus_cross_division_grave_impostor_base_url_host_and_path(self):
        # A pipe-, tilde-, caret-, hash-, ampersand-,
        # question-, exclamation-, plus-, cross-,
        # division- or grave-shaped character in the
        # host or path reads as the ASCII separator
        # or marker in listings yet names a different
        # host or routes the request to a different
        # path, so the API key would travel to an
        # endpoint nobody can match to the one stated,
        # as a semicolon impostor does. The fullwidth
        # hash, fullwidth question mark, double
        # question mark, question-exclamation mark
        # and exclamation-question mark already fail
        # the endpoint parse in the host, so they are
        # named only in the path; the combining tilde
        # is named as a tilde even where it composes
        # with a letter, because the tilde check runs
        # ahead of the decomposed check in the host
        # and the path. A plain ASCII colon port and a plain
        # ASCII semicolon path segment stay usable.
        for bad_url, family in (
            ("https://api\uff5cexample.com/v1", "pipe impersonator"),
            ("https://api\u2223example.com/v1", "pipe impersonator"),
            ("https://api\u2016example.com/v1", "pipe impersonator"),
            ("https://api\u2758example.com/v1", "pipe impersonator"),
            ("https://api\u23b8example.com/v1", "pipe impersonator"),
            ("https://api.example.com/v1\uff5cx", "pipe impersonator"),
            ("https://api.example.com/v1\u2223x", "pipe impersonator"),
            ("https://api.example.com/v1\u2016x", "pipe impersonator"),
            ("https://api.example.com/v1\u2758x", "pipe impersonator"),
            ("https://api.example.com/v1\u23b8x", "pipe impersonator"),
            ("https://api\uff5eexample.com/v1", "tilde impersonator"),
            ("https://api\u223cexample.com/v1", "tilde impersonator"),
            ("https://api\u223dexample.com/v1", "tilde impersonator"),
            ("https://api\ufe4bexample.com/v1", "tilde impersonator"),
            ("https://api.example.com/v1\uff5ex", "tilde impersonator"),
            ("https://api.example.com/v1\u223cx", "tilde impersonator"),
            ("https://api.example.com/v1\u223dx", "tilde impersonator"),
            ("https://api.example.com/v1\ufe4bx", "tilde impersonator"),
            ("https://api.example.com/v1\u0303x", "tilde impersonator"),
            ("https://n\u0303api.example.com/v1", "tilde impersonator"),
            ("https://api.example.com/n\u0303v1", "tilde impersonator"),
            ("https://api\uff3eexample.com/v1", "caret impersonator"),
            ("https://api\u2038example.com/v1", "caret impersonator"),
            ("https://api\u2303example.com/v1", "caret impersonator"),
            ("https://api.example.com/v1\uff3ex", "caret impersonator"),
            ("https://api.example.com/v1\u2038x", "caret impersonator"),
            ("https://api.example.com/v1\u2303x", "caret impersonator"),
            ("https://api\u266fexample.com/v1", "hash impersonator"),
            ("https://api\u2317example.com/v1", "hash impersonator"),
            ("https://api.example.com/v1\uff03x", "hash impersonator"),
            ("https://api.example.com/v1\u266fx", "hash impersonator"),
            ("https://api.example.com/v1\u2317x", "hash impersonator"),
            ("https://api\uff06example.com/v1", "ampersand impersonator"),
            ("https://api\u204aexample.com/v1", "ampersand impersonator"),
            ("https://api.example.com/v1\uff06x", "ampersand impersonator"),
            ("https://api.example.com/v1\u204ax", "ampersand impersonator"),
            ("https://api\u00bfexample.com/v1", "question impersonator"),
            ("https://api\u203dexample.com/v1", "question impersonator"),
            ("https://api.example.com/v1\uff1fx", "question impersonator"),
            ("https://api.example.com/v1\u00bfx", "question impersonator"),
            ("https://api.example.com/v1\u2047x", "question impersonator"),
            ("https://api.example.com/v1\u2048x", "question impersonator"),
            ("https://api.example.com/v1\u203dx", "question impersonator"),
            ("https://api\uff01example.com/v1", "exclamation impersonator"),
            ("https://api\u00a1example.com/v1", "exclamation impersonator"),
            ("https://api\u203cexample.com/v1", "exclamation impersonator"),
            ("https://api.example.com/v1\uff01x", "exclamation impersonator"),
            ("https://api.example.com/v1\u00a1x", "exclamation impersonator"),
            ("https://api.example.com/v1\u203cx", "exclamation impersonator"),
            ("https://api.example.com/v1\u2049x", "exclamation impersonator"),
            ("https://api\uff0bexample.com/v1", "plus impersonator"),
            ("https://api\u229eexample.com/v1", "plus impersonator"),
            ("https://api\u2795example.com/v1", "plus impersonator"),
            ("https://api\u271aexample.com/v1", "plus impersonator"),
            ("https://api\u271bexample.com/v1", "plus impersonator"),
            ("https://api.example.com/v1\uff0bx", "plus impersonator"),
            ("https://api.example.com/v1\u229ex", "plus impersonator"),
            ("https://api.example.com/v1\u2795x", "plus impersonator"),
            ("https://api.example.com/v1\u271ax", "plus impersonator"),
            ("https://api.example.com/v1\u271bx", "plus impersonator"),
            ("https://api\u00d7example.com/v1", "cross impersonator"),
            ("https://api\u2715example.com/v1", "cross impersonator"),
            ("https://api\u2716example.com/v1", "cross impersonator"),
            ("https://api\u2717example.com/v1", "cross impersonator"),
            ("https://api\u2718example.com/v1", "cross impersonator"),
            ("https://api\u2a2fexample.com/v1", "cross impersonator"),
            ("https://api\u271cexample.com/v1", "cross impersonator"),
            ("https://api\u2629example.com/v1", "cross impersonator"),
            ("https://api.example.com/v1\u00d7x", "cross impersonator"),
            ("https://api.example.com/v1\u2715x", "cross impersonator"),
            ("https://api.example.com/v1\u2716x", "cross impersonator"),
            ("https://api.example.com/v1\u2717x", "cross impersonator"),
            ("https://api.example.com/v1\u2718x", "cross impersonator"),
            ("https://api.example.com/v1\u2a2fx", "cross impersonator"),
            ("https://api.example.com/v1\u271cx", "cross impersonator"),
            ("https://api.example.com/v1\u2629x", "cross impersonator"),
            ("https://api\u00f7example.com/v1", "division impersonator"),
            ("https://api\u27ccexample.com/v1", "division impersonator"),
            ("https://api.example.com/v1\u00f7x", "division impersonator"),
            ("https://api.example.com/v1\u27ccx", "division impersonator"),
            ("https://api\uff40example.com/v1", "grave impersonator"),
            ("https://api\u2035example.com/v1", "grave impersonator"),
            ("https://api.example.com/v1\uff40x", "grave impersonator"),
            ("https://api.example.com/v1\u2035x", "grave impersonator"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                OpenAICompatibleClient(
                    base_url=bad_url, model="plain-model", api_key="key"
                )

    def test_client_rejects_ascii_semicolon_in_base_url_hostname(self):
        # An ASCII semicolon in the host reads as the
        # parameter separator in listings yet names a
        # different host, so the API key would travel
        # to an endpoint nobody can match to the one
        # stated, as a semicolon impostor does. A
        # plain ASCII semicolon in the path stays
        # usable: path segments use it.
        for bad_url in (
            "https://api;example.com/v1",
            "https://api.example.com;8080/v1",
        ):
            with self.assertRaisesRegex(
                ValueError, "base_url hostname must not contain semicolon"
            ):
                OpenAICompatibleClient(
                    base_url=bad_url, model="plain-model", api_key="key"
                )
        client = OpenAICompatibleClient(
            base_url="https://api.example.com/v1;x",
            model="plain-model",
            api_key="key",
        )
        self.assertEqual(client.base_url, "https://api.example.com/v1;x")

    def test_client_rejects_ascii_pipe_tilde_caret_plus_ampersand_exclamation_backslash_backtick_in_base_url_host_and_path(self):
        # An ASCII pipe, tilde, caret, plus, ampersand,
        # exclamation mark, backslash or backtick in the
        # host or path reads as the separator or marker
        # in listings yet names a different host or
        # routes the request to a different path, so the
        # API key would travel to an endpoint nobody can
        # match to the one stated, as the matching
        # impostor does. A plain ASCII colon port and a
        # plain ASCII semicolon path segment stay usable.
        for bad_url, family in (
            ("https://api|example.com/v1", "pipe"),
            ("https://api.example.com/v1|x", "pipe"),
            ("https://api~example.com/v1", "tilde"),
            ("https://api.example.com/v1~x", "tilde"),
            ("https://api^example.com/v1", "caret"),
            ("https://api.example.com/v1^x", "caret"),
            ("https://api+example.com/v1", "plus"),
            ("https://api.example.com/v1+x", "plus"),
            ("https://api&example.com/v1", "ampersand"),
            ("https://api.example.com/v1&x", "ampersand"),
            ("https://api!example.com/v1", "exclamation"),
            ("https://api.example.com/v1!x", "exclamation"),
            ("https://api\\example.com/v1", "backslash"),
            ("https://api.example.com/v1\\x", "backslash"),
            ("https://api`example.com/v1", "backtick"),
            ("https://api.example.com/v1`x", "backtick"),
        ):
            with self.assertRaisesRegex(
                ValueError, f"base_url (hostname|path) must not contain {family}"
            ):
                OpenAICompatibleClient(
                    base_url=bad_url, model="plain-model", api_key="key"
                )
        client = OpenAICompatibleClient(
            base_url="https://api.example.com:8080/v1;x",
            model="plain-model",
            api_key="key",
        )
        self.assertEqual(client.base_url, "https://api.example.com:8080/v1;x")

    def test_client_names_dental_click_vertical_lines_as_pipe_and_turned_ampersand_as_ampersand(self):
        # The dental click and modifier-letter vertical
        # lines read as the shell pipe separator and the
        # turned ampersand reads as the query separator
        # in listings, yet their Unicode names say
        # nothing about pipes or ampersands, so the
        # generic range checks would name them Latin
        # Extended-B, spacing modifier or letterlike
        # symbol instead: the endpoint checks name them
        # by family, as pipe and ampersand impostors,
        # in the host and in the path.
        for bad_url, family in (
            ("https://api\u01c0example.com/v1", "pipe impersonator"),
            ("https://api\u02c8example.com/v1", "pipe impersonator"),
            ("https://api\u02ccexample.com/v1", "pipe impersonator"),
            ("https://api.example.com/v1\u01c0x", "pipe impersonator"),
            ("https://api.example.com/v1\u02c8x", "pipe impersonator"),
            ("https://api.example.com/v1\u02ccx", "pipe impersonator"),
            ("https://api\u214bexample.com/v1", "ampersand impersonator"),
            ("https://api.example.com/v1\u214bx", "ampersand impersonator"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                OpenAICompatibleClient(
                    base_url=bad_url, model="plain-model", api_key="key"
                )

    def test_client_rejects_dash_impostor_base_url_hostname_and_path(self):
        # A dash-shaped character in the host reads as
        # the hyphen in listings yet names a different
        # host, and in the path it reads as the hyphen
        # yet routes the request to a different path, so
        # the API key would travel to an endpoint nobody
        # can match to the one stated, as a slash
        # impostor does: "api-openai.com" with a hyphen
        # lookalike encodes to a different DNS name than
        # the ASCII spelling. The small-form dashes are
        # dash-shaped too, so they fail with the dash
        # reason, not the small-form-variant one. A
        # hostname and path carrying plain hyphen-minus
        # characters stay usable.
        for bad_url in (
            "https://api\u2010openai.com/v1",
            "https://api\u2014openai.com/v1",
            "https://api\ufe58openai.com/v1",
            "https://api.openai.com/v1\u2010beta",
            "https://api.openai.com/v1\ufe63beta",
        ):
            with self.assertRaisesRegex(
                ValueError, "base_url (hostname|path) must not contain dash impersonator"
            ):
                OpenAICompatibleClient(
                    base_url=bad_url, model="plain-model", api_key="key"
                )
        client = OpenAICompatibleClient(
            base_url="https://api-openai.example.com/v1-beta",
            model="plain-model",
            api_key="key",
        )
        self.assertEqual(
            client.base_url, "https://api-openai.example.com/v1-beta"
        )


class IncorrectIntentNameTests(unittest.TestCase):
    def test_intent_named_incorrect_still_counts_misses(self):
        # Correctness must not ride on a predicted
        # label: an intent itself named "incorrect"
        # would match the failure label and count a
        # case that covered nothing as correct.
        class MissingClient:
            model = "stub-model"
            def complete(self, prompt):
                return "an unrelated answer"

        class CoveringClient:
            model = "stub-model"
            def complete(self, prompt):
                return "the expectedphrase appears here"

        case = EvalCase("c1", "say the word", ["expectedphrase"], "incorrect")
        missed = evaluate([case], MissingClient())
        self.assertEqual(missed["results"][0]["missing"], ["expectedphrase"])
        self.assertEqual(missed["accuracy"]["correct"], 0)
        self.assertEqual(missed["accuracy"]["accuracy"], 0.0)
        covered = evaluate([case], CoveringClient())
        self.assertEqual(covered["accuracy"]["correct"], 1)
        self.assertEqual(covered["accuracy"]["accuracy"], 1.0)
        # An ordinary miss still reports its confusion
        # pair against the failure label.
        ordinary = evaluate(
            [EvalCase("c2", "say the word", ["expectedphrase"], "chat")],
            MissingClient(),
        )
        self.assertEqual(
            ordinary["accuracy"]["confusion_pairs"],
            [{"expected": "chat", "predicted": "incorrect", "count": 1}],
        )


class NumericLeafCycleTests(unittest.TestCase):
    def test_cyclic_container_fails_loudly(self):
        cyclic: list = [1.0]
        cyclic.append(cyclic)
        with self.assertRaises(ValueError):
            count_numeric_leaves(cyclic)

    def test_shared_subcontainer_counts_at_each_position(self):
        shared = [1.0, 2.0]
        self.assertEqual(count_numeric_leaves([shared, shared]), 4)


if __name__ == "__main__": unittest.main()

