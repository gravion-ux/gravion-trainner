"""Tests for the local-model benchmark: measured scores, metrics and methods."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from gravion_trainner.benchmark import (
    benchmark_cases,
    gate_against_baseline,
    propose_methods_from_results,
    summarize_results,
)
from gravion_trainner.evaluator import EvalCase

CASES = [
    EvalCase("tls", "Explain what TLS does", ["encryption", "authentication"]),
    EvalCase("dns", "Explain what DNS does", ["domain name", "IP address"]),
]


class _FixedClient:
    """A client that answers with fixed text and records the calls."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def complete(self, prompt):
        self.calls.append(prompt)
        return self.answers.get(prompt, "")


class BenchmarkTests(unittest.TestCase):
    def test_the_benchmark_scores_every_case(self):
        client = _FixedClient(
            {
                "Explain what TLS does": "TLS provides encryption and authentication.",
                "Explain what DNS does": "DNS maps a domain name to an IP address.",
            }
        )

        report = benchmark_cases(CASES, client, slot="primary")

        self.assertEqual(report["case_count"], 2)
        self.assertEqual(report["average_score"], 1.0)
        self.assertEqual(report["slot"], "primary")
        self.assertEqual(len(report["results"]), 2)
        self.assertEqual(client.calls, [case.prompt for case in CASES])

    def test_the_benchmark_records_the_latency_of_each_case(self):
        client = _FixedClient({"Explain what TLS does": "encryption authentication"})

        report = benchmark_cases(CASES[:1], client, slot="primary")

        self.assertGreaterEqual(report["metrics"]["requests"], 1)
        self.assertIsNotNone(report["metrics"]["latency_p50_seconds"])
        self.assertEqual(report["metrics"]["failures"], 0)

    def test_the_benchmark_reports_a_missing_phrase(self):
        client = _FixedClient({"Explain what TLS does": "TLS provides encryption."})

        report = benchmark_cases(CASES[:1], client, slot="primary")

        self.assertEqual(report["average_score"], 0.5)
        self.assertEqual(report["results"][0]["missing"], ["authentication"])

    def test_the_benchmark_needs_cases(self):
        with self.assertRaises(ValueError):
            benchmark_cases([], _FixedClient({}), slot="primary")

    def test_summarize_results_reports_the_weakest_cases(self):
        client = _FixedClient(
            {
                "Explain what TLS does": "TLS provides encryption and authentication.",
                "Explain what DNS does": "DNS maps a domain name.",
            }
        )

        report = benchmark_cases(CASES, client, slot="primary")
        summary = summarize_results(report)

        self.assertEqual(summary["case_count"], 2)
        self.assertEqual(summary["weakest_case"], "dns")
        self.assertEqual(summary["weakest_score"], 0.5)
        self.assertEqual(summary["perfect_cases"], 1)

    def test_the_methods_are_ranked_by_the_measured_numbers(self):
        client = _FixedClient(
            {
                "Explain what TLS does": "TLS provides encryption and authentication.",
                "Explain what DNS does": "DNS is a directory.",
            }
        )

        report = benchmark_cases(CASES, client, slot="primary")
        methods = propose_methods_from_results(report)

        self.assertTrue(methods)
        self.assertEqual(methods[0]["method"], "seed_expansion")
        self.assertEqual(methods[0]["target"], "dns")
        self.assertGreater(methods[0]["priority_score"], 0.5)

    def test_a_perfect_run_needs_no_seed_expansion(self):
        client = _FixedClient(
            {
                "Explain what TLS does": "TLS provides encryption and authentication.",
                "Explain what DNS does": "DNS maps a domain name to an IP address.",
            }
        )

        report = benchmark_cases(CASES, client, slot="primary")
        methods = propose_methods_from_results(report)

        self.assertNotIn("seed_expansion", [item["method"] for item in methods])

    def test_the_gate_accepts_a_candidate_that_improved(self):
        baseline = {"average_score": 0.5}
        candidate = {"average_score": 0.75}

        gate = gate_against_baseline(baseline, candidate, tests_passed=True)

        self.assertTrue(gate["accepted"])
        self.assertEqual(gate["delta"], 0.25)

    def test_the_gate_rejects_a_candidate_that_did_not_improve(self):
        baseline = {"average_score": 0.5}
        candidate = {"average_score": 0.5}

        gate = gate_against_baseline(baseline, candidate, tests_passed=True)

        self.assertFalse(gate["accepted"])
        self.assertEqual(gate["delta"], 0.0)

    def test_the_gate_rejects_a_candidate_that_broke_the_tests(self):
        gate = gate_against_baseline({"average_score": 0.5}, {"average_score": 1.0}, tests_passed=False)

        self.assertFalse(gate["accepted"])
        self.assertFalse(gate["tests_passed"])

    def test_the_gate_accepts_a_gain_too_small_to_round_away(self):
        # The shared gate decides on exact values, and so must
        # this one: a gain of 0.00004 rounds to 0.0, so a
        # candidate that really did improve must not be read as
        # a candidate that held.
        gate = gate_against_baseline(
            {"average_score": 0.5}, {"average_score": 0.50004}, tests_passed=True
        )

        self.assertTrue(gate["accepted"])

    def test_the_gate_rejects_a_candidate_that_regressed(self):
        gate = gate_against_baseline(
            {"average_score": 0.5}, {"average_score": 0.4}, tests_passed=True
        )

        self.assertFalse(gate["accepted"])

    def test_the_gate_refuses_a_score_that_is_not_a_number(self):
        with self.assertRaises(ValueError):
            gate_against_baseline({"average_score": 0.5}, {"average_score": None})

    def test_the_cli_writes_a_benchmark_report(self):
        from gravion_trainner import cli

        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / "cases.jsonl"
            dataset.write_text(
                json.dumps({"id": "tls", "prompt": "Explain what TLS does",
                            "expected_contains": ["encryption"]}) + "\n",
                encoding="utf-8",
            )
            output = Path(folder) / "report.json"

            code = cli.main(
                [
                    "benchmark",
                    "--dataset",
                    str(dataset),
                    "--base-url",
                    "http://127.0.0.1:9/v1",
                    "--model",
                    "primary",
                    "--output",
                    str(output),
                    "--allow-unreachable",
                ]
            )

            self.assertEqual(code, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertIn("benchmark", report)
            self.assertIn("methods", report)


if __name__ == "__main__":
    unittest.main()
