import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import gravion_trainner
from gravion_trainner import cli
from gravion_trainner.accuracy import accuracy_report, compact_report, promotion_gate
from gravion_trainner.evaluator import EvalCase, dedupe_cases, evaluate, load_dataset
from gravion_trainner.improvement import (
    build_preference_pairs,
    check_mistake_regressions,
    dedupe_mistakes,
    experiment_gate,
    mistake_regression_cases,
    summarize_mistakes,
)


class AccuracyReportTests(unittest.TestCase):
    def test_records_must_be_a_list_of_records(self):
        # A bare value or mapping is not a list of
        # records: iterating it crashes on a
        # non-iterable or scores its keys instead of
        # naming the caller error, as with a bare
        # mistakes list.
        for bad_records in (123, {"expected_intent": "chat"}, "chat", None):
            with self.assertRaises(ValueError):
                accuracy_report(bad_records)

    def test_per_intent_accuracy_confusions_and_weakest_ranking(self):
        report = accuracy_report(
            [
                {"expected_intent": "chat", "predicted_intent": "chat"},
                {"expected_intent": "chat", "predicted_intent": "support"},
                {"expected_intent": "support", "predicted_intent": "support"},
                {"expected_intent": "support", "predicted_intent": "chat"},
                {"expected_intent": "support", "predicted_intent": "chat"},
            ]
        )
        self.assertEqual(report["accuracy"], 0.4)
        self.assertEqual(report["per_intent"]["chat"]["accuracy"], 0.5)
        self.assertEqual(report["per_intent"]["support"]["accuracy"], 0.3333)
        self.assertEqual(report["weakest_intents"][0], "support")
        self.assertEqual(
            report["confusion_pairs"][0],
            {"expected": "support", "predicted": "chat", "count": 2},
        )

    def test_decimal_and_fraction_scores_are_accepted(self):
        # Scores decoded with parse_float=Decimal or
        # built as Fractions are stored numbers, as the
        # experiment gate accepts: the accuracy report
        # must score them instead of rejecting them,
        # and a huge int score must give the range
        # verdict instead of an OverflowError crash.
        from decimal import Decimal
        from fractions import Fraction

        report = accuracy_report(
            [
                {"expected_intent": "chat", "score": Decimal("1")},
                {"expected_intent": "chat", "score": Fraction(1, 2)},
            ]
        )
        self.assertEqual(report["correct"], 1)
        self.assertEqual(report["per_intent"]["chat"]["average_score"], 0.75)
        with self.assertRaises(ValueError):
            accuracy_report([{"expected_intent": "chat", "score": Decimal("NaN")}])
        with self.assertRaises(ValueError):
            accuracy_report([{"expected_intent": "chat", "score": 10**400}])
        with self.assertRaises(ValueError):
            accuracy_report(
                [{"expected_intent": "chat", "score": 1.0}],
                tolerance=Fraction(10**400, 1),
            )

    def test_regressions_block_promotion(self):
        baseline = accuracy_report(
            [
                {"expected_intent": "chat", "predicted_intent": "chat"},
                {"expected_intent": "support", "predicted_intent": "support"},
            ]
        )
        candidate = accuracy_report(
            [
                {"expected_intent": "chat", "predicted_intent": "chat"},
                {"expected_intent": "support", "predicted_intent": "chat"},
            ],
            baseline=baseline,
        )
        self.assertTrue(candidate["promotion_blocked"])
        self.assertEqual(candidate["regressions"][0]["intent"], "support")
        gate = promotion_gate(baseline, candidate, True)
        self.assertFalse(gate["accepted"])

    def test_regressions_order_on_folded_intent_names(self):
        # Regressions order on the folded intent name, as
        # per_intent does: ordering on the stated spelling
        # would list "Bravo" before "alpha" on letter case
        # alone, in both the accuracy report and the gate.
        records = [
            {"expected_intent": "alpha", "predicted_intent": "x"},
            {"expected_intent": "Bravo", "predicted_intent": "x"},
        ]
        report = accuracy_report(records, baseline={"alpha": 1.0, "Bravo": 1.0})
        self.assertEqual(
            [entry["intent"] for entry in report["regressions"]],
            ["alpha", "Bravo"],
        )
        baseline = accuracy_report(
            [
                {"expected_intent": "alpha", "predicted_intent": "alpha"},
                {"expected_intent": "Bravo", "predicted_intent": "Bravo"},
            ]
        )
        gate = promotion_gate(baseline, report, True)
        self.assertEqual(
            [entry["intent"] for entry in gate["regressions"]],
            ["alpha", "Bravo"],
        )

    def test_malformed_baseline_entries_fail_loudly(self):
        # A baseline entry that is not a usable accuracy must
        # not vanish silently: dropping the intent would hide
        # its regression and leave promotion unblocked.
        records = [{"expected_intent": "support", "predicted_intent": "chat"}]
        with self.assertRaises(ValueError):
            accuracy_report(records, baseline={"support": "1.0"})
        with self.assertRaises(ValueError):
            accuracy_report(records, baseline={"support": True})
        with self.assertRaises(ValueError):
            accuracy_report(
                records, baseline={"per_intent": {"support": {"support": 3}}}
            )
        with self.assertRaises(ValueError):
            accuracy_report(records, baseline={"per_intent": "support"})
        # A bare per-intent number is an unambiguous accuracy
        # and must still drive regression detection.
        report = accuracy_report(records, baseline={"per_intent": {"support": 1.0}})
        self.assertTrue(report["promotion_blocked"])
        self.assertEqual(report["regressions"][0]["intent"], "support")

    def test_baseline_partial_counts_fail_loudly(self):
        # An entry carrying one count beside an accuracy
        # states counts nobody can reconcile: the counts
        # branch needs both numbers, so a lone support or
        # correct value must fail loudly instead of being
        # skipped while the accuracy beside it decides.
        records = [{"expected_intent": "support", "predicted_intent": "chat"}]
        for stats in (
            {"support": 3, "accuracy": 1.0},
            {"correct": 3, "accuracy": 1.0},
            {"support": "lots", "accuracy": 1.0},
        ):
            with self.assertRaisesRegex(ValueError, "both support and correct"):
                accuracy_report(records, baseline={"per_intent": {"support": stats}})
        # Complete counts and a bare accuracy both still
        # drive regression detection.
        report = accuracy_report(
            records,
            baseline={"per_intent": {"support": {"support": 2, "correct": 2, "accuracy": 1.0}}},
        )
        self.assertTrue(report["promotion_blocked"])
        report = accuracy_report(
            records, baseline={"per_intent": {"support": {"accuracy": 1.0}}}
        )
        self.assertTrue(report["promotion_blocked"])

    def test_promotion_gate_accepts_hold_when_tests_pass(self):
        baseline = accuracy_report([{"expected_intent": "chat", "predicted_intent": "chat"}])
        candidate = accuracy_report([{"expected_intent": "chat", "predicted_intent": "chat"}], baseline=baseline)
        self.assertTrue(promotion_gate(baseline, candidate, True)["accepted"])
        self.assertFalse(promotion_gate(baseline, candidate, False)["accepted"])

    def test_promotion_gate_reconciles_candidate_promotion_blocked(self):
        # promotion_blocked states whether the
        # candidate's own regressions block its
        # promotion: a candidate stating promotion is
        # blocked beside an empty regression list, or
        # with no regression evidence at all, must
        # fail here instead of being accepted on a
        # verdict its own report refuses, as the
        # compact summary already rejects the same
        # mismatch in a quoted report.
        baseline = {"total": 2, "correct": 2, "accuracy": 1.0}
        for bad, message in (
            (
                {
                    "total": 2,
                    "correct": 2,
                    "accuracy": 1.0,
                    "regressions": [],
                    "promotion_blocked": True,
                },
                "candidate promotion_blocked does not match its regressions",
            ),
            (
                {
                    "total": 2,
                    "correct": 2,
                    "accuracy": 1.0,
                    "regressions": [{"intent": "chat"}],
                    "promotion_blocked": False,
                },
                "candidate promotion_blocked does not match its regressions",
            ),
            (
                {"total": 2, "correct": 2, "accuracy": 1.0, "promotion_blocked": True},
                "candidate promotion_blocked does not match its regressions",
            ),
            (
                {"total": 2, "correct": 2, "accuracy": 1.0, "promotion_blocked": "yes"},
                "candidate promotion_blocked must be a boolean",
            ),
        ):
            with self.assertRaisesRegex(ValueError, message):
                promotion_gate(baseline, bad, True)
        # A blocked verdict backed by a stated
        # regression, or by one the recomputation
        # finds, rejects as before instead of failing
        # as corrupt.
        stated = promotion_gate(
            baseline,
            {
                "total": 2,
                "correct": 2,
                "accuracy": 1.0,
                "regressions": [
                    {
                        "intent": "chat",
                        "baseline_accuracy": 0.9,
                        "candidate_accuracy": 0.8,
                        "drop": 0.1,
                    }
                ],
                "promotion_blocked": True,
            },
            True,
        )
        self.assertFalse(stated["accepted"])
        recomputed = promotion_gate(
            {
                "total": 2,
                "correct": 2,
                "accuracy": 1.0,
                "per_intent": {"chat": {"support": 2, "correct": 2, "accuracy": 1.0}},
            },
            {
                "total": 2,
                "correct": 1,
                "accuracy": 0.5,
                "per_intent": {"chat": {"support": 2, "correct": 1, "accuracy": 0.5}},
                "promotion_blocked": True,
            },
            True,
        )
        self.assertFalse(recomputed["accepted"])
        # Reports accuracy_report produced reconcile:
        # a clear candidate accepts and a blocked one
        # rejects without failing as corrupt.
        baseline_report = accuracy_report(
            [
                {"expected_intent": "chat", "predicted_intent": "chat"},
                {"expected_intent": "chat", "predicted_intent": "chat"},
            ]
        )
        clear = accuracy_report(
            [{"expected_intent": "chat", "predicted_intent": "chat"}],
            baseline=baseline_report,
        )
        self.assertTrue(promotion_gate(baseline_report, clear, True)["accepted"])
        blocked = accuracy_report(
            [{"expected_intent": "chat", "predicted_intent": "support"}],
            baseline=baseline_report,
        )
        self.assertFalse(promotion_gate(baseline_report, blocked, True)["accepted"])

    def test_accuracy_report_rejects_contradictory_correct_flag(self):
        # A record claiming correct=True while its predicted
        # label differs from the expected label would silently
        # inflate accuracy and hide the confusion pair.
        with self.assertRaises(ValueError):
            accuracy_report(
                [{"expected_intent": "chat", "predicted_intent": "support", "correct": True}]
            )
        with self.assertRaises(ValueError):
            accuracy_report(
                [{"expected_intent": "chat", "predicted_intent": "chat", "correct": False}]
            )
        report = accuracy_report(
            [{"expected_intent": "chat", "predicted_intent": "chat", "correct": True}]
        )
        self.assertEqual(report["accuracy"], 1.0)
        # With no predicted label, a correct flag that
        # disagrees with the score at the pass threshold
        # states two verdicts for one record.
        with self.assertRaisesRegex(ValueError, "contradicts its score"):
            accuracy_report(
                [{"expected_intent": "chat", "score": 0.1, "correct": True}]
            )
        with self.assertRaisesRegex(ValueError, "contradicts its score"):
            accuracy_report(
                [{"expected_intent": "chat", "score": 0.9, "correct": False}],
                pass_threshold=0.5,
            )
        agreeing = accuracy_report(
            [{"expected_intent": "chat", "score": 0.9, "correct": True}],
            pass_threshold=0.5,
        )
        self.assertEqual(agreeing["accuracy"], 1.0)
        # A stated prediction and a stated score are
        # two verdicts too: a matching label beside a
        # failing score (or a mismatching label beside
        # a passing one) must not score on the label
        # alone.
        with self.assertRaisesRegex(ValueError, "score contradicts its predicted label"):
            accuracy_report(
                [{"expected_intent": "chat", "predicted_intent": "chat", "score": 0.1}],
                pass_threshold=0.5,
            )
        with self.assertRaisesRegex(ValueError, "score contradicts its predicted label"):
            accuracy_report(
                [{"expected_intent": "chat", "predicted_intent": "code", "score": 0.9}],
                pass_threshold=0.5,
            )
        labelled = accuracy_report(
            [{"expected_intent": "chat", "predicted_intent": "chat", "score": 0.9}],
            pass_threshold=0.5,
        )
        self.assertEqual(labelled["accuracy"], 1.0)

    def test_accuracy_report_rejects_disagreeing_label_aliases(self):
        # Expected and predicted aliases name one label
        # each: two aliases carrying different values
        # state two labels for one record, and silently
        # keeping the first would score it against a
        # label its author may not have meant.
        with self.assertRaises(ValueError):
            accuracy_report(
                [{"expected_intent": "chat", "intent": "support", "predicted_intent": "chat"}]
            )
        with self.assertRaises(ValueError):
            accuracy_report(
                [{"expected_intent": "chat", "predicted_intent": "chat", "predicted": "support"}]
            )
        # Aliases agreeing once case and spacing fold are
        # one label stated twice, and a blank alias falls
        # through to the stated one.
        report = accuracy_report(
            [{"expected_intent": "Chat", "intent": " chat ", "predicted_intent": "", "predicted": "Chat"}]
        )
        self.assertEqual(report["accuracy"], 1.0)
        self.assertEqual(report["per_intent"]["Chat"]["support"], 1)

    def test_accuracy_report_rejects_non_string_label_aliases(self):
        # A stated label that is not a string is
        # malformed, not absent: ignoring it would
        # score the record on its fallback score
        # instead of the label its author stated.
        with self.assertRaisesRegex(ValueError, "must be a string"):
            accuracy_report(
                [{"expected_intent": "chat", "predicted_intent": 42, "score": 1.0}]
            )
        with self.assertRaisesRegex(ValueError, "must be a string"):
            accuracy_report(
                [{"expected_intent": ["chat"], "predicted_intent": "chat"}]
            )
        # A null label states no label and still falls
        # through to the score, as a blank alias does.
        report = accuracy_report(
            [{"expected_intent": "chat", "predicted_intent": None, "score": 1.0}]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_accuracy_report_folds_intent_names_when_scoring_records(self):
        # Intent names fold the way they match across
        # reports: a case-variant prediction is the
        # expected intent, not a confusion, and records
        # stating one intent under case variants group
        # into one per_intent entry instead of two
        # entries the promotion gate rejects as
        # duplicated.
        report = accuracy_report(
            [
                {"expected_intent": "Chat", "predicted_intent": "chat"},
                {"expected_intent": "chat", "predicted_intent": "CHAT", "correct": True},
                {"expected_intent": "web  search", "predicted_intent": "web search"},
            ]
        )
        self.assertEqual(report["accuracy"], 1.0)
        self.assertEqual(report["confusion_pairs"], [])
        self.assertEqual(report["per_intent"]["Chat"]["support"], 2)
        self.assertNotIn("chat", report["per_intent"])
        gate = promotion_gate(
            {"accuracy": 1.0, "per_intent": {"chat": {"accuracy": 1.0}}},
            report,
            tests_passed=True,
        )
        self.assertTrue(gate["accepted"])
        # A correct flag denying a case-variant match
        # still contradicts its predicted label, and
        # case-variant predictions share one confusion
        # pair under the first-seen spelling.
        with self.assertRaises(ValueError):
            accuracy_report(
                [{"expected_intent": "chat", "predicted_intent": "Chat", "correct": False}]
            )
        report = accuracy_report(
            [
                {"expected_intent": "chat", "predicted_intent": "Support"},
                {"expected_intent": "chat", "predicted_intent": "support"},
            ]
        )
        self.assertEqual(
            report["confusion_pairs"],
            [{"expected": "chat", "predicted": "Support", "count": 2}],
        )

    def test_accuracy_report_folds_synthetic_incorrect_label_into_confusions(self):
        # A record with no predicted label that fails
        # carries the synthetic "incorrect" label: it
        # folds like a stated prediction, so it shares
        # one confusion pair with a record predicting
        # "Incorrect" instead of splitting the pair by
        # letter case, under the first-seen spelling.
        report = accuracy_report(
            [
                {"expected_intent": "chat", "predicted_intent": "Incorrect"},
                {"expected_intent": "chat", "correct": False},
            ]
        )
        self.assertEqual(
            report["confusion_pairs"],
            [{"expected": "chat", "predicted": "Incorrect", "count": 2}],
        )
        report = accuracy_report(
            [
                {"expected_intent": "chat", "correct": False},
                {"expected_intent": "chat", "predicted_intent": "Incorrect"},
            ]
        )
        self.assertEqual(
            report["confusion_pairs"],
            [{"expected": "chat", "predicted": "incorrect", "count": 2}],
        )

    def test_accuracy_report_confusions_reconcile_for_incorrect_intent(self):
        # The synthetic failure label folds to
        # "incorrect", so a failed record whose intent
        # is itself named "incorrect" states a
        # predicted label folding to its expected one:
        # skipping its confusion pair would lose the
        # failure from the tracking and leave the pair
        # counts short of total minus correct.
        report = accuracy_report(
            [
                {"expected_intent": "incorrect", "correct": False},
                {"expected_intent": "chat", "correct": False},
                {"expected_intent": "chat", "correct": True},
            ]
        )
        self.assertEqual(
            report["confusion_pairs"],
            [
                {"expected": "chat", "predicted": "incorrect", "count": 1},
                {"expected": "incorrect", "predicted": "incorrect", "count": 1},
            ],
        )
        self.assertEqual(
            sum(pair["count"] for pair in report["confusion_pairs"]),
            report["total"] - report["correct"],
        )

    def test_compact_report_is_short_and_structured(self):
        report = accuracy_report(
            [
                {"expected_intent": "chat", "predicted_intent": "support"},
                {"expected_intent": "support", "predicted_intent": "support"},
            ]
        )
        compact = compact_report({**report, "dedup": {"removed": 2}})
        self.assertEqual(compact["accuracy"], 0.5)
        self.assertEqual(compact["duplicates_removed"], 2)
        self.assertNotIn("results", compact)

    def test_compact_report_only_slices_ranked_lists(self):
        # A mapping or bare string under a ranked-list key
        # is not a top three: slicing it would crash the
        # summary or report its first characters as entries.
        compact = compact_report(
            {
                "accuracy": 0.5,
                "confusion_pairs": {"chat": "support"},
                "regressions": "none",
            }
        )
        self.assertNotIn("top_confusions", compact)
        self.assertNotIn("regressions", compact)
        ranked = compact_report(
            {
                "confusion_pairs": [
                    {"expected": "a", "predicted": "b", "count": 4},
                    {"expected": "c", "predicted": "d", "count": 3},
                    {"expected": "e", "predicted": "f", "count": 2},
                    {"expected": "g", "predicted": "h", "count": 1},
                ]
            }
        )
        self.assertEqual(len(ranked["top_confusions"]), 3)

    def test_compact_report_validates_confusion_pairs(self):
        # The top confusions are quoted in logs: a pair
        # with an invisible label, a malformed count, a
        # folded duplicate, a self-pairing other than
        # the synthetic failure label, an unranked list
        # or counts contradicting the quoted totals
        # must fail here instead of travelling into the
        # log as a plausible result.
        for bad in (
            {"confusion_pairs": [["a", "b"]]},
            {"confusion_pairs": [{"expected": "chat\u200b", "predicted": "support", "count": 1}]},
            {"confusion_pairs": [{"expected": "chat", "predicted": " ", "count": 1}]},
            {"confusion_pairs": [{"expected": "chat", "predicted": "support", "count": 0}]},
            {"confusion_pairs": [{"expected": "chat", "predicted": "support", "count": True}]},
            {
                "confusion_pairs": [
                    {"expected": "chat", "predicted": "support", "count": 1},
                    {"expected": " Chat ", "predicted": "Support", "count": 1},
                ]
            },
            {"confusion_pairs": [{"expected": "chat", "predicted": "Chat", "count": 1}]},
            {
                "confusion_pairs": [
                    {"expected": "chat", "predicted": "support", "count": 1},
                    {"expected": "support", "predicted": "chat", "count": 2},
                ]
            },
            {
                "total": 3,
                "correct": 2,
                "confusion_pairs": [
                    {"expected": "chat", "predicted": "support", "count": 99}
                ],
            },
            {"total": 3, "correct": 1, "confusion_pairs": []},
            {
                "per_intent": {"chat": {"support": 2, "correct": 1, "accuracy": 0.5}},
                "confusion_pairs": [
                    {"expected": "support", "predicted": "chat", "count": 1}
                ],
            },
            {
                "per_intent": {"chat": {"support": 2, "correct": 1, "accuracy": 0.5}},
                "confusion_pairs": [
                    {"expected": "chat", "predicted": "support", "count": 2}
                ],
            },
        ):
            with self.assertRaises(ValueError):
                compact_report(bad)
        # The synthetic failure label pairs the intent
        # named "incorrect" with itself, and a report
        # accuracy_report produced reconciles.
        synthetic = compact_report(
            {
                "total": 1,
                "correct": 0,
                "confusion_pairs": [
                    {"expected": "incorrect", "predicted": "incorrect", "count": 1}
                ],
            }
        )
        self.assertEqual(len(synthetic["top_confusions"]), 1)

    def test_compact_report_rejects_dot_slash_whitespace_and_decomposed_labels(self):
        # The top confusions and the gate regressions
        # are quoted in logs: a dot or slash impostor,
        # a non-plain-space whitespace character or a
        # decomposed spelling in a label or regression
        # intent names an intent no recomputation can
        # match, so each must fail here instead of
        # travelling into the log as a plausible result,
        # while a clean label with an ASCII dot, an
        # ASCII slash or a plain space still compacts.
        for bad_label, pattern in (
            ("chat\u2024x", "dot impersonator"),
            ("chat\uff0fx", "slash impersonator"),
            ("chat\u2044x", "slash impersonator"),
            ("chat\u00a0x", "whitespace impersonator"),
            ("cafe\u0301", "decomposed"),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report(
                    {
                        "confusion_pairs": [
                            {
                                "expected": bad_label,
                                "predicted": "support",
                                "count": 1,
                            }
                        ]
                    }
                )
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report(
                    {
                        "gate": {
                            "accepted": False,
                            "regressions": [{"intent": bad_label}],
                        }
                    }
                )
        clean = compact_report(
            {
                "total": 1,
                "correct": 0,
                "confusion_pairs": [
                    {
                        "expected": "chat.support",
                        "predicted": "chat/support",
                        "count": 1,
                    }
                ],
                "gate": {
                    "accepted": False,
                    "regressions": [{"intent": "chat support"}],
                },
            }
        )
        self.assertEqual(len(clean["top_confusions"]), 1)

    def test_accuracy_report_rejects_dash_impostor_labels_and_baselines(self):
        # A dash-shaped character reads as the hyphen
        # separator in listings yet compares as a
        # different intent, so it splits one intent
        # into two groups nobody can tell apart: the
        # record labels, both baseline spellings, the
        # gate regressions and the confusion pairs all
        # reject it, while a clean label with a plain
        # hyphen-minus still reports. The hyphen bullet,
        # two-em and three-em dashes are dash-shaped
        # too, even though the first is other
        # punctuation and the last two are newer dash
        # punctuation.
        for bad_char, pattern in (
            ("\u2010", "dash impersonator"),            ("\u2011", "dash impersonator"),            ("\u2012", "dash impersonator"),            ("\u2013", "dash impersonator"),            ("\u2014", "dash impersonator"),            ("\u2015", "dash impersonator"),            ("\u2212", "dash impersonator"),            ("\ufe58", "dash impersonator"),            ("\ufe63", "dash impersonator"),            ("\uff0d", "dash impersonator"),            ("\u2043", "dash impersonator"),            ("\u2e3a", "dash impersonator"),            ("\u2e3b", "dash impersonator"),        ):
            bad_label = "chat" + bad_char + "support"
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [
                        {
                            "expected_intent": bad_label,
                            "predicted_intent": bad_label,
                            "correct": True,
                        }
                    ]
                )
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [
                        {
                            "expected_intent": "chat",
                            "predicted_intent": bad_label,
                            "correct": False,
                        }
                    ]
                )
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [
                        {
                            "expected_intent": "chat",
                            "predicted_intent": "chat",
                            "correct": True,
                        }
                    ],
                    baseline={
                        "per_intent": {
                            bad_label: {"accuracy": 1.0, "support": 1, "correct": 1}
                        }
                    },
                )
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [
                        {
                            "expected_intent": "chat",
                            "predicted_intent": "chat",
                            "correct": True,
                        }
                    ],
                    baseline={bad_label: 1.0},
                )
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report(
                    {
                        "gate": {
                            "accepted": False,
                            "regressions": [{"intent": bad_label}],
                        }
                    }
                )
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report(
                    {
                        "confusion_pairs": [
                            {
                                "expected": bad_label,
                                "predicted": "support",
                                "count": 1,
                            }
                        ]
                    }
                )
        clean = accuracy_report(
            [{"expected_intent": "chat-support", "predicted_intent": "chat-support", "correct": True}],
            baseline={"chat-support": 1.0},
        )
        self.assertEqual(clean["accuracy"], 1.0)

    def test_accuracy_report_rejects_colon_and_semicolon_impostor_labels_and_baselines(self):
        # A colon-shaped or semicolon-shaped character reads
        # as the separator in listings yet compares as a
        # different intent, so it splits one intent into two
        # groups nobody can tell apart: the record labels,
        # both baseline spellings, the gate regressions and
        # the confusion pairs all reject it, while a clean
        # label with a plain colon or a plain semicolon
        # still reports. The endpoint hostname and path
        # validators already reject both families; the
        # accuracy labels and baseline intent names carried
        # no colon or semicolon check at all.
        for bad_char, pattern in (
            ("\uff1a", "colon impersonator"),
            ("\u2236", "colon impersonator"),
            ("\u0589", "colon impersonator"),
            ("\ufe13", "colon impersonator"),
            ("\uff1b", "semicolon impersonator"),
            ("\u061b", "semicolon impersonator"),
            ("\u1364", "semicolon impersonator"),
            ("\u204f", "semicolon impersonator"),
            ("\u236e", "semicolon impersonator"),
            ("\u2e35", "semicolon impersonator"),
        ):
            bad_label = "chat" + bad_char + "support"
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [
                        {
                            "expected_intent": bad_label,
                            "predicted_intent": bad_label,
                            "correct": True,
                        }
                    ]
                )
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [
                        {
                            "expected_intent": "chat",
                            "predicted_intent": bad_label,
                            "correct": False,
                        }
                    ]
                )
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [
                        {
                            "expected_intent": "chat",
                            "predicted_intent": "chat",
                            "correct": True,
                        }
                    ],
                    baseline={
                        "per_intent": {
                            bad_label: {"accuracy": 1.0, "support": 1, "correct": 1}
                        }
                    },
                )
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [
                        {
                            "expected_intent": "chat",
                            "predicted_intent": "chat",
                            "correct": True,
                        }
                    ],
                    baseline={bad_label: 1.0},
                )
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report(
                    {
                        "gate": {
                            "accepted": False,
                            "regressions": [{"intent": bad_label}],
                        }
                    }
                )
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report(
                    {
                        "confusion_pairs": [
                            {
                                "expected": bad_label,
                                "predicted": "support",
                                "count": 1,
                            }
                        ]
                    }
                )
        clean = accuracy_report(
            [{"expected_intent": "chat:support;v2", "predicted_intent": "chat:support;v2", "correct": True}],
            baseline={"chat:support;v2": 1.0},
        )
        self.assertEqual(clean["accuracy"], 1.0)

    def test_accuracy_report_rejects_comma_dollar_percent_equals_at_and_backslash_impostor_labels_and_baselines(self):
        # A comma-shaped, dollar-shaped, percent-shaped,
        # equals-shaped, at-shaped or backslash-shaped
        # character reads as the separator or marker in
        # listings yet compares as a different intent, so
        # it splits one intent into two groups nobody can
        # tell apart: the record labels, both baseline
        # spellings, the gate regressions and the confusion
        # pairs all reject it, while a clean label with a
        # plain comma, dollar sign, percent sign, equals
        # sign, commercial at or backslash still reports.
        # The accuracy labels carried no comma, dollar,
        # percent, equals, at-sign or backslash check at
        # all; the two consecutive equals sign U+2A75 was
        # not listed in the equals family anywhere.
        for bad_char, pattern in (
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
            bad_label = "chat" + bad_char + "support"
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [
                        {
                            "expected_intent": bad_label,
                            "predicted_intent": bad_label,
                            "correct": True,
                        }
                    ]
                )
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [
                        {
                            "expected_intent": "chat",
                            "predicted_intent": bad_label,
                            "correct": False,
                        }
                    ]
                )
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [
                        {
                            "expected_intent": "chat",
                            "predicted_intent": "chat",
                            "correct": True,
                        }
                    ],
                    baseline={
                        "per_intent": {
                            bad_label: {"accuracy": 1.0, "support": 1, "correct": 1}
                        }
                    },
                )
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [
                        {
                            "expected_intent": "chat",
                            "predicted_intent": "chat",
                            "correct": True,
                        }
                    ],
                    baseline={bad_label: 1.0},
                )
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report(
                    {
                        "gate": {
                            "accepted": False,
                            "regressions": [{"intent": bad_label}],
                        }
                    }
                )
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report(
                    {
                        "confusion_pairs": [
                            {
                                "expected": bad_label,
                                "predicted": "support",
                                "count": 1,
                            }
                        ]
                    }
                )
        clean = accuracy_report(
            [{"expected_intent": "chat,support$v2%w=x@y\\z", "predicted_intent": "chat,support$v2%w=x@y\\z", "correct": True}],
            baseline={"chat,support$v2%w=x@y\\z": 1.0},
        )
        self.assertEqual(clean["accuracy"], 1.0)

    def test_compact_report_validates_weakest_ranking(self):
        # The weakest ranking is quoted in logs: a
        # non-string entry or route must fail loudly,
        # a ranking repeating one intent under case or
        # whitespace folding must fail too, and an empty
        # ranking must not fall through to a separately
        # stated route.
        with self.assertRaises(ValueError):
            compact_report({"weakest_intents": ["chat", 7]})
        with self.assertRaises(ValueError):
            compact_report({"weakest_intents": ["chat", "chat"]})
        with self.assertRaises(ValueError):
            compact_report({"weakest_intents": ["chat", " Chat "]})
        with self.assertRaises(ValueError):
            compact_report({"weakest_route": 7})
        empty = compact_report(
            {"weakest_intents": [], "weakest_route": "chat"}
        )
        self.assertNotIn("weakest", empty)
        routed = compact_report({"weakest_route": "chat"})
        self.assertEqual(routed["weakest"], "chat")

    def test_compact_report_rejects_malformed_scores_and_counts(self):
        # The compact summary is what progress logs quote:
        # a string accuracy, a correct count beyond its
        # total, or an accuracy contradicting its counts
        # must fail here instead of travelling into the
        # log as a plausible number.
        for bad in (
            {"accuracy": "0.9", "total": 3, "correct": 2},
            {"accuracy": 0.9, "total": 3, "correct": 5},
            {"accuracy": 0.1, "total": 4, "correct": 4},
            {"accuracy": 0.5, "promotion_blocked": "no"},
            {"dedup": {"removed": -1}},
            {"gate": {"accepted": "yes"}},
            {"case_count": 5, "total": 3, "correct": 3},
            {"dedup": {"input": 4, "kept": 3, "removed": 2}},
            {"dedup": {"input": "4", "kept": 3, "removed": 1}},
        ):
            with self.assertRaises(ValueError):
                compact_report(bad)
        safe = compact_report(
            {"accuracy": 0.5, "total": 4, "correct": 2, "dedup": {"removed": 1}}
        )
        self.assertEqual(safe["accuracy"], 0.5)
        self.assertEqual(safe["duplicates_removed"], 1)

    def test_compact_report_reconciles_gate_verdict_with_its_evidence(self):
        # The quoted gate verdict must agree with the
        # evidence the gate carries: an accepted verdict
        # beside failed tests or stated regressions, or
        # a delta its scores deny, quotes a promotion
        # nobody granted.
        for bad, message in (
            (
                {"gate": {"accepted": True, "tests_passed": False}},
                "gate accepted does not match its tests_passed",
            ),
            (
                {"gate": {"accepted": True, "tests_passed": "yes"}},
                "gate tests_passed must be a boolean",
            ),
            (
                {"gate": {"accepted": True, "regressions": [{"intent": "chat"}]}},
                "gate accepted does not match its regressions",
            ),
            (
                {"gate": {"accepted": False, "regressions": "chat"}},
                "gate regressions must be a list",
            ),
            (
                {
                    "gate": {
                        "accepted": True,
                        "baseline_accuracy": 0.9,
                        "candidate_accuracy": 0.8,
                        "delta": 0.1,
                    }
                },
                "gate delta does not match its scores",
            ),
            (
                {
                    "gate": {
                        "accepted": False,
                        "baseline_score": 0.5,
                        "candidate_score": 0.5,
                        "delta": 2,
                    }
                },
                "gate delta must be between -1 and 1",
            ),
        ):
            with self.assertRaisesRegex(ValueError, message):
                compact_report(bad)
        accepted = compact_report(
            {
                "gate": {
                    "accepted": True,
                    "tests_passed": True,
                    "regressions": [],
                    "baseline_accuracy": 0.8,
                    "candidate_accuracy": 0.9,
                    "delta": 0.1,
                }
            }
        )
        self.assertTrue(accepted["gate_accepted"])
        rejected = compact_report(
            {
                "gate": {
                    "accepted": False,
                    "tests_passed": False,
                    "baseline_score": 0.9,
                    "candidate_score": 0.8,
                    "delta": -0.1,
                }
            }
        )
        self.assertFalse(rejected["gate_accepted"])

    def test_compact_report_validates_gate_regression_entries(self):
        # The gate's regressions are the evidence its
        # verdict rests on: an entry naming no intent,
        # carrying an invisible character, listing one
        # intent twice under folding, or stating
        # numbers that contradict each other must fail
        # here instead of travelling into the log as a
        # rejection nobody can verify, as quoted
        # regressions already must.
        for bad in (
            {"gate": {"accepted": False, "regressions": [7]}},
            {"gate": {"accepted": False, "regressions": [{"intent": 123}]}},
            {"gate": {"accepted": False, "regressions": [{"intent": "chat\u200b"}]}},
            {
                "gate": {
                    "accepted": False,
                    "regressions": [{"intent": "Chat"}, {"intent": " chat "}],
                }
            },
            {
                "gate": {
                    "accepted": False,
                    "regressions": [
                        {
                            "intent": "chat",
                            "baseline_accuracy": 0.9,
                            "candidate_accuracy": 0.8,
                            "drop": 0.5,
                        }
                    ],
                }
            },
            {
                "gate": {
                    "accepted": False,
                    "regressions": [
                        {
                            "intent": "chat",
                            "baseline_accuracy": 0.8,
                            "candidate_accuracy": 0.9,
                        }
                    ],
                }
            },
        ):
            with self.assertRaises(ValueError):
                compact_report(bad)
        rejected = compact_report(
            {
                "gate": {
                    "accepted": False,
                    "tests_passed": True,
                    "regressions": [
                        {
                            "intent": "chat",
                            "baseline_accuracy": 0.9,
                            "candidate_accuracy": 0.8,
                            "drop": 0.1,
                        }
                    ],
                    "baseline_accuracy": 0.9,
                    "candidate_accuracy": 0.8,
                    "delta": -0.1,
                }
            }
        )
        self.assertFalse(rejected["gate_accepted"])
        # A verdict promotion_gate itself produced
        # reconciles with its regression evidence.
        gate = promotion_gate(
            {
                "total": 2,
                "correct": 2,
                "accuracy": 1.0,
                "per_intent": {"chat": {"support": 2, "correct": 2, "accuracy": 1.0}},
            },
            {
                "total": 2,
                "correct": 1,
                "accuracy": 0.5,
                "per_intent": {"chat": {"support": 2, "correct": 1, "accuracy": 0.5}},
            },
            True,
        )
        self.assertFalse(compact_report({"gate": gate})["gate_accepted"])

    def test_compact_report_reconciles_promotion_blocked_with_regressions(self):
        # promotion_blocked states whether the report's
        # regressions block promotion: blocked=False
        # beside a stated regression, or blocked=True
        # beside none, quotes a verdict its own
        # regression list denies.
        for bad in (
            {"promotion_blocked": False, "regressions": [{"intent": "chat"}]},
            {"promotion_blocked": True, "regressions": []},
        ):
            with self.assertRaisesRegex(
                ValueError, "promotion_blocked does not match its regressions"
            ):
                compact_report(bad)
        blocked = compact_report(
            {"promotion_blocked": True, "regressions": [{"intent": "chat"}]}
        )
        self.assertTrue(blocked["promotion_blocked"])
        self.assertEqual(len(blocked["regressions"]), 1)
        clear = compact_report({"promotion_blocked": False, "regressions": []})
        self.assertFalse(clear["promotion_blocked"])
        self.assertNotIn("regressions", clear)

    def test_compact_report_rejects_malformed_regression_entries(self):
        # Quoted regressions travel into progress logs:
        # an entry naming no intent, listing one intent
        # twice under folding, or carrying numbers that
        # contradict each other states a regression
        # nobody can verify, as the promotion gate
        # already rejects of supplied entries.
        for bad in (
            {"promotion_blocked": False, "regressions": "chat regressed"},
            {"regressions": [7]},
            {"regressions": [{"intent": "  "}]},
            {"regressions": [{"intent": "Chat"}, {"intent": " chat "}]},
            {
                "regressions": [
                    {
                        "intent": "chat",
                        "baseline_accuracy": 0.9,
                        "candidate_accuracy": 0.8,
                        "drop": 0.5,
                    }
                ]
            },
            {
                "regressions": [
                    {
                        "intent": "chat",
                        "baseline_accuracy": 0.8,
                        "candidate_accuracy": 0.9,
                    }
                ]
            },
            {
                "regressions": [
                    {"intent": "chat", "baseline_accuracy": 0.4, "drop": 0.9}
                ]
            },
        ):
            with self.assertRaises(ValueError):
                compact_report(bad)
        quoted = compact_report(
            {
                "promotion_blocked": True,
                "regressions": [
                    {
                        "intent": "chat",
                        "baseline_accuracy": 0.9,
                        "candidate_accuracy": 0.8,
                        "drop": 0.1,
                    }
                ],
            }
        )
        self.assertEqual(quoted["regressions"][0]["intent"], "chat")

    def test_compact_report_rejects_accuracy_over_zero_cases(self):
        # An accuracy over zero evaluated cases states
        # a number no run measured: quoting it beside
        # a zero total would carry a plausible-looking
        # score into the log.
        for bad in (
            {"accuracy": 1.0, "total": 0, "correct": 0},
            {"accuracy": 0.5, "case_count": 0, "correct": 0},
        ):
            with self.assertRaisesRegex(
                ValueError, "accuracy does not match its counts"
            ):
                compact_report(bad)
        zero = compact_report({"total": 0, "correct": 0})
        self.assertEqual(zero["total"], 0)

    def test_compact_report_accuracy_boundary_decides_on_exact_value(self):
        # An accuracy exactly 0.0002 from its counts
        # (0.2498 against 1 of 4) sits on the tolerance
        # the promotion gate accepts: float subtraction
        # reads it as just over and would reject the
        # report, so the compact check decides on the
        # exact stored value, while a wider gap still
        # fails.
        boundary = compact_report({"accuracy": 0.2498, "total": 4, "correct": 1})
        self.assertEqual(boundary["accuracy"], 0.2498)
        with self.assertRaisesRegex(ValueError, "accuracy does not match its counts"):
            compact_report({"accuracy": 0.2497, "total": 4, "correct": 1})

    def test_compact_report_reconciles_dedup_kept_and_duplicates(self):
        # case_count counts the kept cases an evaluation
        # ran and the duplicates list names every removed
        # case: a dedup block keeping a different number,
        # or listing fewer duplicates than it removed,
        # states a dedupe nobody ran.
        for bad in (
            {
                "case_count": 5,
                "dedup": {"input": 10, "kept": 3, "removed": 7, "duplicates": []},
            },
            {"dedup": {"input": 3, "kept": 2, "removed": 1, "duplicates": []}},
            {"dedup": {"removed": 1, "duplicates": "one"}},
        ):
            with self.assertRaises(ValueError):
                compact_report(bad)
        kept = compact_report(
            {
                "case_count": 2,
                "dedup": {
                    "input": 3,
                    "kept": 2,
                    "removed": 1,
                    "duplicates": [{"id": "b", "duplicate_of": "a", "kind": "exact"}],
                },
            }
        )
        self.assertEqual(kept["duplicates_removed"], 1)
        # A mistake summary counts its input records as
        # total beside the same dedup block, so total
        # alone does not have to equal the kept count.
        summary = compact_report(
            {
                "total": 3,
                "dedup": {
                    "input": 3,
                    "kept": 2,
                    "removed": 1,
                    "duplicates": [{"prompt": "p", "kind": "exact"}],
                },
            }
        )
        self.assertEqual(summary["duplicates_removed"], 1)

    def test_compact_report_reconciles_correct_against_case_count(self):
        # case_count counts the cases a run evaluated,
        # so a correct count beyond it, or an accuracy
        # contradicting it, states counts no run
        # produced even when no total is stated beside
        # them.
        for bad in (
            {"case_count": 2, "correct": 5},
            {"accuracy": 0.1, "case_count": 4, "correct": 4},
        ):
            with self.assertRaises(ValueError):
                compact_report(bad)
        safe = compact_report(
            {"accuracy": 0.5, "case_count": 4, "correct": 2}
        )
        self.assertEqual(safe["correct"], 2)

    def test_compact_report_reconciles_weakest_ranking_with_per_intent(self):
        # The weakest ranking ranks the report's measured
        # intents: a ranking placing a stronger intent
        # first, naming an intent never measured, or
        # omitting one that was states a weakest result
        # its own per_intent breakdown denies. Equal raw
        # accuracies rank the larger support first, as
        # accuracy_report ranks them.
        counted = {
            "total": 20,
            "correct": 15,
            "accuracy": 0.75,
            "per_intent": {
                "chat": {"support": 10, "correct": 10, "accuracy": 1.0},
                "coder": {"support": 10, "correct": 5, "accuracy": 0.5},
            },
        }
        for bad_weakest in (["chat", "coder"], ["coder", "ghost"], ["coder"]):
            with self.assertRaises(ValueError):
                compact_report({**counted, "weakest_intents": bad_weakest})
        ranked = compact_report({**counted, "weakest_intents": ["coder", "chat"]})
        self.assertEqual(ranked["weakest"], ["coder", "chat"])
        tied = {
            "total": 6,
            "correct": 3,
            "accuracy": 0.5,
            "per_intent": {
                "chat": {"support": 2, "correct": 1},
                "coder": {"support": 4, "correct": 2},
            },
        }
        with self.assertRaisesRegex(ValueError, "per_intent ranking"):
            compact_report({**tied, "weakest_intents": ["chat", "coder"]})
        tied_ranked = compact_report({**tied, "weakest_intents": ["coder", "chat"]})
        self.assertEqual(tied_ranked["weakest"], ["coder", "chat"])
        # Accuracy-only entries state rounded accuracies,
        # so only an inversion beyond four-decimal
        # rounding denies the ranking.
        accuracy_only = {
            "per_intent": {
                "chat": {"accuracy": 0.9},
                "coder": {"accuracy": 0.5},
            }
        }
        with self.assertRaisesRegex(ValueError, "per_intent ranking"):
            compact_report({**accuracy_only, "weakest_intents": ["chat", "coder"]})
        within_slack = compact_report(
            {
                "per_intent": {
                    "chat": {"accuracy": 0.5001},
                    "coder": {"accuracy": 0.5},
                },
                "weakest_intents": ["chat", "coder"],
            }
        )
        self.assertEqual(within_slack["weakest"], ["chat", "coder"])

    def test_weakest_ranking_breaks_ties_on_folded_name(self):
        # Intents group on the folded name, so a tie in
        # raw accuracy and support breaks on the folded
        # name too: breaking it on the first-seen
        # spelling would rank "Bravo" ahead of "alpha"
        # on letter case alone, and the same folded
        # data would rank differently when another
        # spelling is seen first. The compact check
        # must accept the ranking accuracy_report
        # itself produced.
        records = [
            {"expected_intent": "Bravo", "correct": True},
            {"expected_intent": "Bravo", "correct": False},
            {"expected_intent": "alpha", "correct": True},
            {"expected_intent": "alpha", "correct": False},
        ]
        report = accuracy_report(records)
        self.assertEqual(report["weakest_intents"], ["alpha", "Bravo"])
        self.assertEqual(list(report["per_intent"]), ["alpha", "Bravo"])
        compact = compact_report(report)
        self.assertEqual(compact["weakest"], ["alpha", "Bravo"])
        with self.assertRaisesRegex(ValueError, "per_intent ranking"):
            compact_report({**report, "weakest_intents": ["Bravo", "alpha"]})

    def test_compact_report_reconciles_per_intent_counts_with_totals(self):
        # The per_intent breakdown describes the same
        # records as the quoted totals: counts covering
        # fewer records than the total claims, counts
        # that leave the overall correct unreachable, or
        # a stored accuracy contradicting its own counts
        # state a run nobody ran.
        for bad in (
            {
                "total": 100,
                "correct": 100,
                "accuracy": 1.0,
                "per_intent": {"chat": {"support": 10, "correct": 5}},
            },
            {
                "total": 20,
                "correct": 19,
                "per_intent": {
                    "chat": {"support": 10, "correct": 5},
                    "coder": {"accuracy": 0.5},
                },
            },
            {
                "per_intent": {
                    "chat": {"support": 10, "correct": 5, "accuracy": 0.9}
                }
            },
            {"per_intent": {"chat": {"support": 10}}},
        ):
            with self.assertRaises(ValueError):
                compact_report(bad)
        partial = compact_report(
            {
                "total": 20,
                "correct": 15,
                "accuracy": 0.75,
                "per_intent": {
                    "chat": {"support": 10, "correct": 10},
                    "coder": {"accuracy": 0.5},
                },
            }
        )
        self.assertEqual(partial["accuracy"], 0.75)

    def test_compact_report_bounds_partial_per_intent_counts(self):
        # Counted intents describe a subset of the
        # evaluated records, so their sums fit inside
        # the quoted totals even when only some intents
        # carry counts or only one total is stated:
        # counted support past the evaluated count, or
        # counted correct past the quoted correct,
        # states counts no run produced.
        for bad in (
            {
                "correct": 1,
                "per_intent": {
                    "chat": {"support": 5, "correct": 5},
                    "coder": {"accuracy": 0.5},
                },
            },
            {
                "total": 3,
                "per_intent": {
                    "chat": {"support": 5, "correct": 5},
                    "coder": {"accuracy": 0.5},
                },
            },
            {
                "case_count": 3,
                "per_intent": {
                    "chat": {"support": 5, "correct": 1},
                    "coder": {"accuracy": 0.5},
                },
            },
            {
                "total": 0,
                "per_intent": {"chat": {"support": 5, "correct": 1}},
            },
        ):
            with self.assertRaises(ValueError):
                compact_report(bad)
        bounded = compact_report(
            {
                "total": 20,
                "per_intent": {
                    "chat": {"support": 10, "correct": 10},
                    "coder": {"accuracy": 0.5},
                },
            }
        )
        self.assertEqual(bounded["total"], 20)

    def test_compact_report_reconciles_weakest_route_with_by_route(self):
        # The quoted weakest route ranks the report's
        # route counts: a route the counts rank second,
        # or counts that do not add up to the quoted
        # total, states a weakest result its own counts
        # deny. Tied counts rank the first route name,
        # as the mistake summary ranks them.
        for bad in (
            {"total": 4, "by_route": {"chat": 3, "coder": 1}, "weakest_route": "coder"},
            {"total": 5, "by_route": {"chat": 3, "coder": 1}, "weakest_route": "chat"},
            {"by_route": {"coder": 2, "chat": 2}, "weakest_route": "coder"},
        ):
            with self.assertRaises(ValueError):
                compact_report(bad)
        routed = compact_report(
            {"total": 4, "by_route": {"chat": 3, "coder": 1}, "weakest_route": "chat"}
        )
        self.assertEqual(routed["weakest"], "chat")


class DedupTests(unittest.TestCase):
    def test_dedupe_cases_removes_exact_and_near_duplicates(self):
        cases = [
            EvalCase("a", "Explain TLS encryption", ["encryption"], "chat"),
            EvalCase("b", "Explain TLS encryption", ["encryption"], "chat"),
            EvalCase("c", "Explain TLS encryption please", ["encryption"], "chat"),
            EvalCase("d", "Reset password", ["reset"], "support"),
        ]
        kept, report = dedupe_cases(cases, near_threshold=0.6)
        self.assertEqual([case.case_id for case in kept], ["a", "d"])
        self.assertEqual(report["removed"], 2)
        self.assertEqual(report["duplicates"][0]["kind"], "exact")
        # A reused id on different content names two
        # cases at once, as the loader rejects: dedupe
        # fails loudly instead of corrupting its report.
        with self.assertRaisesRegex(ValueError, "duplicate case id"):
            dedupe_cases(
                [
                    EvalCase("a", "Explain TLS encryption", ["encryption"], "chat"),
                    EvalCase("A", "Reset password", ["reset"], "support"),
                ]
            )
        # A direct caller bypassing the loader gets the
        # loader's verdicts on malformed cases instead of
        # a fingerprint under an empty name.
        with self.assertRaisesRegex(ValueError, "case id must be a non-empty string"):
            dedupe_cases([EvalCase(" ", "Explain TLS", ["encryption"], "chat")])
        with self.assertRaisesRegex(ValueError, "prompt must be a non-empty string"):
            dedupe_cases([EvalCase("a", " ", ["encryption"], "chat")])
        with self.assertRaisesRegex(ValueError, "expected phrases must be a"):
            dedupe_cases([EvalCase("a", "Explain TLS", [], "chat")])
        with self.assertRaisesRegex(ValueError, "intent must be a non-empty string"):
            dedupe_cases([EvalCase("a", "Explain TLS", ["encryption"], " ")])

    def test_dedupe_cases_keeps_word_order_and_phrase_terms_distinct(self):
        # Word order carries meaning: reversed prompts are not
        # exact duplicates, and multi-word expectations match
        # by their terms for near-duplicate detection.
        cases = [
            EvalCase("a", "dog bites man", ["bites"], "chat"),
            EvalCase("b", "man bites dog", ["bites"], "chat"),
            EvalCase("c", "how many days in a year", ["365 days"], "chat"),
            EvalCase("d", "how many days in a year please", ["365 days"], "chat"),
        ]
        kept, report = dedupe_cases(cases, near_threshold=0.8)
        kept_ids = [case.case_id for case in kept]
        # Reversed word order is a near duplicate (same token
        # set), never an exact one; the phrase-terms pair is
        # likewise caught as near.
        self.assertEqual(kept_ids, ["a", "c"])
        self.assertEqual(
            [dup["kind"] for dup in report["duplicates"]], ["near", "near"]
        )

    def test_load_dataset_reads_intent_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "id": "x",
                        "prompt": "p",
                        "expected_contains": ["ok"],
                        "expected_intent": "support",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(load_dataset(path)[0].intent, "support")

    def test_evaluate_dedupes_and_reports_accuracy(self):
        class Client:
            model = "fake"

            def complete(self, prompt):
                return "encryption authentication"

        cases = [
            EvalCase("a", "Explain TLS", ["encryption", "authentication"], "chat"),
            EvalCase("b", "Explain TLS", ["encryption", "authentication"], "chat"),
        ]
        report = evaluate(cases, Client())
        self.assertEqual(report["case_count"], 1)
        self.assertEqual(report["dedup"]["removed"], 1)
        self.assertEqual(report["accuracy"]["accuracy"], 1.0)
        self.assertEqual(report["compact"]["duplicates_removed"], 1)

    def test_dedupe_mistakes_and_preference_pairs(self):
        mistakes = [
            {"prompt": "Explain TLS", "rejected": "bad", "corrected": "encryption authentication", "route": "chat"},
            {"prompt": "Explain TLS", "rejected": "bad", "corrected": "encryption authentication", "route": "chat"},
            {"prompt": "Reset password", "rejected": "bad", "corrected": "reset link", "route": "support"},
        ]
        kept, report = dedupe_mistakes(mistakes)
        self.assertEqual(len(kept), 2)
        self.assertEqual(report["removed"], 1)
        self.assertEqual(len(build_preference_pairs(mistakes)), 2)
        self.assertEqual(summarize_mistakes(mistakes)["duplicates_removed"], 1)


    def test_dedupe_mistakes_keeps_word_order_and_padded_routes(self):
        # Word order and route padding (30 Nov 2026
        # cycle): prompts that only reorder words are
        # different mistakes, while a padded route name
        # still matches its bare form for near dedupe.
        mistakes = [
            {"prompt": "dog bites man", "rejected": "bad", "corrected": "the dog bit the man", "route": "chat"},
            {"prompt": "man bites dog", "rejected": "bad", "corrected": "the man bit the dog", "route": "chat"},
        ]
        kept, report = dedupe_mistakes(mistakes)
        self.assertEqual(len(kept), 2)
        padded = [
            {"prompt": "Explain TLS handshake steps", "rejected": "bad", "corrected": "encryption authentication handshake", "route": " chat "},
            {"prompt": "Explain TLS handshake steps", "rejected": "bad", "corrected": "encryption authentication handshake steps", "route": "chat"},
        ]
        kept, report = dedupe_mistakes(padded)
        self.assertEqual(len(kept), 1)


class MistakeRegressionTests(unittest.TestCase):
    def test_regression_cases_and_check(self):
        mistakes = [
            {
                "prompt": "Explain TLS",
                "rejected": "TLS is a file format",
                "corrected": "TLS provides encryption and authentication",
                "route": "chat",
            }
        ]
        cases = mistake_regression_cases(mistakes)
        self.assertEqual(cases[0].intent, "chat")
        self.assertIn("encryption", [term.casefold() for term in cases[0].expected_contains])
        good = check_mistake_regressions(mistakes, lambda prompt: "TLS provides encryption and authentication")
        bad = check_mistake_regressions(mistakes, lambda prompt: "TLS is a file format")
        self.assertEqual(good["accuracy"], 1.0)
        self.assertEqual(bad["accuracy"], 0.0)

    def test_regression_case_key_terms_cover_non_latin_text(self):
        # Key terms key the regression case to the
        # corrected output: tokenizing only a-z drops
        # every word of a non-Latin correction, so the
        # case falls back to demanding the whole
        # corrected text verbatim and a correct answer
        # in other words scores zero.
        mistakes = [
            {
                "prompt": "मदद चाहिए",
                "rejected": "नहीं पता",
                "corrected": "कृपया अपना खाता विवरण साझा करें",
                "route": "support",
            }
        ]
        cases = mistake_regression_cases(mistakes)
        terms = cases[0].expected_contains
        self.assertGreaterEqual(len(terms), 3)
        self.assertTrue(all(" " not in term for term in terms))
        self.assertNotIn(mistakes[0]["corrected"], terms)
        reordered = check_mistake_regressions(
            mistakes, lambda prompt: "खाता विवरण साझा करें, कृपया अपना"
        )
        self.assertEqual(reordered["accuracy"], 1.0)

    def test_regression_decides_on_raw_accuracy(self):
        # 22501/25000 = 0.90004 reports as 0.9; against a
        # 0.9001 baseline the raw drop is 0.00006, inside
        # a 0.0001 tolerance, so no regression is raised
        # even though the rounded drop would exceed it.
        records = (
            [{"expected_intent": "chat", "predicted_intent": "chat"}] * 22501
            + [{"expected_intent": "chat", "predicted_intent": "support"}] * 2499
        )
        report = accuracy_report(
            records, baseline={"chat": 0.9001}, tolerance=0.0001
        )
        self.assertEqual(report["per_intent"]["chat"]["accuracy"], 0.9)
        self.assertEqual(report["regressions"], [])
        self.assertFalse(report["promotion_blocked"])

    def test_regression_drop_decides_on_raw_drop(self):
        # 22501/25000 = 0.90004; against a 0.900189
        # baseline the raw drop is 0.000149, past a
        # 0.0001 tolerance, but it rounds to 0.0001:
        # deciding on the rounded drop would wave the
        # regression through.
        records = (
            [{"expected_intent": "chat", "predicted_intent": "chat"}] * 22501
            + [{"expected_intent": "chat", "predicted_intent": "support"}] * 2499
        )
        report = accuracy_report(
            records, baseline={"chat": 0.900189}, tolerance=0.0001
        )
        self.assertEqual([r["intent"] for r in report["regressions"]], ["chat"])
        self.assertTrue(report["promotion_blocked"])

    def test_promotion_gate_decides_on_raw_delta(self):
        # A raw drop of 0.000149 rounds to 0.0001 and
        # would pass a 0.0001 tolerance it exceeds; the
        # gate must decide on the raw delta.
        baseline = {"accuracy": 0.900189}
        candidate = {"accuracy": 0.90004}
        gate = promotion_gate(baseline, candidate, True, tolerance=0.0001)
        self.assertFalse(gate["accepted"])
        self.assertEqual(gate["delta"], -0.0001)

    def test_promotion_gate_recomputes_raw_per_intent_accuracy(self):
        # Per-intent accuracy fields are rounded: the
        # rounded drop here is 0.0001, inside tolerance,
        # but the raw drop from the counts is 0.00013
        # and must block promotion.
        baseline = {
            "accuracy": 0.9,
            "per_intent": {
                "chat": {"support": 100000, "correct": 90014, "accuracy": 0.9001}
            },
        }
        candidate = {
            "accuracy": 0.9,
            "per_intent": {
                "chat": {"support": 100000, "correct": 90001, "accuracy": 0.9}
            },
            "regressions": [],
        }
        gate = promotion_gate(baseline, candidate, True, tolerance=0.0001)
        self.assertFalse(gate["accepted"])
        self.assertEqual([r["intent"] for r in gate["regressions"]], ["chat"])

    def test_promotion_gate_recomputes_raw_overall_accuracy(self):
        # Overall accuracy fields are rounded: both
        # reports read 0.9522, but the candidate's raw
        # accuracy from its counts dropped, and the gate
        # must decide on the raw delta.
        baseline = {"accuracy": 0.9522, "total": 100000, "correct": 95224}
        candidate = {"accuracy": 0.9522, "total": 100000, "correct": 95216}
        gate = promotion_gate(baseline, candidate, True)
        self.assertFalse(gate["accepted"])
        self.assertEqual(gate["reason"], "Rejected: overall accuracy dropped.")
        with self.assertRaises(ValueError):
            promotion_gate(
                {"accuracy": 0.9, "total": 10, "correct": 11},
                {"accuracy": 0.9},
                True,
            )

    def test_gate_and_regressions_decide_on_exact_fractions(self):
        # Regression and gate decisions must use the
        # exact stored values, not float subtraction:
        # 30000000000000001/100000000000000000 is
        # 0.30000000000000001, so the drop to 0.2 is
        # 0.10000000000000001, past an exact 0.1
        # tolerance, while float subtraction reads the
        # baseline as 0.3 and the drop as under 0.1.
        from decimal import Decimal
        from fractions import Fraction

        records = (
            [{"expected_intent": "chat", "predicted_intent": "chat"}] * 2
            + [{"expected_intent": "chat", "predicted_intent": "support"}] * 8
        )
        report = accuracy_report(
            records,
            baseline={
                "per_intent": {
                    "chat": {
                        "support": 100000000000000000,
                        "correct": 30000000000000001,
                    }
                }
            },
            tolerance=Decimal("0.1"),
        )
        self.assertEqual([r["intent"] for r in report["regressions"]], ["chat"])
        self.assertTrue(report["promotion_blocked"])
        gate = promotion_gate(
            {"total": 100000000000000000, "correct": 30000000000000001},
            {"total": 10, "correct": 2},
            True,
            tolerance=Decimal("0.1"),
        )
        self.assertFalse(gate["accepted"])
        self.assertEqual(gate["reason"], "Rejected: overall accuracy dropped.")
        # A Fraction score of exactly 1/3 is under a
        # Decimal threshold of 0.33333333333333334 even
        # though both convert to the same float.
        scored = accuracy_report(
            [{"expected_intent": "chat", "score": Fraction(1, 3)}],
            pass_threshold=Decimal("0.33333333333333334"),
        )
        self.assertEqual(scored["accuracy"], 0.0)

    def test_promotion_gate_rejects_per_intent_counts_contradicting_overall(self):
        # The gate reads overall accuracy from the report
        # counts and per-intent regressions from the
        # per_intent counts: a candidate claiming 100 of
        # 100 overall while its per_intent counts cover
        # only 20 records must fail loudly instead of
        # being accepted on unreconciled counts.
        baseline = {
            "total": 100,
            "correct": 90,
            "accuracy": 0.9,
            "per_intent": {
                "chat": {"support": 50, "correct": 45, "accuracy": 0.9},
                "coder": {"support": 50, "correct": 45, "accuracy": 0.9},
            },
        }
        candidate = {
            "total": 100,
            "correct": 100,
            "accuracy": 1.0,
            "per_intent": {
                "chat": {"support": 10, "correct": 10, "accuracy": 1.0},
                "coder": {"support": 10, "correct": 10, "accuracy": 1.0},
            },
        }
        with self.assertRaises(ValueError):
            promotion_gate(baseline, candidate, True)
        # The same contradiction on the baseline side is
        # malformed too, and counted intents that exceed
        # the overall counts fail even beside an
        # accuracy-only intent.
        with self.assertRaises(ValueError):
            promotion_gate(candidate, baseline, True)
        partial = {
            "total": 15,
            "correct": 15,
            "accuracy": 1.0,
            "per_intent": {
                "chat": {"support": 20, "correct": 20, "accuracy": 1.0},
                "coder": {"accuracy": 1.0},
            },
        }
        with self.assertRaises(ValueError):
            promotion_gate(
                {"total": 20, "correct": 20, "accuracy": 1.0,
                 "per_intent": {"chat": {"support": 20, "correct": 20}}},
                partial,
                True,
            )
        # Reports whose counts reconcile still decide
        # normally, including reports built by
        # accuracy_report itself.
        records = (
            [{"expected_intent": "chat", "predicted_intent": "chat"}] * 9
            + [{"expected_intent": "chat", "predicted_intent": "support"}]
        )
        gate = promotion_gate(
            accuracy_report(records), accuracy_report(records), tests_passed=True
        )
        self.assertTrue(gate["accepted"])

    def test_promotion_gate_rejects_accuracy_only_counts_contradicting_accuracy(self):
        # A report with no overall counts is decided on
        # its stored accuracy, so per_intent counts that
        # cover every intent must still reconcile with
        # that accuracy: a candidate claiming 1.0 while
        # its own counts say 5 of 10 must fail loudly
        # instead of being accepted on the stored number.
        baseline = {"accuracy": 0.4}
        candidate = {
            "accuracy": 1.0,
            "per_intent": {
                "chat": {"support": 10, "correct": 5, "accuracy": 0.5}
            },
        }
        with self.assertRaises(ValueError):
            promotion_gate(baseline, candidate, True)
        # Counts that reconcile with the stored accuracy
        # (beyond four-decimal rounding) still decide
        # normally.
        reconciled = {
            "accuracy": 0.5,
            "per_intent": {
                "chat": {"support": 10, "correct": 5, "accuracy": 0.5}
            },
        }
        gate = promotion_gate(baseline, reconciled, True)
        self.assertTrue(gate["accepted"])

    def test_promotion_gate_rejects_anonymous_regression_entries(self):
        # A supplied regression entry with no usable
        # intent cannot be inspected or matched against
        # the recomputation: it must fail loudly instead
        # of blocking promotion anonymously.
        with self.assertRaises(ValueError):
            promotion_gate(
                {"accuracy": 0.9},
                {"accuracy": 0.9, "regressions": [{"drop": 0.1}]},
                True,
            )

    def test_promotion_gate_rejects_malformed_regressions(self):
        # A regressions field that is not a list of
        # objects is a broken report: it must fail
        # loudly instead of blocking or passing
        # promotion on an uninspectable value.
        with self.assertRaises(ValueError):
            promotion_gate(
                {"accuracy": 0.9},
                {"accuracy": 0.9, "regressions": "chat"},
                True,
            )

    def test_weakest_ranking_and_gate_recompute_regressions(self):
        # Weakest ranking uses raw accuracy: both
        # intents report 0.9, but support is raw-weaker
        # and must rank first despite lower support.
        records = (
            [{"expected_intent": "chat", "predicted_intent": "chat"}] * 90004
            + [{"expected_intent": "chat", "predicted_intent": "support"}] * 9996
            + [{"expected_intent": "support", "predicted_intent": "support"}] * 90001
            + [{"expected_intent": "support", "predicted_intent": "chat"}] * 9999
        )
        report = accuracy_report(records)
        self.assertEqual(report["per_intent"]["chat"]["accuracy"], 0.9)
        self.assertEqual(report["per_intent"]["support"]["accuracy"], 0.9)
        self.assertEqual(report["weakest_intents"][0], "support")
        # A supplied empty regressions list must not
        # wave a real per-intent drop through the gate.
        baseline = {
            "accuracy": 0.95,
            "per_intent": {"chat": {"accuracy": 0.95}},
        }
        candidate = {
            "accuracy": 0.95,
            "per_intent": {"chat": {"accuracy": 0.9}},
            "regressions": [],
        }
        gate = promotion_gate(baseline, candidate, True)
        self.assertFalse(gate["accepted"])
        self.assertEqual([r["intent"] for r in gate["regressions"]], ["chat"])

    def test_experiment_gate_accepts_accuracy_hold(self):
        self.assertTrue(experiment_gate(0.75, 0.75, True)["accepted"])
        self.assertFalse(experiment_gate(0.75, 0.74, True)["accepted"])


class AccuracyCliTests(unittest.TestCase):
    def test_cli_accuracy_writes_compact_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = root / "records.jsonl"
            records.write_text(
                "\n".join(
                    [
                        json.dumps({"expected_intent": "chat", "predicted_intent": "chat"}),
                        json.dumps({"expected_intent": "support", "predicted_intent": "chat"}),
                    ]
                ),
                encoding="utf-8",
            )
            output = root / "accuracy.json"
            self.assertEqual(cli.main(["accuracy", "--records", str(records), "--output", str(output)]), 0)
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["accuracy"], 0.5)
            self.assertEqual(payload["compact"]["weakest"], ["support", "chat"])

    def test_baseline_intent_names_are_normalised_and_checked(self):
        # A baseline intent padded with whitespace must
        # still match the candidate intent, or its
        # regression hides behind the mismatched name;
        # empty and duplicated names fail loudly.
        report = accuracy_report(
            [{"expected_intent": "chat", "predicted_intent": "support"}],
            baseline={" chat ": 1.0},
        )
        self.assertEqual([entry["intent"] for entry in report["regressions"]], ["chat"])
        with self.assertRaises(ValueError):
            accuracy_report(
                [{"expected_intent": "chat", "predicted_intent": "chat"}],
                baseline={"chat": 1.0, " chat": 0.5},
            )
        with self.assertRaises(ValueError):
            accuracy_report(
                [{"expected_intent": "chat", "predicted_intent": "chat"}],
                baseline={"  ": 1.0},
            )

    def test_invisible_characters_in_intent_names_rejected(self):
        # An intent name is matched across records and
        # reports, so a zero-width character splits one
        # intent into two groups nobody can tell apart:
        # record labels, baseline names and regression
        # entries all reject it, while clean names
        # score as before.
        with self.assertRaisesRegex(ValueError, "invisible"):
            accuracy_report(
                [{"expected_intent": "ch\u200bat", "predicted_intent": "chat"}]
            )
        with self.assertRaisesRegex(ValueError, "invisible"):
            accuracy_report(
                [{"expected_intent": "chat", "predicted_intent": "chat"}],
                baseline={"ch\u200bat": 1.0},
            )
        with self.assertRaisesRegex(ValueError, "invisible"):
            promotion_gate(
                {"accuracy": 0.9},
                {
                    "accuracy": 0.95,
                    "regressions": [{"intent": "ch\u200bat", "drop": 0.1}],
                },
                tests_passed=True,
            )
        with self.assertRaisesRegex(ValueError, "invisible"):
            dedupe_cases(
                [
                    EvalCase(
                        case_id="a",
                        prompt="hi",
                        expected_contains=["x"],
                        intent="ch\u200bat",
                    )
                ]
            )
        report = accuracy_report(
            [{"expected_intent": "chat", "predicted_intent": "chat"}]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_fullwidth_characters_in_intent_names_rejected(self):
        # An intent name is matched across records and
        # reports, so a fullwidth letter splits one
        # intent into two groups nobody can tell apart:
        # record labels, baseline names, regression
        # entries, confusion pairs and quoted summaries
        # all reject it, while clean names score as
        # before.
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            accuracy_report(
                [{"expected_intent": "ch\uff41t", "predicted_intent": "chat"}]
            )
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            accuracy_report(
                [{"expected_intent": "chat", "predicted_intent": "ch\uff41t"}]
            )
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            accuracy_report(
                [{"expected_intent": "chat", "predicted_intent": "chat"}],
                baseline={"ch\uff41t": 1.0},
            )
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            accuracy_report(
                [{"expected_intent": "chat", "predicted_intent": "chat"}],
                baseline={"per_intent": {"ch\uff41t": {"support": 1, "correct": 1}}},
            )
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            promotion_gate(
                {"accuracy": 0.9},
                {
                    "accuracy": 0.95,
                    "regressions": [{"intent": "ch\uff41t", "drop": 0.1}],
                },
                tests_passed=True,
            )
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            compact_report({"per_intent": {"ch\uff41t": 0.5}})
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            compact_report({"weakest_intents": ["ch\uff41t"]})
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            compact_report({"weakest_route": "ch\uff41t"})
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            compact_report(
                {
                    "weakest_route": "chat",
                    "by_route": {"chat": 1, "ch\uff41t": 1},
                    "total": 2,
                }
            )
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            compact_report(
                {
                    "confusion_pairs": [
                        {"expected": "ch\uff41t", "predicted": "chat", "count": 1}
                    ],
                    "total": 1,
                    "correct": 0,
                }
            )
        report = accuracy_report(
            [{"expected_intent": "chat", "predicted_intent": "chat"}]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_new_compatibility_and_lookalike_intent_names_rejected(self):
        # A Roman numeral, superscript or subscript,
        # ordinal indicator, ligature, letterlike symbol,
        # squared letter, small capital, IPA extension,
        # spacing modifier or Latin Extended letter in an
        # intent name reads as the plain spelling in
        # listings yet names an intent no recomputation
        # can match, so record labels, baseline names,
        # regression entries, confusion pairs and quoted
        # summaries all reject it, while clean names
        # score as before.
        for bad_char, family in (
            ("\u2163", "Roman numeral"),
            ("\u00b2", "superscript or subscript"),
            ("\u00aa", "ordinal indicator"),
            ("\ufb01", "ligature"),
            ("\u2116", "letterlike symbol"),
            ("\U0001f130", "squared"),
            ("\u1d00", "small capital"),
            ("\u0259", "IPA extension"),
            ("\u02b0", "spacing modifier"),
            ("\u0101", "Latin Extended-A"),
            ("\u1e01", "Latin Extended Additional"),
        ):
            bad = "ch" + bad_char + "t"
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": bad, "predicted_intent": "chat"}]
                )
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": "chat"}],
                    baseline={bad: 1.0},
                )
            with self.assertRaisesRegex(ValueError, family):
                promotion_gate(
                    {"accuracy": 0.9},
                    {
                        "accuracy": 0.95,
                        "regressions": [{"intent": bad, "drop": 0.1}],
                    },
                    tests_passed=True,
                )
            with self.assertRaisesRegex(ValueError, family):
                compact_report(
                    {
                        "confusion_pairs": [
                            {"expected": bad, "predicted": "chat", "count": 1}
                        ],
                        "total": 1,
                        "correct": 0,
                    }
                )
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"weakest_intents": [bad]})
        report = accuracy_report(
            [{"expected_intent": "chat", "predicted_intent": "chat"}]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_underscore_quote_and_asterisk_impostor_intent_names_rejected(self):
        # A non-ASCII underscore, typographic quote
        # or asterisk-shaped symbol in an intent name
        # reads as the separator, quote or wildcard
        # character in listings yet names an intent no
        # recomputation can match, so record labels,
        # baseline names, regression entries,
        # confusion pairs and quoted summaries all
        # reject it, while clean names score as before.
        # The modifier-letter apostrophes fail with
        # the quote reason, not the spacing-modifier
        # one. A plain ASCII underscore or apostrophe
        # stays valid.
        for bad_char, family in (
            ("\uff3f", "underscore"),
            ("\u203f", "underscore"),
            ("\u2040", "underscore"),
            ("\ufe4f", "underscore"),
            ("\u2017", "underscore"),
            ("\u2019", "quote"),
            ("\u201c", "quote"),
            ("\u201d", "quote"),
            ("\u02b9", "quote"),
            ("\u02ba", "quote"),
            ("\u02bb", "quote"),
            ("\u02bc", "quote"),
            ("\u201a", "quote"),
            ("\u201e", "quote"),
            ("\uff02", "quote"),
            ("\uff07", "quote"),
            ("\u2032", "quote"),
            ("\u2033", "quote"),
            ("\u204e", "asterisk"),
            ("\u00ab", "quote"),
            ("\u00bb", "quote"),
            ("\u05f3", "quote"),
            ("\u05f4", "quote"),
            ("\u201b", "quote"),
            ("\u201f", "quote"),
            ("\u275b", "quote"),
            ("\u275c", "quote"),
            ("\u275d", "quote"),
            ("\u275e", "quote"),
            ("\u275f", "quote"),
            ("\u2760", "quote"),
            ("\u2e42", "quote"),
            ("\u301d", "quote"),
            ("\u301e", "quote"),
            ("\u301f", "quote"),
            ("\u2217", "asterisk"),
            ("\u2731", "asterisk"),
            ("\uff0a", "asterisk"),
            ("\uff08", "parenthesis"),
            ("\uff09", "parenthesis"),
            ("\uff5f", "parenthesis"),
            ("\uff60", "parenthesis"),
            ("\u2768", "parenthesis"),
            ("\u2769", "parenthesis"),
            ("\u27ee", "parenthesis"),
            ("\u27ef", "parenthesis"),
            ("\u2985", "parenthesis"),
            ("\u2986", "parenthesis"),
            ("\u2e28", "parenthesis"),
            ("\u2e29", "parenthesis"),
            ("\uff3b", "bracket"),
            ("\uff3d", "bracket"),
            ("\u3010", "bracket"),
            ("\u3011", "bracket"),
            ("\u3014", "bracket"),
            ("\u3015", "bracket"),
            ("\u3016", "bracket"),
            ("\u3017", "bracket"),
            ("\u301a", "bracket"),
            ("\u301b", "bracket"),
            ("\u27e6", "bracket"),
            ("\u27e7", "bracket"),
            ("\u298b", "bracket"),
            ("\u298c", "bracket"),
            ("\u2772", "bracket"),
            ("\u2773", "bracket"),
            ("\u2e26", "bracket"),
            ("\u2e27", "bracket"),
            ("\uff5b", "brace"),
            ("\uff5d", "brace"),
            ("\u2983", "brace"),
            ("\u2984", "brace"),
            ("\u2774", "brace"),
            ("\u2775", "brace"),
            ("\u3008", "angle"),
            ("\u3009", "angle"),
            ("\u300a", "angle"),
            ("\u300b", "angle"),
            ("\u27e8", "angle"),
            ("\u27e9", "angle"),
            ("\u29fc", "angle"),
            ("\u29fd", "angle"),
            ("\u2039", "angle"),
            ("\u203a", "angle"),
            ("\u02c2", "angle"),
            ("\u02c3", "angle"),
            ("\u276e", "angle"),
            ("\u276f", "angle"),
        ):
            bad = "ch" + bad_char + "t"
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": bad, "predicted_intent": "chat"}]
                )
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": "chat"}],
                    baseline={bad: 1.0},
                )
            with self.assertRaisesRegex(ValueError, family):
                promotion_gate(
                    {"accuracy": 0.9},
                    {
                        "accuracy": 0.95,
                        "regressions": [{"intent": bad, "drop": 0.1}],
                    },
                    tests_passed=True,
                )
            with self.assertRaisesRegex(ValueError, family):
                compact_report(
                    {
                        "confusion_pairs": [
                            {"expected": bad, "predicted": "chat", "count": 1}
                        ],
                        "total": 1,
                        "correct": 0,
                    }
                )
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"weakest_intents": [bad]})
        report = accuracy_report(
            [
                {"expected_intent": "hacker_help", "predicted_intent": "hacker_help"},
                {"expected_intent": "don't", "predicted_intent": "don't"},
            ]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_pipe_tilde_caret_hash_ampersand_question_exclamation_plus_cross_division_grave_impostor_intent_names_rejected(self):
        # A pipe-, tilde-, caret-, hash-, ampersand-,
        # question-, exclamation-, plus-, cross-,
        # division- or grave-shaped character in an intent
        # name reads as the separator or marker in listings
        # yet names an intent no recomputation can match, so
        # record labels, baseline names, regression entries,
        # confusion pairs and quoted summaries all reject it,
        # while clean names score as before. The dental click
        # and modifier-letter vertical lines fail with the pipe
        # reason, not the Latin Extended-B or spacing-modifier
        # one, and the turned ampersand with the ampersand
        # reason, not the letterlike-symbol one. A plain ASCII
        # pipe or ampersand stays valid in a label.
        for bad_char, family in (
            ("\uff5c", "pipe"),
            ("\u2223", "pipe"),
            ("\u2016", "pipe"),
            ("\u2758", "pipe"),
            ("\u23b8", "pipe"),
            ("\u01c0", "pipe"),
            ("\u02c8", "pipe"),
            ("\u02cc", "pipe"),
            ("\uff5e", "tilde"),
            ("\u223c", "tilde"),
            ("\u223d", "tilde"),
            ("\ufe4b", "tilde"),
            ("\u0303", "tilde"),
            ("\uff3e", "caret"),
            ("\u2038", "caret"),
            ("\u2303", "caret"),
            ("\uff03", "hash"),
            ("\u266f", "hash"),
            ("\u2317", "hash"),
            ("\uff06", "ampersand"),
            ("\u204a", "ampersand"),
            ("\u214b", "ampersand"),
            ("\uff1f", "question"),
            ("\u00bf", "question"),
            ("\u2047", "question"),
            ("\u2048", "question"),
            ("\u203d", "question"),
            ("\uff01", "exclamation"),
            ("\u00a1", "exclamation"),
            ("\u203c", "exclamation"),
            ("\u2049", "exclamation"),
            ("\uff0b", "plus"),
            ("\u229e", "plus"),
            ("\u2795", "plus"),
            ("\u271a", "plus"),
            ("\u271b", "plus"),
            ("\u00d7", "cross"),
            ("\u2715", "cross"),
            ("\u2716", "cross"),
            ("\u2717", "cross"),
            ("\u2718", "cross"),
            ("\u2a2f", "cross"),
            ("\u271c", "cross"),
            ("\u2629", "cross"),
            ("\u00f7", "division"),
            ("\u27cc", "division"),
            ("\uff40", "grave"),
            ("\u2035", "grave"),
        ):
            bad = "ch" + bad_char + "t"
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": bad, "predicted_intent": "chat"}]
                )
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": "chat"}],
                    baseline={bad: 1.0},
                )
            with self.assertRaisesRegex(ValueError, family):
                promotion_gate(
                    {"accuracy": 0.9},
                    {
                        "accuracy": 0.95,
                        "regressions": [{"intent": bad, "drop": 0.1}],
                    },
                    tests_passed=True,
                )
            with self.assertRaisesRegex(ValueError, family):
                compact_report(
                    {
                        "confusion_pairs": [
                            {"expected": bad, "predicted": "chat", "count": 1}
                        ],
                        "total": 1,
                        "correct": 0,
                    }
                )
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"per_intent": {bad: 0.5}})
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"weakest_intents": [bad]})
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"weakest_route": bad})
            with self.assertRaisesRegex(ValueError, family):
                compact_report(
                    {
                        "weakest_route": "chat",
                        "by_route": {"chat": 1, bad: 1},
                        "total": 2,
                    }
                )
        report = accuracy_report(
            [
                {"expected_intent": "chat|support", "predicted_intent": "chat|support"},
                {"expected_intent": "hacker&help", "predicted_intent": "hacker&help"},
            ]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_compatibility_folding_characters_in_intent_names_rejected(self):
        # An intent name is matched across records and
        # reports, so a compatibility-folding form
        # splits one intent into two groups nobody can
        # tell apart: record labels, baseline names,
        # regression entries, confusion pairs and
        # quoted summaries all reject it, while clean
        # names score as before.
        for bad_char, family in (
            ("\uff71", "halfwidth Katakana"),
            ("\ufe50", "small form variant"),
            ("\u2e80", "CJK radical supplement"),
            ("\u2f00", "Kangxi radical"),
            ("\u2460", "enclosed"),
            ("\U0001d400", "mathematical"),
        ):
            bad_intent = "ch" + bad_char + "t"
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": bad_intent, "predicted_intent": "chat"}]
                )
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": "chat"}],
                    baseline={bad_intent: 1.0},
                )
            with self.assertRaisesRegex(ValueError, family):
                promotion_gate(
                    {"accuracy": 0.9},
                    {
                        "accuracy": 0.95,
                        "regressions": [{"intent": bad_intent, "drop": 0.1}],
                    },
                    tests_passed=True,
                )
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"per_intent": {bad_intent: 0.5}})
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"weakest_intents": [bad_intent]})
            with self.assertRaisesRegex(ValueError, family):
                compact_report(
                    {
                        "confusion_pairs": [
                            {"expected": bad_intent, "predicted": "chat", "count": 1}
                        ],
                        "total": 1,
                        "correct": 0,
                    }
                )
        report = accuracy_report(
            [{"expected_intent": "chat", "predicted_intent": "chat"}]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_enclosed_cjk_squared_latin_and_vertical_forms_in_intent_names_rejected(self):
        # An enclosed CJK form, squared Latin
        # abbreviation or vertical presentation form
        # splits one intent into two groups nobody can
        # tell apart: record labels and quoted
        # summaries reject each, the vertical colon
        # still fails as a colon, and clean names
        # score as before.
        for bad_char, family in (
            ("\u3251", "enclosed CJK"),
            ("\u3371", "squared Latin abbreviation"),
            ("\ufe10", "vertical presentation form"),
            ("\ufe13", "colon"),
        ):
            bad_intent = "ch" + bad_char + "t"
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": bad_intent, "predicted_intent": "chat"}]
                )
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"per_intent": {bad_intent: 0.5}})
        report = accuracy_report(
            [{"expected_intent": "chat", "predicted_intent": "chat"}]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_enclosed_supplement_segmented_cjk_vertical_and_ellipsis_in_intent_names_rejected(self):
        # An enclosed supplement digit, segmented
        # digit, CJK vertical form or ellipsis
        # splits one intent into two groups nobody
        # can tell apart: record labels and quoted
        # summaries reject each, the wavy low line
        # still fails as an underscore, and clean
        # names score as before.
        for bad_char, family in (
            ("\U0001f100", "enclosed supplement digit"),
            ("\U0001f10b", "enclosed supplement zero"),
            ("\U0001f110", "parenthesized Latin"),
            ("\U0001fbf0", "segmented digit"),
            ("\ufe30", "CJK vertical form"),
            ("\ufe35", "CJK vertical form"),
            ("\ufe4f", "underscore"),
            ("\u2025", "ellipsis"),
            ("\u2026", "ellipsis"),
        ):
            bad_intent = "ch" + bad_char + "t"
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": bad_intent, "predicted_intent": "chat"}]
                )
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"per_intent": {bad_intent: 0.5}})
        report = accuracy_report(
            [{"expected_intent": "chat", "predicted_intent": "chat"}]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_fullwidth_angle_operator_equals_and_rupee_in_intent_names_rejected(self):
        # A fullwidth angle bracket, a
        # double-colon-equal or three
        # consecutive equals sign, or the
        # rupee sign folds to the plain ASCII
        # spelling yet splits one intent into
        # two groups nobody can tell apart:
        # record labels and quoted summaries
        # reject each, and plain ASCII scores
        # as before.
        for bad_char, family in (
            ("\uff1c", "angle"),
            ("\uff1e", "angle"),
            ("\u2a74", "equals"),
            ("\u2a76", "equals"),
            ("\u20a8", "currency"),
        ):
            bad_intent = "ch" + bad_char + "t"
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": bad_intent, "predicted_intent": "chat"}]
                )
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"per_intent": {bad_intent: 0.5}})
        report = accuracy_report(
            [{"expected_intent": "chat<1>=2", "predicted_intent": "chat<1>=2"}]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_enclosing_marks_and_non_ascii_digits_in_intent_names_rejected(self):
        # A combining enclosing mark or a
        # non-ASCII decimal digit splits one
        # intent into two groups nobody can
        # tell apart: record labels and quoted
        # summaries reject each, fullwidth and
        # mathematical digits keep their own
        # reasons, and plain ASCII scores as
        # before.
        for bad_char, family in (
            ("\u20e3", "enclosing mark"),
            ("\u0488", "enclosing mark"),
            ("\u0660", "non-ASCII digit"),
            ("\u0966", "non-ASCII digit"),
            ("\uff11", "fullwidth"),
            ("\U0001d7ce", "mathematical"),
        ):
            bad_intent = "ch" + bad_char + "t"
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": bad_intent, "predicted_intent": "chat"}]
                )
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"per_intent": {bad_intent: 0.5}})
        report = accuracy_report(
            [{"expected_intent": "chat1", "predicted_intent": "chat1"}]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_symbol_markers_in_intent_names_rejected(self):
        # A bullet, star, check, arrow,
        # geometric, heart or fullwidth
        # currency marker splits one intent
        # into two groups nobody can tell
        # apart: record labels and quoted
        # summaries reject each, the fullwidth
        # dollar still fails as a dollar, and
        # plain ASCII scores as before.
        for bad_char, family in (
            ("\u00b7", "bullet"),
            ("\u2022", "bullet"),
            ("\u2605", "star"),
            ("\u2610", "check"),
            ("\u2713", "check"),
            ("\u2190", "arrow"),
            ("\u21d2", "arrow"),
            ("\u25a0", "geometric"),
            ("\u25cf", "geometric"),
            ("\u2661", "heart"),
            ("\u2764", "heart"),
            ("\uffe0", "currency"),
            ("\uffe5", "currency"),
            ("\uff04", "dollar"),
            ("\u2717", "cross"),
        ):
            bad_intent = "ch" + bad_char + "t"
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": bad_intent, "predicted_intent": "chat"}]
                )
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"per_intent": {bad_intent: 0.5}})
        report = accuracy_report(
            [{"expected_intent": "chat", "predicted_intent": "chat"}]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_negative_enclosed_fraction_and_presentation_forms_in_intent_names_rejected(self):
        # A dingbat circled digit, negative circled
        # or squared letter, squared word, regional
        # indicator, fraction or presentation form
        # splits one intent into two groups nobody
        # can tell apart: record labels and quoted
        # summaries reject each, the byte order mark
        # still fails as invisible, and clean names
        # score as before.
        for bad_char, family in (
            ("\u2776", "dingbat circled"),
            ("\u2793", "dingbat circled"),
            ("\U0001f150", "negative circled"),
            ("\U0001f170", "negative squared"),
            ("\U0001f18a", "negative squared abbreviation"),
            ("\U0001f191", "squared word"),
            ("\U0001f1e6", "regional indicator"),
            ("\U0001f12a", "enclosed supplement letter"),
            ("\u00bc", "fraction"),
            ("\u2150", "fraction"),
            ("\ufb13", "presentation form"),
            ("\ufb50", "arabic presentation form"),
            ("\ufe70", "arabic presentation form"),
            ("\ufeff", "invisible"),
        ):
            bad_intent = "ch" + bad_char + "t"
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": bad_intent, "predicted_intent": "chat"}]
                )
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"per_intent": {bad_intent: 0.5}})
        report = accuracy_report(
            [{"expected_intent": "chat", "predicted_intent": "chat"}]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_cyrillic_and_greek_lookalikes_in_intent_names_rejected(self):
        # An intent name is matched across records and
        # reports, so a lookalike letter splits one
        # intent into two groups nobody can tell apart:
        # record labels, baseline names, regression
        # entries, confusion pairs and quoted summaries
        # all reject it, while clean names and
        # non-lookalike Cyrillic or Greek letters score
        # as before.
        for bad_intent, family in (
            ("сhat", "Cyrillic lookalike"),
            ("\u03b1lpha", "Greek lookalike"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": bad_intent, "predicted_intent": "chat"}]
                )
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": bad_intent}]
                )
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": "chat"}],
                    baseline={bad_intent: 1.0},
                )
            with self.assertRaisesRegex(ValueError, family):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": "chat"}],
                    baseline={"per_intent": {bad_intent: {"support": 1, "correct": 1}}},
                )
            with self.assertRaisesRegex(ValueError, family):
                promotion_gate(
                    {"accuracy": 0.9},
                    {
                        "accuracy": 0.95,
                        "regressions": [{"intent": bad_intent, "drop": 0.1}],
                    },
                    tests_passed=True,
                )
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"per_intent": {bad_intent: 0.5}})
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"weakest_intents": [bad_intent]})
            with self.assertRaisesRegex(ValueError, family):
                compact_report({"weakest_route": bad_intent})
            with self.assertRaisesRegex(ValueError, family):
                compact_report(
                    {
                        "weakest_route": "chat",
                        "by_route": {"chat": 1, bad_intent: 1},
                        "total": 2,
                    }
                )
            with self.assertRaisesRegex(ValueError, family):
                compact_report(
                    {
                        "confusion_pairs": [
                            {"expected": bad_intent, "predicted": "chat", "count": 1}
                        ],
                        "total": 1,
                        "correct": 0,
                    }
                )
        report = accuracy_report(
            [
                {"expected_intent": "ж", "predicted_intent": "ж"},
                {"expected_intent": "ψ", "predicted_intent": "ψ"},
            ]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_blank_rendering_characters_in_intent_names_rejected(self):
        # An intent name is matched across records and
        # reports, so a blank-rendering character splits
        # one intent into two groups nobody can tell
        # apart: record labels, baseline names,
        # regression entries, confusion pairs and
        # quoted summaries all reject it, while clean
        # names score as before. A variation selector
        # and a combining grapheme joiner both render
        # blank.
        for bad_intent in ("ch\ufe0fat", "ch\u034fat"):
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                accuracy_report(
                    [{"expected_intent": bad_intent, "predicted_intent": "chat"}]
                )
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": bad_intent}]
                )
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": "chat"}],
                    baseline={bad_intent: 1.0},
                )
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": "chat"}],
                    baseline={"per_intent": {bad_intent: {"support": 1, "correct": 1}}},
                )
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                promotion_gate(
                    {"accuracy": 0.9},
                    {
                        "accuracy": 0.95,
                        "regressions": [{"intent": bad_intent, "drop": 0.1}],
                    },
                    tests_passed=True,
                )
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                compact_report({"per_intent": {bad_intent: 0.5}})
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                compact_report({"weakest_intents": [bad_intent]})
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                compact_report({"weakest_route": bad_intent})
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                compact_report(
                    {
                        "weakest_route": "chat",
                        "by_route": {"chat": 1, bad_intent: 1},
                        "total": 2,
                    }
                )
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                compact_report(
                    {
                        "confusion_pairs": [
                            {"expected": bad_intent, "predicted": "chat", "count": 1}
                        ],
                        "total": 1,
                        "correct": 0,
                    }
                )
        report = accuracy_report(
            [{"expected_intent": "chat", "predicted_intent": "chat"}]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_unassigned_private_use_and_orphan_mark_intent_names_rejected(self):
        # Regression: an intent name carrying an
        # unassigned, private-use or orphan-mark
        # character was refused for case identities
        # and mistake routes yet scored, baselined
        # and compacted cleanly here, splitting one
        # intent into groups nobody can read in
        # listings. Record labels, baseline names,
        # regression entries, confusion pairs and
        # quoted summaries all name it now, while
        # real unicode names still score.
        for bad_intent, pattern in (
            ("ch\u0378at", "unassigned or private-use"),
            ("ch\ue000at", "unassigned or private-use"),
            ("chat-\u0301", "orphan combining marks"),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [{"expected_intent": bad_intent, "predicted_intent": "chat"}]
                )
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": bad_intent}]
                )
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": "chat"}],
                    baseline={bad_intent: 1.0},
                )
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": "chat"}],
                    baseline={"per_intent": {bad_intent: {"support": 1, "correct": 1}}},
                )
            with self.assertRaisesRegex(ValueError, pattern):
                promotion_gate(
                    {"accuracy": 0.9},
                    {
                        "accuracy": 0.95,
                        "regressions": [{"intent": bad_intent, "drop": 0.1}],
                    },
                    tests_passed=True,
                )
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report({"per_intent": {bad_intent: 0.5}})
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report({"weakest_intents": [bad_intent]})
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report({"weakest_route": bad_intent})
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report(
                    {
                        "weakest_route": "chat",
                        "by_route": {"chat": 1, bad_intent: 1},
                        "total": 2,
                    }
                )
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report(
                    {
                        "confusion_pairs": [
                            {"expected": bad_intent, "predicted": "chat", "count": 1}
                        ],
                        "total": 1,
                        "correct": 0,
                    }
                )
        for clean in ("हिंदी", "caf\u00e9", "chat\u0301"):
            report = accuracy_report(
                [{"expected_intent": clean, "predicted_intent": clean}]
            )
            self.assertEqual(report["accuracy"], 1.0)

    def test_dot_slash_whitespace_and_decomposed_intent_names_rejected(self):
        # An intent name is matched across records and
        # reports, so a dot or slash impostor, a
        # non-plain-space whitespace character or a
        # decomposed spelling splits one intent into
        # two groups nobody can tell apart: record
        # labels and baseline names all reject it,
        # while a clean label with an ASCII dot, an
        # ASCII slash or a plain space still scores.
        # The small-form full stop is dot-shaped too,
        # so it fails with the dot reason, not the
        # small-form-variant one.
        for bad_intent, pattern in (
            ("chat\u2024support", "dot impersonator"),
            ("chat\ufe52support", "dot impersonator"),
            ("chat\uff0fsupport", "slash impersonator"),
            ("chat\u00a0support", "whitespace impersonator"),
            ("cafe\u0301", "decomposed"),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [{"expected_intent": bad_intent, "predicted_intent": "chat"}]
                )
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": bad_intent}]
                )
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": "chat"}],
                    baseline={bad_intent: 1.0},
                )
            with self.assertRaisesRegex(ValueError, pattern):
                accuracy_report(
                    [{"expected_intent": "chat", "predicted_intent": "chat"}],
                    baseline={"per_intent": {bad_intent: {"support": 1, "correct": 1}}},
                )
        report = accuracy_report(
            [
                {"expected_intent": "chat.support", "predicted_intent": "chat.support"},
                {"expected_intent": "chat/support", "predicted_intent": "chat/support"},
                {"expected_intent": "chat support", "predicted_intent": "chat support"},
            ]
        )
        self.assertEqual(report["accuracy"], 1.0)

    def test_compact_report_rejects_invisible_intent_and_route_names(self):
        # The compact summary is what progress logs
        # quote, so its intent and route identities
        # reject invisible characters the way record
        # labels and baseline names do: a quoted name
        # carrying one matches no recomputation.
        with self.assertRaisesRegex(ValueError, "invisible"):
            compact_report({"per_intent": {"ch\u200bat": 0.5}})
        with self.assertRaisesRegex(ValueError, "invisible"):
            compact_report({"weakest_intents": ["ch\u200bat"]})
        with self.assertRaisesRegex(ValueError, "invisible"):
            compact_report({"weakest_route": "ch\u200bat"})
        with self.assertRaisesRegex(ValueError, "invisible"):
            compact_report(
                {
                    "weakest_route": "chat",
                    "by_route": {"chat": 1, "ch\u200bat": 1},
                    "total": 2,
                }
            )
        compact = compact_report({"weakest_route": "chat"})
        self.assertEqual(compact["weakest"], "chat")

    def test_compact_report_rejects_dash_impostor_intent_and_route_names(self):
        # The compact summary is what progress logs
        # quote, so its intent and route identities
        # reject a dash-shaped character the way record
        # labels and baseline names do: a quoted name
        # carrying one matches no recomputation, and
        # the small-form dashes fail with the dash
        # reason, not the small-form-variant one. A
        # plain hyphen-minus stays valid in every
        # name.
        for bad_char in ("\u2010", "\u2014", "\ufe58", "\ufe63", "\u2e3a"):
            with self.assertRaisesRegex(ValueError, "dash impersonator"):
                compact_report({"per_intent": {"ch" + bad_char + "at": 0.5}})
            with self.assertRaisesRegex(ValueError, "dash impersonator"):
                compact_report({"weakest_intents": ["ch" + bad_char + "at"]})
            with self.assertRaisesRegex(ValueError, "dash impersonator"):
                compact_report({"weakest_route": "ch" + bad_char + "at"})
            with self.assertRaisesRegex(ValueError, "dash impersonator"):
                compact_report(
                    {
                        "weakest_route": "chat",
                        "by_route": {"chat": 1, "ch" + bad_char + "at": 1},
                        "total": 2,
                    }
                )
        compact = compact_report(
            {
                "per_intent": {"ch-at": 0.5},
                "weakest_intents": ["ch-at"],
                "weakest_route": "ch-at",
                "by_route": {"ch-at": 2},
                "total": 2,
            }
        )
        self.assertEqual(compact["weakest"], ["ch-at"])

    def test_compact_report_rejects_dot_and_slash_impostor_intent_and_route_names(self):
        # The compact summary is what progress logs
        # quote, so its intent and route identities
        # reject a dot-shaped or slash-shaped character
        # the way record labels and baseline names do:
        # a quoted name carrying one matches no
        # recomputation. The small-form full stop fails
        # with the dot reason, not the small-form-variant
        # one. A plain ASCII dot or slash stays valid in
        # every name.
        for bad_char, pattern in (
            ("\u2024", "dot impersonator"),
            ("\u3002", "dot impersonator"),
            ("\ufe52", "dot impersonator"),
            ("\uff0e", "dot impersonator"),
            ("\uff61", "dot impersonator"),
            ("\uff0f", "slash impersonator"),
            ("\u2044", "slash impersonator"),
            ("\u2215", "slash impersonator"),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report({"per_intent": {"ch" + bad_char + "at": 0.5}})
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report({"weakest_intents": ["ch" + bad_char + "at"]})
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report({"weakest_route": "ch" + bad_char + "at"})
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report(
                    {
                        "weakest_route": "chat",
                        "by_route": {"chat": 1, "ch" + bad_char + "at": 1},
                        "total": 2,
                    }
                )
        compact = compact_report(
            {
                "per_intent": {"chat.support": 0.5},
                "weakest_intents": ["chat.support"],
                "weakest_route": "chat/support",
                "by_route": {"chat/support": 2},
                "total": 2,
            }
        )
        self.assertEqual(compact["weakest"], ["chat.support"])

    def test_compact_report_rejects_underscore_quote_and_asterisk_impostor_intent_and_route_names(self):
        # The compact summary is what progress logs
        # quote, so its intent and route identities
        # reject a non-ASCII underscore, typographic
        # quote or asterisk-shaped symbol the way
        # record labels and baseline names do: a
        # quoted name carrying one matches no
        # recomputation. The modifier-letter apostrophes
        # fail with the quote reason, not the
        # spacing-modifier one. A plain ASCII underscore
        # or apostrophe stays valid in every name.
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
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report({"per_intent": {"ch" + bad_char + "at": 0.5}})
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report({"weakest_intents": ["ch" + bad_char + "at"]})
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report({"weakest_route": "ch" + bad_char + "at"})
            with self.assertRaisesRegex(ValueError, pattern):
                compact_report(
                    {
                        "weakest_route": "chat",
                        "by_route": {"chat": 1, "ch" + bad_char + "at": 1},
                        "total": 2,
                    }
                )
        compact = compact_report(
            {
                "per_intent": {"hacker_help": 0.5},
                "weakest_intents": ["hacker_help"],
                "weakest_route": "don't",
                "by_route": {"don't": 2},
                "total": 2,
            }
        )
        self.assertEqual(compact["weakest"], ["hacker_help"])

    def test_promotion_gate_rejects_malformed_regression_numbers(self):
        # A supplied regression entry blocks promotion,
        # so a malformed accuracy or drop field must
        # fail loudly instead of blocking on a value
        # nobody can verify.
        baseline = {"accuracy": 0.9}
        candidate = {
            "accuracy": 0.95,
            "regressions": [{"intent": "chat", "drop": "big"}],
        }
        with self.assertRaises(ValueError):
            promotion_gate(baseline, candidate, tests_passed=True)

    def test_promotion_gate_rejects_inconsistent_regression_numbers(self):
        # A supplied regression entry whose drop does
        # not match its own accuracies blocks promotion
        # on numbers nobody can verify; a consistent
        # entry within four-decimal rounding is kept
        # and still blocks.
        baseline = {"accuracy": 0.9}
        inconsistent = {
            "accuracy": 0.95,
            "regressions": [
                {
                    "intent": "chat",
                    "baseline_accuracy": 0.9,
                    "candidate_accuracy": 0.85,
                    "drop": 0.01,
                }
            ],
        }
        with self.assertRaises(ValueError):
            promotion_gate(baseline, inconsistent, tests_passed=True)
        consistent = {
            "accuracy": 0.95,
            "regressions": [
                {
                    "intent": "chat",
                    "baseline_accuracy": 0.9,
                    "candidate_accuracy": 0.85,
                    "drop": 0.05,
                }
            ],
        }
        gate = promotion_gate(baseline, consistent, tests_passed=True)
        self.assertFalse(gate["accepted"])

    def test_promotion_gate_rejects_regression_numbers_showing_improvement(self):
        # A supplied regression entry whose own
        # accuracies show the candidate above the
        # baseline beyond four-decimal rounding states
        # an improvement, not a regression: blocking
        # promotion on it would reject on numbers that
        # deny the regression they claim. Accuracies
        # within the rounding slack can still hide a
        # raw drop, so such an entry is kept and blocks.
        baseline = {"accuracy": 0.9}
        improving = {
            "accuracy": 0.95,
            "regressions": [
                {
                    "intent": "chat",
                    "baseline_accuracy": 0.4,
                    "candidate_accuracy": 0.9,
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "do not regress"):
            promotion_gate(baseline, improving, tests_passed=True)
        within_slack = {
            "accuracy": 0.95,
            "regressions": [
                {
                    "intent": "chat",
                    "baseline_accuracy": 0.9,
                    "candidate_accuracy": 0.9001,
                }
            ],
        }
        gate = promotion_gate(baseline, within_slack, tests_passed=True)
        self.assertFalse(gate["accepted"])

    def test_promotion_gate_rejects_regression_numbers_implying_impossible_accuracy(self):
        # A drop stated beside only one accuracy implies
        # the other: a drop larger than its baseline, or
        # carrying its candidate past 1, beyond
        # four-decimal rounding implies an accuracy
        # outside 0..1 and blocks promotion on numbers
        # no accuracy can take. A drop within the
        # rounding slack of the boundary can still hide
        # a raw accuracy at the boundary, so such an
        # entry is kept and blocks.
        baseline = {"accuracy": 0.9}
        for bad_entry in (
            {"intent": "chat", "baseline_accuracy": 0.2, "drop": 0.9},
            {"intent": "chat", "candidate_accuracy": 0.8, "drop": 0.5},
        ):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                promotion_gate(
                    baseline,
                    {"accuracy": 0.95, "regressions": [bad_entry]},
                    tests_passed=True,
                )
        for kept_entry in (
            {"intent": "chat", "baseline_accuracy": 0.9, "drop": 0.1},
            {"intent": "chat", "baseline_accuracy": 0.2, "drop": 0.2001},
            {"intent": "chat", "candidate_accuracy": 0.8, "drop": 0.2001},
        ):
            gate = promotion_gate(
                baseline,
                {"accuracy": 0.95, "regressions": [kept_entry]},
                tests_passed=True,
            )
            self.assertFalse(gate["accepted"])

    def test_promotion_gate_rejects_non_object_reports(self):
        # A baseline or candidate that is not a report
        # object must fail loudly instead of crashing
        # or waving a broken report through the gate.
        with self.assertRaises(ValueError):
            promotion_gate(None, {"accuracy": 0.9}, tests_passed=True)
        with self.assertRaises(ValueError):
            promotion_gate({"accuracy": 0.9}, "candidate", tests_passed=True)

    def test_promotion_gate_normalises_supplied_regression_intents(self):
        # A supplied regression intent padded with
        # whitespace must still match the recomputed
        # regression it duplicates, and two supplied
        # entries for one intent after normalising are
        # malformed and fail loudly.
        baseline = {
            "accuracy": 0.9,
            "per_intent": {"chat": {"support": 10, "correct": 9}},
        }
        candidate = {
            "accuracy": 0.95,
            "per_intent": {
                "chat": {"support": 10, "correct": 8},
                "coder": {"support": 30, "correct": 30},
            },
            "regressions": [{"intent": " chat ", "drop": 0.1}],
        }
        gate = promotion_gate(baseline, candidate, tests_passed=True)
        self.assertEqual([entry["intent"] for entry in gate["regressions"]], ["chat"])
        candidate["regressions"] = [
            {"intent": "chat", "drop": 0.1},
            {"intent": " chat", "drop": 0.2},
        ]
        with self.assertRaises(ValueError):
            promotion_gate(baseline, candidate, tests_passed=True)

    def test_gate_rejects_accuracy_numbers_inconsistent_with_counts(self):
        # A stored accuracy that disagrees with its own
        # counts beyond four-decimal rounding is a
        # corrupt report: recomputing silently would
        # decide promotion on numbers that contradict
        # each other, as with inconsistent regression
        # numbers.
        with self.assertRaises(ValueError):
            promotion_gate(
                {"accuracy": 0.99, "total": 10, "correct": 5},
                {"accuracy": 0.5},
                tests_passed=True,
            )
        with self.assertRaises(ValueError):
            accuracy_report(
                [{"expected_intent": "chat", "predicted_intent": "chat"}],
                baseline={
                    "per_intent": {
                        "chat": {"support": 10, "correct": 9, "accuracy": 0.1}
                    }
                },
            )
        # A malformed accuracy beside valid counts is
        # waved through today because the counts branch
        # never looks at it.
        with self.assertRaises(ValueError):
            promotion_gate(
                {"accuracy": "high", "total": 10, "correct": 9},
                {"accuracy": 0.9},
                tests_passed=True,
            )
        # Consistent numbers within rounding still
        # decide on the raw counts: both reports read
        # 0.9522, but the raw accuracy dropped.
        gate = promotion_gate(
            {"accuracy": 0.9522, "total": 100000, "correct": 95224},
            {"accuracy": 0.9522, "total": 100000, "correct": 95216},
            tests_passed=True,
        )
        self.assertFalse(gate["accepted"])
        self.assertEqual(gate["reason"], "Rejected: overall accuracy dropped.")

    def test_intent_names_match_across_case_variants(self):
        # Intent names are matched across reports, so a
        # case variant must not hide behind a mismatched
        # name: a "Chat" baseline against "chat"
        # candidate records is one intent, not a drop
        # to zero, and case-variant duplicates fail
        # loudly as duplicated padded names do.
        records = (
            [{"expected_intent": "chat", "predicted_intent": "chat"}] * 9
            + [{"expected_intent": "chat", "predicted_intent": "support"}]
        )
        report = accuracy_report(records, baseline={"Chat": 0.9})
        self.assertEqual(report["regressions"], [])
        self.assertFalse(report["promotion_blocked"])
        report = accuracy_report(records, baseline={"Chat": 0.95})
        self.assertEqual([entry["intent"] for entry in report["regressions"]], ["chat"])
        with self.assertRaises(ValueError):
            accuracy_report(records, baseline={"Chat": 0.9, "chat": 0.8})
        # The gate matches per-intent names across
        # reports the same way.
        gate = promotion_gate(
            {"accuracy": 0.9, "per_intent": {"Chat": {"accuracy": 0.9}}},
            {"accuracy": 0.9, "per_intent": {"chat": {"accuracy": 0.9}}},
            tests_passed=True,
        )
        self.assertTrue(gate["accepted"])
        # A supplied regression under a case variant
        # duplicates the recomputed one instead of
        # blocking twice, and two supplied case
        # variants of one intent are malformed.
        baseline = {
            "accuracy": 0.9,
            "per_intent": {"chat": {"support": 10, "correct": 9}},
        }
        candidate = {
            "accuracy": 0.95,
            "per_intent": {
                "chat": {"support": 10, "correct": 8},
                "coder": {"support": 30, "correct": 30},
            },
            "regressions": [{"intent": "Chat", "drop": 0.1}],
        }
        gate = promotion_gate(baseline, candidate, tests_passed=True)
        self.assertEqual([entry["intent"] for entry in gate["regressions"]], ["chat"])
        candidate["regressions"] = [
            {"intent": "chat", "drop": 0.1},
            {"intent": "Chat", "drop": 0.2},
        ]
        with self.assertRaises(ValueError):
            promotion_gate(baseline, candidate, tests_passed=True)

    def test_promotion_gate_rejects_non_text_intent_names(self):
        baseline = {"accuracy": 0.9, "per_intent": {5: 0.9}}
        candidate = {"accuracy": 0.9}
        with self.assertRaises(ValueError):
            promotion_gate(baseline, candidate, True)
        with self.assertRaises(ValueError):
            promotion_gate(candidate, baseline, True)

    def test_promotion_gate_rejects_unreachable_partial_counts(self):
        # Counted intents covering 90 records with none
        # correct cannot sit inside an overall 100 of
        # 100: the 10 uncounted records add at most 10
        # correct, so the counts describe different
        # records and must fail loudly.
        baseline = {
            "accuracy": 0.0,
            "correct": 0,
            "total": 100,
            "per_intent": {"chat": {"support": 100, "correct": 0, "accuracy": 0.0}},
        }
        candidate = {
            "accuracy": 1.0,
            "correct": 100,
            "total": 100,
            "per_intent": {
                "chat": {"support": 90, "correct": 0, "accuracy": 0.0},
                "support": {"accuracy": 1.0},
            },
        }
        with self.assertRaises(ValueError):
            promotion_gate(baseline, candidate, True)

    def test_public_api_exports_accuracy_tools(self):
        for name in (
            "accuracy_report",
            "promotion_gate",
            "compact_report",
            "dedupe_cases",
            "dedupe_mistakes",
            "mistake_regression_cases",
            "check_mistake_regressions",
        ):
            self.assertIn(name, gravion_trainner.__all__)
            self.assertTrue(hasattr(gravion_trainner, name))


    def test_compact_report_rejects_whitespace_and_decomposed_names(self):
        # The per_intent names, weakest ranking,
        # weakest route and by_route names are quoted
        # in logs: a non-plain-space whitespace
        # character or a decomposed spelling names an
        # intent or route no recomputation can match,
        # as the accuracy labels already reject both,
        # while a plain space and the composed
        # spelling still compact.
        for bad, pattern in (
            ("chat\u00a0support", "whitespace impersonator"),
            ("chat\u2009support", "whitespace impersonator"),
            ("chat\u3000support", "whitespace impersonator"),
            ("cafe\u0301", "decomposed impersonator"),
        ):
            for report in (
                {"per_intent": {bad: {"accuracy": 1.0}}},
                {"weakest_intents": [bad]},
                {"weakest_route": bad},
                {"weakest_route": "chat", "by_route": {bad: 1, "chat": 2}},
            ):
                with self.assertRaisesRegex(ValueError, pattern):
                    compact_report(report)
        self.assertEqual(
            compact_report({"weakest_intents": ["chat support", "caf\u00e9"]})["weakest"],
            ["chat support", "caf\u00e9"],
        )

    def test_compact_report_names_oversized_counts(self):
        # Regression: a count past the int-to-string
        # digit limit was quoted verbatim in the compact
        # summary, so the summary only failed when a log
        # or report write tried to encode it, instead of
        # naming the oversized count as the splits name
        # an oversized seed.
        for key in ("case_count", "total", "correct"):
            with self.assertRaisesRegex(ValueError, f"{key} is too large"):
                compact_report({key: 10 ** 5000})
        # A large clean count still compacts.
        self.assertEqual(
            compact_report({"case_count": 10 ** 6})["case_count"], 10 ** 6
        )

if __name__ == "__main__":
    unittest.main()
