import json
import os
from decimal import Decimal
import stat
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import gravion_trainner
from gravion_trainner import (
    EvalCase,
    check_split_leakage,
    load_dataset,
    select_checkpoint,
    stratified_holdout_split,
)
from gravion_trainner.cli import _write_texts_atomically, main


def make_cases(intent, count, start=0):
    return [
        EvalCase(
            case_id=f"{intent}-{index}",
            prompt=f"unique {intent} question number {index} about topic{index}",
            expected_contains=[f"answer{index}"],
            intent=intent,
        )
        for index in range(start, start + count)
    ]


class StratifiedHoldoutSplitTests(unittest.TestCase):
    def test_split_is_stratified_deterministic_and_order_independent(self):
        cases = make_cases("billing", 10) + make_cases("login", 10, 100)
        train, holdout, report = stratified_holdout_split(
            cases, holdout_fraction=0.2, seed=7
        )
        self.assertEqual(report["train_count"], 16)
        self.assertEqual(report["holdout_count"], 4)
        self.assertEqual(
            report["per_intent"]["billing"],
            {"total": 10, "train": 8, "holdout": 2},
        )
        self.assertEqual(
            report["per_intent"]["login"],
            {"total": 10, "train": 8, "holdout": 2},
        )
        # Same seed, reversed input: identical membership.
        train2, holdout2, _ = stratified_holdout_split(
            list(reversed(cases)), holdout_fraction=0.2, seed=7
        )
        self.assertEqual(
            {case.case_id for case in holdout},
            {case.case_id for case in holdout2},
        )
        self.assertEqual(
            {case.case_id for case in train},
            {case.case_id for case in train2},
        )
        # No case is lost or duplicated across the split.
        self.assertEqual(
            sorted(case.case_id for case in train + holdout),
            sorted(case.case_id for case in cases),
        )

    def test_small_intents_keep_both_sides_and_singletons_stay_in_train(self):
        cases = make_cases("pair", 2) + make_cases("solo", 1, 50)
        train, holdout, report = stratified_holdout_split(cases, seed=1)
        self.assertEqual(report["per_intent"]["pair"]["holdout"], 1)
        self.assertEqual(report["per_intent"]["pair"]["train"], 1)
        self.assertEqual(report["singleton_intents"], ["solo"])
        self.assertIn("solo-50", {case.case_id for case in train})
        self.assertEqual(len(holdout), 1)

    def test_all_singletons_refuse_an_empty_holdout(self):
        cases = make_cases("a", 1) + make_cases("b", 1, 10)
        with self.assertRaises(ValueError):
            stratified_holdout_split(cases)

    def test_invisible_case_id_takes_the_loader_verdict(self):
        # Regression: a lone-surrogate case id from a
        # direct caller leaked a raw UnicodeEncodeError
        # out of the split's seed hash, and the leakage
        # check silently accepted an id no report write
        # can encode. Both take the loader/dedupe
        # verdict, while a clean split still forms.
        bad = EvalCase(
            case_id="bad\ud800id",
            prompt="unique billing question about invoices",
            expected_contains=["invoice"],
            intent="billing",
        )
        clean = make_cases("billing", 2)
        with self.assertRaisesRegex(ValueError, "invisible"):
            stratified_holdout_split([bad, *clean])
        with self.assertRaisesRegex(ValueError, "invisible"):
            check_split_leakage([bad], clean)
        train, holdout, _ = stratified_holdout_split(clean)
        self.assertEqual(len(train) + len(holdout), 2)

    def test_intent_spellings_fold_into_one_stratum(self):
        # The loader and the fingerprint fold intent, so
        # direct cases spelling one intent two ways are
        # one stratum of two, not two singletons the
        # split refuses to hold out.
        cases = [
            EvalCase("c1", "alpha one prompt", ["x"], "Support"),
            EvalCase("c2", "beta two prompt", ["y"], " support "),
        ]
        train, holdout, report = stratified_holdout_split(cases, seed=1)
        self.assertEqual(report["per_intent"]["support"]["total"], 2)
        self.assertEqual(report["singleton_intents"], [])
        self.assertEqual(len(train), 1)
        self.assertEqual(len(holdout), 1)

    def test_leaked_holdout_cases_move_back_to_train(self):
        cases = make_cases("billing", 10)
        # An exact content duplicate under a different id: whichever
        # side it lands on, the other copy must not stay in holdout.
        twin = EvalCase(
            case_id="billing-twin",
            prompt=cases[0].prompt,
            expected_contains=list(cases[0].expected_contains),
            intent="billing",
        )
        train, holdout, report = stratified_holdout_split(
            cases + [twin], holdout_fraction=0.5, seed=3
        )
        self.assertEqual(check_split_leakage(train, holdout), [])
        held_ids = {case.case_id for case in holdout}
        # The twins are never separated across the split:
        # both train, or both hold out together.
        self.assertEqual("billing-0" in held_ids, "billing-twin" in held_ids)
        if report["leakage_removed"]:
            for case_id in report["leakage_removed"]:
                self.assertIn(case_id, {case.case_id for case in train})

    def test_invalid_inputs_are_named_errors(self):
        cases = make_cases("billing", 4)
        for fraction in (0, 1, -0.5, float("nan"), True, "0.2"):
            with self.assertRaises(ValueError):
                stratified_holdout_split(cases, holdout_fraction=fraction)
        with self.assertRaises(ValueError):
            stratified_holdout_split(cases, seed=True)
        with self.assertRaises(ValueError):
            stratified_holdout_split([])
        with self.assertRaises(ValueError):
            stratified_holdout_split(cases + cases[:1])

    def test_huge_decimal_fraction_takes_range_verdict(self):
        # Regression: the exact conversion ran before the
        # range check, so Decimal("1E+10000000") spent
        # tens of seconds materializing a ten-million-
        # digit integer for a fraction plainly outside
        # 0..1 instead of taking the range verdict, as
        # the dedupe threshold already judges the stored
        # value first. A clean Decimal fraction splits.
        from decimal import Decimal

        cases = make_cases("billing", 4)
        for fraction in (Decimal("1E+10000000"), Decimal("-1E+10000000")):
            with self.assertRaises(ValueError) as caught:
                stratified_holdout_split(
                    cases, holdout_fraction=fraction
                )
            self.assertIn("between 0 and 1", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            check_split_leakage(
                cases[:2], cases[2:],
                near_threshold=Decimal("1E+10000000"),
            )
        self.assertIn("between 0 and 1", str(caught.exception))
        train, holdout, report = stratified_holdout_split(
            cases, holdout_fraction=Decimal("0.5"), seed=7
        )
        self.assertEqual(report["train_count"], 2)
        self.assertEqual(report["holdout_count"], 2)

    def test_oversized_seed_takes_seed_verdict(self):
        # Regression: a seed past the int-to-string
        # digit limit leaked that raw limit error from
        # the seed hash (and no report write could
        # encode it), instead of the seed verdict the
        # private-demo split already gives its own
        # oversized seed. A large clean seed splits.
        cases = make_cases("billing", 4)
        for seed in (10**5000, -(10**5000)):
            with self.assertRaisesRegex(ValueError, "seed is too large"):
                stratified_holdout_split(cases, seed=seed)
        train, holdout, report = stratified_holdout_split(
            cases, seed=10**100
        )
        self.assertEqual(report["seed"], 10**100)
        self.assertEqual(report["train_count"] + report["holdout_count"], 4)


class CheckSplitLeakageTests(unittest.TestCase):
    def test_exact_and_near_duplicates_are_reported(self):
        train = make_cases("billing", 3)
        exact = EvalCase(
            "held-exact", train[0].prompt, list(train[0].expected_contains),
            "billing",
        )
        long_train = EvalCase(
            "train-long",
            "how do i reset my account password when the email "
            "link has expired and support is closed today",
            ["reset"],
            "billing",
        )
        train = train + [long_train]
        near = EvalCase(
            "held-near",
            long_train.prompt + " please",
            ["reset"],
            "other-intent",
        )
        clean = EvalCase(
            "held-clean", "completely different words here", ["zzz"], "billing"
        )
        leaks = check_split_leakage(train, [exact, near, clean])
        by_holdout = {leak["holdout_id"]: leak for leak in leaks}
        self.assertEqual(by_holdout["held-exact"]["kind"], "exact")
        self.assertEqual(by_holdout["held-near"]["kind"], "near")
        self.assertNotIn("held-clean", by_holdout)

    def test_clean_split_reports_no_leakage(self):
        cases = make_cases("billing", 6)
        self.assertEqual(check_split_leakage(cases[:3], cases[3:]), [])

    def test_same_case_id_on_both_sides_is_rejected(self):
        # Different content under one id used to report
        # no leakage, while every id-keyed join then
        # confused the holdout row with its training
        # namesake.
        train = [EvalCase("shared", "billing invoice question",
                          ["invoice"], "billing")]
        holdout = [EvalCase("shared", "zebra quantum topic",
                            ["zebra"], "other")]
        with self.assertRaisesRegex(
            ValueError, "case id appears in both train and holdout: shared"
        ):
            check_split_leakage(train, holdout)

    def test_case_id_spellings_fold_across_and_within_sides(self):
        # The loader compares ids folded, so a training
        # "Case-1" beside a holdout "case-1" is the same
        # identity clash, and folded duplicates within
        # one side fail instead of writing a split the
        # loader refuses to read back.
        train = [EvalCase("Case-1", "billing invoice question",
                          ["invoice"], "billing")]
        holdout = [EvalCase("case-1", "zebra quantum topic",
                            ["zebra"], "other")]
        with self.assertRaisesRegex(
            ValueError, "case id appears in both train and holdout: case-1"
        ):
            check_split_leakage(train, holdout)
        cases = [
            EvalCase("Case 1", "alpha one prompt", ["x"], "support"),
            EvalCase("case  1", "beta two prompt", ["y"], "support"),
            EvalCase("c3", "gamma three prompt", ["z"], "support"),
        ]
        with self.assertRaisesRegex(ValueError, "duplicate case id"):
            stratified_holdout_split(cases)


class SelectCheckpointTests(unittest.TestCase):
    history = [
        {"name": "ckpt-1", "holdout_score": 0.80, "tests_passed": True},
        {"name": "ckpt-2", "holdout_score": 0.85, "tests_passed": True},
        {"name": "ckpt-3", "holdout_score": 0.82, "tests_passed": True},
    ]

    def test_promote_best_without_current(self):
        decision = select_checkpoint(self.history)
        self.assertEqual(decision["decision"], "promote")
        self.assertEqual(decision["selected"], "ckpt-2")

    def test_keep_when_current_is_best(self):
        decision = select_checkpoint(self.history, current="ckpt-2")
        self.assertEqual(decision["decision"], "keep")
        self.assertEqual(decision["selected"], "ckpt-2")

    def test_rollback_when_current_regressed(self):
        decision = select_checkpoint(self.history, current="ckpt-3")
        self.assertEqual(decision["decision"], "rollback")
        self.assertEqual(decision["selected"], "ckpt-2")
        self.assertEqual(decision["delta"], 0.03)

    def test_promote_when_better_checkpoint_is_newer(self):
        decision = select_checkpoint(self.history, current="ckpt-1")
        self.assertEqual(decision["decision"], "promote")
        self.assertEqual(decision["selected"], "ckpt-2")

    def test_tolerance_keeps_current_and_avoids_churn(self):
        decision = select_checkpoint(
            self.history, current="ckpt-3", tolerance=0.05
        )
        self.assertEqual(decision["decision"], "keep")
        self.assertEqual(decision["selected"], "ckpt-3")

    def test_failed_tests_are_never_eligible(self):
        history = [
            {"name": "good", "holdout_score": 0.70, "tests_passed": True},
            {"name": "flashy", "holdout_score": 0.99, "tests_passed": False},
        ]
        decision = select_checkpoint(history, current="flashy")
        self.assertEqual(decision["decision"], "rollback")
        self.assertEqual(decision["selected"], "good")
        self.assertEqual(decision["eligible_count"], 1)

    def test_no_eligible_checkpoint_names_the_broken_deployment(self):
        history = [
            {"name": "bad", "holdout_score": 0.99, "tests_passed": False},
        ]
        self.assertEqual(
            select_checkpoint(history, current="bad")["decision"], "rollback"
        )
        self.assertIsNone(select_checkpoint(history, current="bad")["selected"])
        self.assertEqual(select_checkpoint(history)["decision"], "none")

    def test_tie_prefers_the_earliest_checkpoint(self):
        history = [
            {"name": "first", "holdout_score": 0.9, "tests_passed": True},
            {"name": "second", "holdout_score": 0.9, "tests_passed": True},
        ]
        self.assertEqual(select_checkpoint(history)["selected"], "first")

    def test_invalid_history_is_a_named_error(self):
        with self.assertRaises(ValueError):
            select_checkpoint([])
        with self.assertRaises(ValueError):
            select_checkpoint(self.history, current="missing")
        with self.assertRaises(ValueError):
            select_checkpoint(
                [{"name": "x", "holdout_score": 1.5, "tests_passed": True}]
            )
        with self.assertRaises(ValueError):
            select_checkpoint([{"name": "x", "holdout_score": 0.5}])
        with self.assertRaises(ValueError):
            select_checkpoint(self.history + self.history[:1])
        with self.assertRaises(ValueError):
            select_checkpoint(self.history, tolerance=-0.1)

    def test_unassigned_private_use_and_orphan_mark_checkpoint_names_rejected(self):
        # Regression: a checkpoint name carrying an
        # unassigned, private-use or orphan-mark
        # character was refused for case identities
        # yet promoted or kept here, keying a
        # selection that shows as a box, blank or
        # placeholder in the decision. History and
        # current names name it now, while real
        # unicode names still decide.
        for bad, pattern in (
            ("ckpt\u0378-1", "unassigned or private-use"),
            ("ckpt\ue000-1", "unassigned or private-use"),
            ("\u0301ckpt", "orphan combining marks"),
            ("ckpt-\u03011", "orphan combining marks"),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                select_checkpoint(
                    [
                        {
                            "name": bad,
                            "holdout_score": 0.9,
                            "tests_passed": True,
                        }
                    ]
                )
            with self.assertRaisesRegex(ValueError, pattern):
                select_checkpoint(self.history, current=bad)
        decision = select_checkpoint(
            [
                {
                    "name": "café-1",
                    "holdout_score": 0.9,
                    "tests_passed": True,
                },
                {
                    "name": "मॉडल-1",
                    "holdout_score": 0.8,
                    "tests_passed": True,
                },
            ],
            current="café-1",
        )
        self.assertEqual(decision["decision"], "keep")
        self.assertEqual(decision["selected"], "café-1")

    def test_huge_exponent_decimal_takes_range_verdict_at_once(self):
        # The exact conversion ran before the range
        # check, so a huge-exponent Decimal tolerance
        # or score spent seconds materializing a huge
        # integer for a value plainly outside 0..1.
        with self.assertRaisesRegex(
            ValueError, "tolerance must be between 0 and 1"
        ):
            select_checkpoint(
                self.history, tolerance=Decimal("1E+10000000")
            )
        with self.assertRaisesRegex(
            ValueError, "holdout_score must be between 0 and 1"
        ):
            select_checkpoint(
                [
                    {
                        "name": "x",
                        "holdout_score": Decimal("1E+10000000"),
                        "tests_passed": True,
                    }
                ]
            )
        # A clean Decimal score and tolerance still decide.
        decision = select_checkpoint(
            [
                {
                    "name": "x",
                    "holdout_score": Decimal("0.9"),
                    "tests_passed": True,
                }
            ],
            tolerance=Decimal("0.1"),
        )
        self.assertEqual(decision["selected"], "x")

    def test_invisible_checkpoint_names_take_their_own_verdict(self):
        # An invisible-only name was promoted as a
        # blank selection and a lone-surrogate name
        # returned a decision no report can encode.
        for name in ("\u200b", "\udcff", "ckpt\u200b1"):
            with self.assertRaisesRegex(
                ValueError, "must not contain invisible characters"
            ):
                select_checkpoint(
                    [
                        {
                            "name": name,
                            "holdout_score": 0.9,
                            "tests_passed": True,
                        }
                    ]
                )
        with self.assertRaisesRegex(
            ValueError, "current must not contain invisible"
        ):
            select_checkpoint(self.history, current="\u200b")
        # A clean history still promotes its best.
        self.assertEqual(
            select_checkpoint(self.history)["selected"], "ckpt-2"
        )


class CliSplitAndCheckpointTests(unittest.TestCase):
    def test_split_command_writes_loadable_train_and_holdout(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "data.jsonl"
            rows = [
                {
                    "id": case.case_id,
                    "prompt": case.prompt,
                    "expected_contains": case.expected_contains,
                    "intent": case.intent,
                }
                for case in make_cases("billing", 10) + make_cases("login", 10, 100)
            ]
            dataset.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            status = main(
                [
                    "split",
                    "--dataset", str(dataset),
                    "--train-output", str(root / "train.jsonl"),
                    "--holdout-output", str(root / "holdout.jsonl"),
                    "--seed", "7",
                ]
            )
            self.assertEqual(status, 0)
            train = load_dataset(root / "train.jsonl")
            holdout = load_dataset(root / "holdout.jsonl")
            self.assertEqual(len(train) + len(holdout), 20)
            self.assertEqual(check_split_leakage(train, holdout), [])

    def _write_dataset(self, root):
        dataset = root / "data.jsonl"
        rows = [
            {
                "id": case.case_id,
                "prompt": case.prompt,
                "expected_contains": case.expected_contains,
                "intent": case.intent,
            }
            for case in make_cases("billing", 10)
        ]
        dataset.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )
        return dataset

    def test_split_refuses_one_path_for_both_sides(self):
        # The holdout was written second over the train
        # file and the command still reported success.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = self._write_dataset(root)
            before = dataset.read_text(encoding="utf-8")
            same = root / "same.jsonl"
            same.write_text("previous\n", encoding="utf-8")
            status = main(
                [
                    "split",
                    "--dataset", str(dataset),
                    "--train-output", str(same),
                    "--holdout-output", str(root / "." / "same.jsonl"),
                ]
            )
            self.assertEqual(status, 2)
            self.assertEqual(same.read_text(encoding="utf-8"), "previous\n")
            self.assertEqual(dataset.read_text(encoding="utf-8"), before)

    def test_split_refuses_to_overwrite_its_dataset(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = self._write_dataset(root)
            before = dataset.read_text(encoding="utf-8")
            for train_output, holdout_output in (
                (dataset, root / "holdout.jsonl"),
                (root / "train.jsonl", dataset),
            ):
                status = main(
                    [
                        "split",
                        "--dataset", str(dataset),
                        "--train-output", str(train_output),
                        "--holdout-output", str(holdout_output),
                    ]
                )
                self.assertEqual(status, 2)
                self.assertEqual(
                    dataset.read_text(encoding="utf-8"), before
                )

    def test_split_failure_leaves_both_previous_files_intact(self):
        # Staging the holdout fails (its parent is a
        # file), so the fresh train side must not land
        # beside the stale holdout.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = self._write_dataset(root)
            train_output = root / "train.jsonl"
            train_output.write_text("old train\n", encoding="utf-8")
            blocker = root / "blocker"
            blocker.write_text("not a directory\n", encoding="utf-8")
            status = main(
                [
                    "split",
                    "--dataset", str(dataset),
                    "--train-output", str(train_output),
                    "--holdout-output", str(blocker / "holdout.jsonl"),
                ]
            )
            self.assertEqual(status, 2)
            self.assertEqual(
                train_output.read_text(encoding="utf-8"), "old train\n"
            )
            self.assertEqual(
                [path.name for path in root.glob("*.tmp")], []
            )

    def test_split_directory_target_leaves_both_sides_intact(self):
        # A directory target stages fine beside itself
        # and only fails at rename time: without a
        # preflight the first side landed fresh beside
        # the directory, half-updating the split pair.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = self._write_dataset(root)
            for directory_side in ("train", "holdout"):
                train_output = root / "train.jsonl"
                holdout_output = root / "holdout.jsonl"
                for path in (train_output, holdout_output):
                    if path.is_dir():
                        path.rmdir()
                    elif path.exists():
                        path.unlink()
                train_output.write_text("old train\n", encoding="utf-8")
                holdout_output.write_text("old holdout\n", encoding="utf-8")
                if directory_side == "train":
                    train_output.unlink()
                    train_output.mkdir()
                else:
                    holdout_output.unlink()
                    holdout_output.mkdir()
                status = main(
                    [
                        "split",
                        "--dataset", str(dataset),
                        "--train-output", str(train_output),
                        "--holdout-output", str(holdout_output),
                    ]
                )
                self.assertEqual(status, 2, directory_side)
                if directory_side == "train":
                    self.assertTrue(train_output.is_dir())
                    self.assertEqual(
                        holdout_output.read_text(encoding="utf-8"),
                        "old holdout\n",
                    )
                else:
                    self.assertTrue(holdout_output.is_dir())
                    self.assertEqual(
                        train_output.read_text(encoding="utf-8"),
                        "old train\n",
                    )
                self.assertEqual(
                    [path.name for path in root.glob("*.tmp")], []
                )

    def test_split_nested_output_paths_refuse_before_staging(self):
        # A holdout nested under the train target's own
        # path made staging create a directory where
        # the train file belongs; the rename failed and
        # the stray directory blocked every retry.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = self._write_dataset(root)
            for nested_side in ("holdout", "train"):
                train_output = root / "train.jsonl"
                holdout_output = root / "holdout.jsonl"
                if nested_side == "holdout":
                    holdout_output = train_output / "holdout.jsonl"
                else:
                    train_output = holdout_output / "train.jsonl"
                status = main(
                    [
                        "split",
                        "--dataset", str(dataset),
                        "--train-output", str(train_output),
                        "--holdout-output", str(holdout_output),
                    ]
                )
                self.assertEqual(status, 2, nested_side)
                # Neither side landed and no directory was
                # created at either target path.
                self.assertFalse((root / "train.jsonl").exists())
                self.assertFalse((root / "holdout.jsonl").exists())
                self.assertEqual(
                    [path.name for path in root.glob("*.tmp")], []
                )

    def test_report_output_with_long_name_still_writes(self):
        # A valid report name near the 255-byte filename
        # limit pushed the staging name past the limit,
        # so the write failed on a name the filesystem
        # itself accepts.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / "history.json"
            history.write_text(
                json.dumps({"checkpoints": SelectCheckpointTests.history}),
                encoding="utf-8",
            )
            output = root / ("x" * 250 + ".json")
            status = main(
                [
                    "checkpoint",
                    "--history", str(history),
                    "--output", str(output),
                ]
            )
            self.assertEqual(status, 0)
            decision = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(decision["decision"], "promote")
            self.assertEqual(
                [path.name for path in root.glob("*.tmp")], []
            )

    def test_split_overwrite_keeps_previous_file_permissions(self):
        # Staging files are owner-only, so overwriting a
        # shared split side silently locked other readers
        # out on every rerun: the replaced file's own
        # permission bits must carry onto the fresh side.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = self._write_dataset(root)
            train_output = root / "train.jsonl"
            holdout_output = root / "holdout.jsonl"
            train_output.write_text("old train\n", encoding="utf-8")
            holdout_output.write_text("old holdout\n", encoding="utf-8")
            os.chmod(train_output, 0o644)
            os.chmod(holdout_output, 0o640)
            status = main(
                [
                    "split",
                    "--dataset", str(dataset),
                    "--train-output", str(train_output),
                    "--holdout-output", str(holdout_output),
                ]
            )
            self.assertEqual(status, 0)
            self.assertEqual(
                stat.S_IMODE(train_output.stat().st_mode), 0o644
            )
            self.assertEqual(
                stat.S_IMODE(holdout_output.stat().st_mode), 0o640
            )
            self.assertNotEqual(
                train_output.read_text(encoding="utf-8"), "old train\n"
            )

    def test_split_overwrite_keeps_extended_attributes(self):
        # The atomic rename replaces the whole file, so
        # extended attributes kept on a previous split
        # side vanished on every rerun even though its
        # permissions survive: user attributes must
        # carry onto the fresh side too.
        if not hasattr(os, "setxattr"):
            self.skipTest("extended attributes are unavailable")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = self._write_dataset(root)
            train_output = root / "train.jsonl"
            holdout_output = root / "holdout.jsonl"
            train_output.write_text("old train\n", encoding="utf-8")
            holdout_output.write_text("old holdout\n", encoding="utf-8")
            try:
                os.setxattr(train_output, "user.owner-note", b"keep-train")
                os.setxattr(
                    holdout_output, "user.owner-note", b"keep-holdout"
                )
            except OSError:
                self.skipTest("extended attributes are unavailable")
            status = main(
                [
                    "split",
                    "--dataset", str(dataset),
                    "--train-output", str(train_output),
                    "--holdout-output", str(holdout_output),
                ]
            )
            self.assertEqual(status, 0)
            self.assertEqual(
                os.getxattr(train_output, "user.owner-note"),
                b"keep-train",
            )
            self.assertEqual(
                os.getxattr(holdout_output, "user.owner-note"),
                b"keep-holdout",
            )
            self.assertNotEqual(
                train_output.read_text(encoding="utf-8"), "old train\n"
            )

    def test_fifo_inputs_refuse_instead_of_blocking_forever(self):
        # A FIFO stats as size zero, so it passed every
        # size limit and the read blocked forever
        # waiting for a writer: dataset, mistake log,
        # catalog, records, baseline and history inputs
        # must refuse a non-regular file at once, as
        # the weights loader already refuses a FIFO.
        if not hasattr(os, "mkfifo"):
            self.skipTest("FIFO creation is unavailable")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "input.fifo"
            os.mkfifo(fifo)
            records = root / "records.jsonl"
            records.write_text(
                json.dumps({"intent": "billing", "correct": True}) + "\n",
                encoding="utf-8",
            )
            for argv in (
                ["split", "--dataset", str(fifo),
                 "--train-output", str(root / "train.jsonl"),
                 "--holdout-output", str(root / "holdout.jsonl")],
                ["improve", "--mistakes", str(fifo),
                 "--output", str(root / "improve.json")],
                ["params", "--catalog", str(fifo)],
                ["accuracy", "--records", str(fifo),
                 "--output", str(root / "accuracy.json")],
                ["accuracy", "--records", str(records),
                 "--baseline", str(fifo),
                 "--output", str(root / "accuracy.json")],
                ["checkpoint", "--history", str(fifo)],
            ):
                self.assertEqual(main(argv), 2, argv)
            self.assertFalse((root / "train.jsonl").exists())
            self.assertFalse((root / "accuracy.json").exists())

    def test_failed_rename_rolls_back_the_landed_side(self):
        # Staging both sides first cannot stop a rename
        # itself failing after the first side landed,
        # which left the pair half-updated: a backup of
        # each previous target must restore it (or remove
        # a side that did not exist before).
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_output = root / "train.jsonl"
            holdout_output = root / "holdout.jsonl"
            holdout_output.write_text("old holdout\n", encoding="utf-8")
            real_replace = os.replace
            failed = []

            def flaky_replace(source, destination):
                if Path(destination) == holdout_output and not failed:
                    failed.append(destination)
                    raise OSError("simulated rename failure")
                return real_replace(source, destination)

            for first_text in ("old train\n", None):
                failed.clear()
                if first_text is None:
                    train_output.unlink()
                else:
                    train_output.write_text(first_text, encoding="utf-8")
                with mock.patch(
                    "gravion_trainner.cli.os.replace", flaky_replace
                ):
                    with self.assertRaises(OSError):
                        _write_texts_atomically(
                            [
                                (train_output, "new train\n"),
                                (holdout_output, "new holdout\n"),
                            ]
                        )
                if first_text is None:
                    self.assertFalse(train_output.exists())
                else:
                    self.assertEqual(
                        train_output.read_text(encoding="utf-8"),
                        first_text,
                    )
                self.assertEqual(
                    holdout_output.read_text(encoding="utf-8"),
                    "old holdout\n",
                )
                self.assertEqual(
                    [path.name for path in root.glob("*.tmp")], []
                )

    def test_failed_atomic_write_removes_directories_it_created(self):
        # Regression: staging created the first target's
        # new parent directories, then staging the second
        # target failed (its parent is a file), and the
        # empty directory tree stayed behind looking like
        # output that had landed. Rollback must remove
        # the directories it created, while a pre-existing
        # directory and its contents stay untouched.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            blocker = root / "blocker"
            blocker.write_text("x", encoding="utf-8")
            keep = root / "keep"
            keep.mkdir()
            (keep / "note.txt").write_text("keep\n", encoding="utf-8")
            with self.assertRaises(OSError):
                _write_texts_atomically(
                    [
                        (root / "fresh" / "nested" / "train.jsonl",
                         "new train\n"),
                        (blocker / "holdout.jsonl", "new holdout\n"),
                    ]
                )
            self.assertFalse((root / "fresh").exists())
            self.assertEqual(
                (keep / "note.txt").read_text(encoding="utf-8"),
                "keep\n",
            )
            self.assertEqual(blocker.read_text(encoding="utf-8"), "x")
            # A successful write still creates its parents.
            _write_texts_atomically(
                [(root / "fresh" / "train.jsonl", "new train\n")]
            )
            self.assertEqual(
                (root / "fresh" / "train.jsonl").read_text(
                    encoding="utf-8"
                ),
                "new train\n",
            )

    def test_atomic_write_refuses_hardlinked_output(self):
        # Regression: overwriting a report that had a
        # second hard link replaced only this name, so
        # the other path silently kept the stale report
        # while this one updated and the pair diverged.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "report.json"
            output.write_text("old\n", encoding="utf-8")
            alias = root / "alias.json"
            try:
                os.link(output, alias)
            except OSError:
                self.skipTest("hard links unavailable")
            with self.assertRaisesRegex(ValueError, "hard links"):
                _write_texts_atomically([(output, "new\n")])
            self.assertEqual(
                output.read_text(encoding="utf-8"), "old\n"
            )
            self.assertTrue(os.path.samefile(output, alias))
            self.assertEqual(
                [path.name for path in root.glob("*.tmp")], []
            )
            # A symlink to the hardlinked file is fine:
            # the rename replaces the link itself and the
            # linked file keeps its content.
            link = root / "link.json"
            try:
                os.symlink(output, link)
            except OSError:
                self.skipTest("symlinks unavailable")
            _write_texts_atomically([(link, "new\n")])
            self.assertFalse(link.is_symlink())
            self.assertEqual(link.read_text(encoding="utf-8"), "new\n")
            self.assertEqual(
                output.read_text(encoding="utf-8"), "old\n"
            )

    def test_atomic_write_accepts_non_utf8_output_name(self):
        # Regression: a report path whose name is not
        # valid UTF-8 arrives surrogate-escaped from the
        # OS, and the staging prefix encoded it as plain
        # UTF-8, refusing a path the filesystem accepts
        # with a raw codec error. The write, an overwrite
        # (which stages a backup too) and the CLI report
        # must all land under the exact byte name.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = os.fsdecode(b"report-\xff.json")
            output = root / name
            _write_texts_atomically([(output, "first\n")])
            _write_texts_atomically([(output, "second\n")])
            self.assertEqual(
                output.read_text(encoding="utf-8"), "second\n"
            )
            self.assertEqual(
                sorted(os.listdir(os.fsencode(root))),
                [b"report-\xff.json"],
            )
            mistakes = root / "mistakes.jsonl"
            mistakes.write_text(
                '{"prompt": "p", "rejected": "r",'
                ' "corrected": "c", "route": "unknown"}\n',
                encoding="utf-8",
            )
            cli_output = root / os.fsdecode(b"cli-\xfe.json")
            self.assertEqual(
                main(
                    [
                        "improve",
                        "--mistakes",
                        str(mistakes),
                        "--output",
                        str(cli_output),
                    ]
                ),
                0,
            )
            self.assertTrue(cli_output.is_file())

    def test_report_commands_refuse_to_overwrite_their_input(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = self._write_dataset(root)
            before = dataset.read_text(encoding="utf-8")
            # evaluate/dialogue guard before any client
            # work, so no network is touched here.
            for argv in (
                ["evaluate", "--dataset", str(dataset),
                 "--output", str(dataset)],
                ["dialogue", "--dataset", str(dataset),
                 "--output", str(dataset),
                 "--model-a", "a", "--model-b", "b"],
                ["improve", "--mistakes", str(dataset),
                 "--output", str(dataset)],
                ["accuracy", "--records", str(dataset),
                 "--output", str(dataset)],
                ["checkpoint", "--history", str(dataset),
                 "--output", str(dataset)],
                ["params", "--weights", str(dataset),
                 "--output", str(dataset)],
                ["private-demo", "--source", str(dataset),
                 "--output", str(dataset)],
            ):
                self.assertEqual(main(argv), 2, argv)
                self.assertEqual(
                    dataset.read_text(encoding="utf-8"), before, argv
                )

    def test_private_demo_refuses_output_inside_source_directory(self):
        # The source is a label-folder directory: an
        # output on a training document destroys it, and
        # a fresh report inside the tree would train as a
        # document of its folder's label on the next run.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "data"
            for label in ("cat", "dog"):
                (source / label).mkdir(parents=True)
                for index in range(4):
                    (source / label / f"{index}.txt").write_text(
                        f"{label} document {index} about {label}s\n",
                        encoding="utf-8",
                    )
            victim = source / "cat" / "0.txt"
            before = victim.read_text(encoding="utf-8")
            for output in (victim, source / "cat" / "report.json",
                           source / "report.json"):
                status = main(
                    ["private-demo", "--source", str(source),
                     "--output", str(output)]
                )
                self.assertEqual(status, 2, output)
            self.assertEqual(victim.read_text(encoding="utf-8"), before)
            self.assertFalse((source / "cat" / "report.json").exists())
            self.assertFalse((source / "report.json").exists())

    def test_private_demo_refuses_symlink_output_inside_source(self):
        # A final symlink inside the source pointing
        # outside resolved outside the tree, so the
        # guard passed -- then the atomic rename
        # replaced the link itself and the report landed
        # inside the tree as a training document.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "data"
            for label in ("cat", "dog"):
                (source / label).mkdir(parents=True)
                for index in range(4):
                    (source / label / f"{index}.txt").write_text(
                        f"{label} document {index} about {label}s\n",
                        encoding="utf-8",
                    )
            outside = root / "outside.json"
            outside.write_text("outside\n", encoding="utf-8")
            output = source / "cat" / "report.json"
            try:
                os.symlink(outside, output)
            except OSError:
                self.skipTest("symlink creation is unavailable")
            status = main(
                ["private-demo", "--source", str(source),
                 "--output", str(output)]
            )
            self.assertEqual(status, 2)
            self.assertTrue(output.is_symlink())
            self.assertEqual(
                outside.read_text(encoding="utf-8"), "outside\n"
            )

    def test_checkpoint_command_reports_rollback(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / "history.json"
            history.write_text(
                json.dumps({"checkpoints": SelectCheckpointTests.history}),
                encoding="utf-8",
            )
            output = root / "decision.json"
            status = main(
                [
                    "checkpoint",
                    "--history", str(history),
                    "--current", "ckpt-3",
                    "--output", str(output),
                ]
            )
            self.assertEqual(status, 0)
            decision = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(decision["decision"], "rollback")
            self.assertEqual(decision["selected"], "ckpt-2")

    def test_blank_rendering_checkpoint_names_are_refused(self):
        for bad in ("\u3164", "\u2800", "ckpt\ufe0f", "ckpt\u3164"):
            with self.assertRaisesRegex(
                ValueError, "name must not contain blank-rendering"
            ):
                select_checkpoint(
                    [{"name": bad, "holdout_score": 0.9,
                      "tests_passed": True}]
                )
            with self.assertRaisesRegex(
                ValueError, "current must not contain blank-rendering"
            ):
                select_checkpoint(
                    [{"name": "ckpt-1", "holdout_score": 0.9,
                      "tests_passed": True}],
                    current=bad,
                )
        # A clean hyphenated name still promotes.
        decision = select_checkpoint(
            [{"name": "ckpt-1", "holdout_score": 0.9,
              "tests_passed": True}]
        )
        self.assertEqual(decision["selected"], "ckpt-1")

    def test_blank_rendering_case_ids_are_refused_in_holdout(self):
        clean = EvalCase(
            case_id="c2", prompt="beta two",
            expected_contains=["beta"], intent="chat",
        )
        for bad in ("\u3164", "\u2800", "c\ufe0f1", "c\u31641"):
            held = EvalCase(
                case_id=bad, prompt="alpha one",
                expected_contains=["alpha"], intent="chat",
            )
            with self.assertRaisesRegex(
                ValueError, "case id must not contain blank-rendering"
            ):
                stratified_holdout_split([held, clean])
            with self.assertRaisesRegex(
                ValueError, "case id must not contain blank-rendering"
            ):
                check_split_leakage([held], [clean])
        # Clean ids still split and check clean.
        train, holdout, report = stratified_holdout_split(
            [
                EvalCase(
                    case_id="c1", prompt="alpha one",
                    expected_contains=["alpha"], intent="chat",
                ),
                clean,
            ]
        )
        self.assertEqual(report["total"], 2)
        self.assertEqual(check_split_leakage(train, holdout), [])

    def test_unassigned_and_orphan_mark_case_ids_are_refused_in_holdout(self):
        # Regression: the loader and dedupe refuse a
        # case id carrying an unassigned, private-use
        # or orphan-mark character, but the holdout
        # split and leakage check keyed cases on such
        # an id silently, naming a case that shows as
        # a box, blank or placeholder in listings.
        clean = EvalCase(
            case_id="c2", prompt="beta two",
            expected_contains=["beta"], intent="chat",
        )
        for bad, verdict in (
            ("c\u03781", "unassigned or private-use"),
            ("c\ue0001", "unassigned or private-use"),
            ("c\ufdd01", "unassigned or private-use"),
            ("\u0301c1", "orphan combining marks"),
            ("c-\u03011", "orphan combining marks"),
        ):
            held = EvalCase(
                case_id=bad, prompt="alpha one",
                expected_contains=["alpha"], intent="chat",
            )
            with self.assertRaisesRegex(ValueError, verdict):
                stratified_holdout_split([held, clean])
            with self.assertRaisesRegex(ValueError, verdict):
                check_split_leakage([held], [clean])
        # Real unicode ids, a mark riding on its
        # letter included, still split and check.
        hindi = EvalCase(
            case_id="हिंदी-1", prompt="alpha one",
            expected_contains=["alpha"], intent="chat",
        )
        train, holdout, report = stratified_holdout_split([hindi, clean])
        self.assertEqual(report["total"], 2)
        self.assertEqual(check_split_leakage(train, holdout), [])

    def test_new_api_is_exported(self):
        for name in (
            "stratified_holdout_split",
            "check_split_leakage",
            "select_checkpoint",
            "gravion_responder",
            "load_gravion_responder",
            "GravionLocalError",
        ):
            self.assertIn(name, gravion_trainner.__all__)
            self.assertTrue(hasattr(gravion_trainner, name))


if __name__ == "__main__":
    unittest.main()
