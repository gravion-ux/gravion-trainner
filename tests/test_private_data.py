"""Private-data demo tests. By Priyanshu Kumar Thakur."""
import json
import tempfile
import unittest
from pathlib import Path

from gravion_trainner.private_data import (
    PrivateDataError,
    load_private_documents,
    train_private_demo,
)

SUPPORT = [
    "my login password reset link never arrived in email",
    "cannot sign in account locked after password change",
    "reset password email missing check spam folder please",
    "login page shows error when entering correct password",
    "forgot password and recovery email is not coming",
    "account access blocked need password reset help",
    "sign in fails every time with invalid credentials message",
    "password reset token expired before I could use it",
]
BILLING = [
    "invoice amount charged twice on my credit card",
    "refund for duplicate payment on last month invoice",
    "billing cycle changed and price increased without notice",
    "need tax invoice copy for annual subscription payment",
    "card declined but subscription renewed charge pending",
    "discount coupon not applied to checkout total price",
    "payment receipt missing for yearly plan purchase",
    "upgrade plan prorated charge calculation looks wrong",
]
SHIPPING = [
    "parcel delivery delayed courier tracking not updating",
    "package arrived damaged box crushed during transit",
    "wrong address on shipment need delivery change",
    "order dispatched but courier has not picked parcel",
    "delivery agent marked delivered package never received",
    "international shipping customs delay on my parcel",
    "return pickup scheduled courier did not arrive",
    "tracking number invalid for dispatched order shipment",
]


def _write_jsonl(path, groups):
    lines = []
    for label, texts in groups.items():
        for text in texts:
            lines.append(json.dumps({"text": text, "label": label}))
    path.write_text("\n".join(lines), encoding="utf-8")


class PrivateDataTests(unittest.TestCase):
    def test_demo_beats_majority_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            _write_jsonl(source, {"support": SUPPORT, "billing": BILLING,
                                  "shipping": SHIPPING})
            report = train_private_demo(source)
            self.assertFalse(report["network_used"])
            self.assertTrue(report["data_stays_local"])
            self.assertEqual(report["documents"], 24)
            self.assertGreater(report["after"]["accuracy"],
                               report["before"]["accuracy"])
            self.assertGreaterEqual(report["after"]["accuracy"], 0.8)
            self.assertIn("not a free-text", report["honest_limits"])
            self.assertGreater(report["weights"]["parameters"], 0)

    def test_folder_of_label_subfolders(self):
        with tempfile.TemporaryDirectory() as tmp:
            for label, texts in {"support": SUPPORT, "billing": BILLING}.items():
                folder = Path(tmp) / label
                folder.mkdir()
                for index, text in enumerate(texts):
                    (folder / f"doc{index}.txt").write_text(text, encoding="utf-8")
            documents = load_private_documents(tmp)
            self.assertEqual(len(documents), 16)

    def test_single_label_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            _write_jsonl(source, {"only": SUPPORT})
            with self.assertRaises(PrivateDataError):
                load_private_documents(source)

    def test_thin_label_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            _write_jsonl(source, {"support": SUPPORT, "billing": BILLING[:1]})
            with self.assertRaises(PrivateDataError):
                load_private_documents(source)

    def test_bad_jsonl_line_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text('{"text": "x", "label": "a"}\nnot json\n',
                              encoding="utf-8")
            with self.assertRaisesRegex(PrivateDataError, "line 2"):
                load_private_documents(source)

    def test_deterministic_same_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            _write_jsonl(source, {"support": SUPPORT, "billing": BILLING,
                                  "shipping": SHIPPING})
            first = train_private_demo(source, seed=7)
            second = train_private_demo(source, seed=7)
            self.assertEqual(first["after"], second["after"])
            self.assertEqual(first["holdout_documents"],
                             second["holdout_documents"])


if __name__ == "__main__":
    unittest.main()
