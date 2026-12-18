"""Private-data demo tests. By Priyanshu Kumar Thakur."""
import json
import tempfile
import unittest
from pathlib import Path

from gravion_trainner.private_data import (
    PrivateClassifier,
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

    def test_devanagari_documents_route_by_content(self):
        # Regression: ASCII-only tokenising gave Hindi documents an
        # empty feature set, so routing fell back to the prior.
        billing_hi = [
            "मेरा बिल दो बार कट गया है कृपया रिफंड करें",
            "चालान की राशि गलत है बिल सुधार चाहिए",
            "भुगतान दो बार हुआ रिफंड कब मिलेगा",
            "बिल में अतिरिक्त शुल्क जुड़ा है हटाएं",
            "रसीद नहीं मिली भुगतान का प्रमाण भेजें",
            "कीमत बढ़ गई बिना सूचना बिल अधिक आया",
            "छूट लागू नहीं हुई कुल राशि गलत है",
            "कार्ड से राशि कटी लेकिन रसीद नहीं आई",
        ]
        support_hi = [
            "पासवर्ड भूल गया लॉगिन नहीं हो रहा मदद करें",
            "खाता बंद हो गया प्रवेश नहीं मिल रहा",
            "लॉगिन पृष्ठ पर त्रुटि आ रही है",
            "पासवर्ड बदलने के बाद खाता खुल नहीं रहा",
            "प्रवेश कोड नहीं आया ईमेल जांचें",
            "खाता पुनः खोलने में सहायता चाहिए",
            "सही पासवर्ड पर भी लॉगिन असफल है",
            "पहचान सत्यापन बार बार असफल हो रहा",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            _write_jsonl(source, {"billing": billing_hi,
                                  "support": support_hi})
            report = train_private_demo(source)
            self.assertGreater(report["after"]["accuracy"],
                               report["before"]["accuracy"])
            # Small 16-document sample; measured 0.75 on this split.
            self.assertGreaterEqual(report["after"]["accuracy"], 0.75)

    def test_csv_spaced_and_cased_headers_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.csv"
            rows = [" Text , LABEL "]
            rows += [f'"{text}",support' for text in SUPPORT]
            rows += [f'"{text}",billing' for text in BILLING]
            source.write_text("\n".join(rows), encoding="utf-8")
            documents = load_private_documents(source)
            self.assertEqual(len(documents), 16)

    def test_untrained_predict_raises_instead_of_empty_label(self):
        with self.assertRaisesRegex(PrivateDataError, "not been trained"):
            PrivateClassifier().predict("anything")

    def test_composed_and_decomposed_accents_route_the_same(self):
        # Regression: "café" composed vs "cafe" + combining acute
        # produced different tokens, so a document pasted from a
        # source using decomposed accents missed its own features.
        model = PrivateClassifier().fit([
            {"text": "caf\u00e9 bill refund payment", "label": "billing"},
            {"text": "caf\u00e9 invoice charge payment", "label": "billing"},
            {"text": "password login reset account", "label": "account"},
            {"text": "login password help account", "label": "account"},
        ])
        self.assertEqual(model.predict("caf\u00e9 bill"), "billing")
        self.assertEqual(model.predict("cafe\u0301 bill"), "billing")

    def test_empty_text_predict_raises_instead_of_prior_label(self):
        # Regression: empty/punctuation-only input silently returned
        # the class-prior label as if it were a routing decision.
        model = PrivateClassifier().fit([
            {"text": "refund bill payment", "label": "billing"},
            {"text": "refund invoice payment", "label": "billing"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ])
        for empty in ("", "   ", "!!! ???", None):
            with self.assertRaisesRegex(PrivateDataError, "no usable words"):
                model.predict(empty)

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
