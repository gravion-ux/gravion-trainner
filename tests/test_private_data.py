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

    def test_fullwidth_text_routes_same_as_ascii(self):
        # Regression: fullwidth Latin/digits (common from CJK input
        # methods) tokenised as unrelated features, so a document
        # typed fullwidth matched nothing it trained on in ASCII,
        # and the reverse.
        model = PrivateClassifier().fit([
            {"text": "hello invoice 123 payment", "label": "billing"},
            {"text": "hello refund 123 charge", "label": "billing"},
            {"text": "password login reset account", "label": "account"},
            {"text": "login password help account", "label": "account"},
        ])
        self.assertEqual(model.predict("ｈｅｌｌｏ １２３"), "billing")
        self.assertEqual(model.predict("ＨＥＬＬＯ ＩＮＶＯＩＣＥ"), "billing")
        # A fullwidth underscore stays a separator, as ASCII "_".
        self.assertEqual(model.predict("ｈｅｌｌｏ＿ｉｎｖｏｉｃｅ"), "billing")
        fullwidth = PrivateClassifier().fit([
            {"text": "ｈｅｌｌｏ ｉｎｖｏｉｃｅ １２３", "label": "billing"},
            {"text": "ｈｅｌｌｏ ｒｅｆｕｎｄ １２３", "label": "billing"},
            {"text": "password login reset account", "label": "account"},
            {"text": "login password help account", "label": "account"},
        ])
        self.assertEqual(fullwidth.predict("hello 123"), "billing")
        # Fullwidth punctuation alone is still no usable words.
        with self.assertRaisesRegex(PrivateDataError, "no usable words"):
            model.predict("！！！")

    def test_dotted_capital_i_routes_same_as_plain_i(self):
        # Regression: "İ" casefolds to "i" + combining dot above,
        # which split "İstanbul" into "i" + "stanbul" at fit time,
        # so "istanbul" at predict time matched no trained word.
        model = PrivateClassifier().fit([
            {"text": "\u0130stanbul travel guide", "label": "travel"},
            {"text": "\u0130stanbul hotels travel", "label": "travel"},
            {"text": "rocket moon orbit launch", "label": "space"},
            {"text": "moon rocket orbit station", "label": "space"},
        ])
        for spelling in ("istanbul", "Istanbul", "ISTANBUL",
                         "\u0130STANBUL", "i\u0307stanbul"):
            self.assertEqual(model.predict(spelling), "travel", spelling)
        plain = PrivateClassifier().fit([
            {"text": "istanbul travel guide", "label": "travel"},
            {"text": "istanbul hotels travel", "label": "travel"},
            {"text": "rocket moon orbit launch", "label": "space"},
            {"text": "moon rocket orbit station", "label": "space"},
        ])
        self.assertEqual(plain.predict("\u0130stanbul"), "travel")
        # Dotless "ı" is a different letter and must not merge.
        dotless = PrivateClassifier().fit([
            {"text": "\u0131stanbul travel guide", "label": "travel"},
            {"text": "\u0131stanbul hotels travel", "label": "travel"},
            {"text": "rocket moon orbit launch", "label": "space"},
            {"text": "moon rocket orbit station", "label": "space"},
        ])
        with self.assertRaisesRegex(PrivateDataError, "no words"):
            dotless.predict("istanbul")

    def test_label_case_and_fullwidth_variants_merge(self):
        # Regression: "Billing", "billing" and fullwidth
        # "ｂｉｌｌｉｎｇ" were three distinct labels, so loading
        # rejected the data as thin-labelled and fit() split one
        # class's evidence across phantom labels.
        docs = [
            {"text": "refund invoice payment", "label": "Billing"},
            {"text": "refund charge payment", "label": "billing"},
            {"text": "invoice bill payment", "label": "ｂｉｌｌｉｎｇ"},
            {"text": "password login reset", "label": "Account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"billing", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"billing": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"), "billing")
        # Doubled internal spaces are the same label too, while
        # accents stay distinct classes.
        spaced = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "customer  support"},
            {"text": "refund charge payment",
             "label": "Customer Support"},
            {"text": "caf\u00e9 menu today", "label": "Caf\u00e9"},
            {"text": "cafe menu today", "label": "Cafe"},
        ])
        self.assertEqual(dict(spaced.label_counts),
                         {"customer support": 2, "caf\u00e9": 1,
                          "cafe": 1})
        # A label of only invisible joiners is no label at all.
        with self.assertRaisesRegex(PrivateDataError, "label"):
            PrivateClassifier().fit(
                [{"text": "refund invoice", "label": "\u200b\u00ad"}]
            )

    def test_zero_width_and_soft_hyphen_do_not_split_words(self):
        # Regression: a zero-width space or soft hyphen inside a
        # word (common from copy-paste and word processors) split
        # "hello" into "hel" + "lo", so the document matched no
        # trained word at predict time, and vice versa at fit time.
        model = PrivateClassifier().fit([
            {"text": "hello invoice payment", "label": "billing"},
            {"text": "hello refund charge", "label": "billing"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ])
        for spelling in ("hel\u200blo", "hel\u00adlo",
                         "hel\u2060lo", "hel\ufefflo"):
            self.assertEqual(model.predict(spelling), "billing",
                             repr(spelling))
        pasted = PrivateClassifier().fit([
            {"text": "hel\u200blo invoice payment", "label": "billing"},
            {"text": "hel\u00adlo refund charge", "label": "billing"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ])
        self.assertEqual(pasted.predict("hello"), "billing")
        # Zero-width non-joiner changes meaning in some scripts
        # and must not be silently removed.
        with self.assertRaisesRegex(PrivateDataError, "no words"):
            model.predict("hel\u200clo")

    def test_label_separator_variants_merge(self):
        # Regression: "customer_support" (folder name),
        # "customer-support" (spreadsheet) and "customer support"
        # (prose) were three distinct labels, splitting one class
        # across phantom labels the way case variants did.
        docs = [
            {"text": "refund invoice payment",
             "label": "customer_support"},
            {"text": "refund charge payment",
             "label": "customer-support"},
            {"text": "invoice bill payment",
             "label": "Customer Support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled separators and edge separators fold too,
        # a joined spelling stays distinct, and a label of only
        # separators is no label at all.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "-customer_- support-"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co-op"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1})
        with self.assertRaisesRegex(PrivateDataError, "label"):
            PrivateClassifier().fit(
                [{"text": "refund invoice", "label": "_-_"}]
            )

    def test_label_unicode_dash_variants_merge(self):
        # Regression: a word processor autocorrects the hyphen
        # in "customer-support" to a Unicode dash (or a
        # spreadsheet pastes U+2212 minus), and each dash loaded
        # as its own label, splitting one class across phantom
        # labels the way the ASCII separator variants did.
        dashes = ("\u2010", "\u2011", "\u2012", "\u2013",
                  "\u2014", "\u2015", "\u2212")
        docs = [
            {"text": f"refund invoice payment {index}",
             "label": f"customer{dash}support"}
            for index, dash in enumerate(dashes)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": len(dashes),
                          "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # A label of only Unicode dashes is no label at all,
        # and accents still stay distinct.
        with self.assertRaisesRegex(PrivateDataError, "label"):
            PrivateClassifier().fit(
                [{"text": "refund invoice", "label": "\u2014\u2013"}]
            )
        accented = PrivateClassifier().fit([
            {"text": "cafe menu today", "label": "café\u2014bar"},
            {"text": "cafe menu tomorrow", "label": "cafe-bar"},
        ])
        self.assertEqual(dict(accented.label_counts),
                         {"café bar": 1, "cafe bar": 1})

    def test_label_dot_and_slash_separators_merge(self):
        # Regression: "customer.support" (config key) and
        # "customer/support" (path) loaded as labels distinct
        # from "customer support", splitting one class across
        # phantom labels the way underscore/hyphen variants did.
        docs = [
            {"text": "refund invoice payment",
             "label": "customer.support"},
            {"text": "refund charge payment",
             "label": "customer/support"},
            {"text": "invoice bill payment",
             "label": "Customer Support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge dot/slash separators fold too, a
        # joined spelling stays distinct, accents stay distinct,
        # and a label of only dot/slash separators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "./customer./support/."},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co/op"},
            {"text": "cafe menu friday", "label": "café.bar"},
            {"text": "cafe menu saturday", "label": "cafe.bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("...", "///", "./."):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_colon_pipe_backslash_separators_merge(self):
        # Regression: "customer:support" (namespaced key),
        # "customer|support" (delimited export) and
        # "customer\support" (Windows path) loaded as labels
        # distinct from "customer support", splitting one class
        # across phantom labels the way dot/slash variants did.
        # Their fullwidth forms fold to the same ASCII
        # separators under NFKC, so they merge too.
        docs = [
            {"text": "refund invoice payment",
             "label": "customer:support"},
            {"text": "refund charge payment",
             "label": "customer|support"},
            {"text": "invoice bill payment",
             "label": "customer\\support"},
            {"text": "payment refund invoice",
             "label": "customer\uff1asupport"},
            {"text": "charge refund bill",
             "label": "customer\uff5csupport"},
            {"text": "bill invoice charge",
             "label": "customer\uff3csupport"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and a
        # label of only colon/pipe/backslash is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": ":|customer::|support\\:"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co|op"},
            {"text": "cafe menu friday", "label": "café:bar"},
            {"text": "cafe menu saturday", "label": "cafe:bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in (":::", "|||", "\\\\\\", ":|\\"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_unicode_slash_and_dot_separators_merge(self):
        # Regression: fraction slash U+2044 and division slash
        # U+2215 pasted for "/", and middle dot U+00B7 and
        # bullet U+2022 typed for "." in menus and lists, each
        # loaded as its own label distinct from
        # "customer support", splitting one class across
        # phantom labels the way ASCII slash/dot variants did.
        separators = ("\u2044", "\u2215", "\u00b7", "\u2022")
        docs = [
            {"text": f"refund invoice payment {index}",
             "label": f"customer{separator}support"}
            for index, separator in enumerate(separators)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": len(separators),
                          "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # A label of only these separators is no label at all,
        # a joined spelling stays distinct, and accents still
        # stay distinct.
        for label in ("\u2044\u2044", "\u2215\u2215",
                      "\u00b7\u00b7", "\u2022\u2022",
                      "\u2044\u00b7\u2022"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )
        accented = PrivateClassifier().fit([
            {"text": "cafe menu today", "label": "café\u00b7bar"},
            {"text": "cafe menu tomorrow", "label": "cafe\u2022bar"},
            {"text": "cafe menu friday", "label": "coop"},
            {"text": "cafe menu saturday", "label": "co\u2044op"},
        ])
        self.assertEqual(dict(accented.label_counts),
                         {"café bar": 1, "cafe bar": 1,
                          "coop": 1, "co op": 1})

    def test_label_semicolon_comma_separators_merge(self):
        # Regression: "customer;support" (semicolon-delimited
        # export) and "customer,support" (comma list) loaded as
        # labels distinct from "customer support", splitting one
        # class across phantom labels the way colon/pipe
        # variants did. Their fullwidth and small forms fold to
        # the same ASCII separators under NFKC, so they merge
        # too.
        docs = [
            {"text": "refund invoice payment",
             "label": "customer;support"},
            {"text": "refund charge payment",
             "label": "customer,support"},
            {"text": "invoice bill payment",
             "label": "customer\uff1bsupport"},
            {"text": "payment refund invoice",
             "label": "customer\uff0csupport"},
            {"text": "charge refund bill",
             "label": "customer\ufe54support"},
            {"text": "bill invoice charge",
             "label": "customer\ufe50support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and a
        # label of only semicolons/commas is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": ";,customer;;,support,;"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co;op"},
            {"text": "cafe menu friday", "label": "café;bar"},
            {"text": "cafe menu saturday", "label": "cafe,bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in (";;;", ",,,", ";,;", "\uff1b\uff0c"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_unicode_dot_bullet_lookalikes_merge(self):
        # Regression: katakana middle dot U+30FB, hyphenation
        # point U+2027, triangular bullet U+2023 and hyphen
        # bullet U+2043, typed for "." or a bullet in menus and
        # lists, each loaded as its own label distinct from
        # "customer support", splitting one class across
        # phantom labels the way middle-dot/bullet variants
        # did. The halfwidth katakana middle dot U+FF65 folds
        # to U+30FB under NFKC, so it merges too.
        separators = ("\u30fb", "\uff65", "\u2027",
                      "\u2023", "\u2043")
        docs = [
            {"text": f"refund invoice payment {index}",
             "label": f"customer{separator}support"}
            for index, separator in enumerate(separators)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": len(separators),
                          "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # A label of only these separators is no label at all,
        # a joined spelling stays distinct, and accents still
        # stay distinct.
        for label in ("\u30fb\u30fb", "\uff65\uff65",
                      "\u2027\u2027", "\u2023\u2023",
                      "\u2043\u2043", "\u30fb\u2027\u2023"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )
        accented = PrivateClassifier().fit([
            {"text": "cafe menu today", "label": "café\u30fbbar"},
            {"text": "cafe menu tomorrow", "label": "cafe\u2023bar"},
            {"text": "cafe menu friday", "label": "coop"},
            {"text": "cafe menu saturday", "label": "co\u2043op"},
        ])
        self.assertEqual(dict(accented.label_counts),
                         {"café bar": 1, "cafe bar": 1,
                          "coop": 1, "co op": 1})

    def test_label_plus_ampersand_separators_merge(self):
        # Regression: "customer+support" (URL/tag spelling)
        # and "customer&support" (prose team name) loaded as
        # labels distinct from "customer support", splitting
        # one class across phantom labels the way semicolon/
        # comma variants did. Their fullwidth forms fold to
        # the same ASCII separators under NFKC, so they merge
        # too.
        docs = [
            {"text": "refund invoice payment",
             "label": "customer+support"},
            {"text": "refund charge payment",
             "label": "customer&support"},
            {"text": "invoice bill payment",
             "label": "customer\uff0bsupport"},
            {"text": "payment refund invoice",
             "label": "customer\uff06support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only plus/ampersand is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "+&customer++&support&+"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co+op"},
            {"text": "cafe menu friday", "label": "café&bar"},
            {"text": "cafe menu saturday", "label": "cafe+bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("+++", "&&&", "+&+", "\uff0b\uff06"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_at_hash_separators_merge(self):
        # Regression: "customer@support" (handle spelling)
        # and "customer#support" (channel/tag spelling)
        # loaded as labels distinct from "customer support",
        # splitting one class across phantom labels the way
        # plus/ampersand variants did. Their fullwidth forms
        # fold to the same ASCII separators under NFKC, so
        # they merge too.
        docs = [
            {"text": "refund invoice payment",
             "label": "customer@support"},
            {"text": "refund charge payment",
             "label": "customer#support"},
            {"text": "invoice bill payment",
             "label": "customer\uff20support"},
            {"text": "payment refund invoice",
             "label": "customer\uff03support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only at-sign/hash is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "@#customer@@#support#@"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co@op"},
            {"text": "cafe menu friday", "label": "café#bar"},
            {"text": "cafe menu saturday", "label": "cafe@bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("@@@", "###", "@#@", "\uff20\uff03"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_slash_lookalike_separators_merge(self):
        # Regression: slash look-alikes pasted from maths and
        # box-drawing text (set minus U+2216, reverse solidus
        # operator U+29F5, solidus with overbar U+29F6, reverse
        # solidus with horizontal stroke U+29F7, big solidus
        # U+29F8, big reverse solidus U+29F9, box diagonal
        # U+2571) loaded as labels distinct from
        # "customer support", splitting one class across
        # phantom labels the way fraction/division slash did.
        seps = ["\u2216", "\u29f5", "\u29f6", "\u29f7",
                "\u29f8", "\u29f9", "\u2571"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 7, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only slash look-alikes is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2216\u29f8customer\u29f5\u29f9support\u2571"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u29f6op"},
            {"text": "cafe menu friday", "label": "café\u29f7bar"},
            {"text": "cafe menu saturday", "label": "cafe\u2216bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u2216\u2216\u2216", "\u29f8\u29f5",
                      "\u2571\u29f9\u29f6"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_ascii_joiner_separators_merge(self):
        # Regression: the remaining ASCII joiners of paths,
        # tags and key spellings (tilde, asterisk, equals,
        # percent, dollar, exclamation, question mark, caret)
        # loaded as labels distinct from "customer support",
        # splitting one class across phantom labels the way
        # plus/ampersand and at-sign/hash variants did. Their
        # fullwidth forms fold to the same ASCII joiners
        # under NFKC, so they merge too.
        seps = ["~", "*", "=", "%", "$", "!", "?", "^"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "invoice bill payment",
             "label": "customer\uff5esupport"},
            {"text": "payment refund invoice",
             "label": "customer\uff1dsupport"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 10, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only ASCII joiners is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "~*customer==%%support$!?^"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co~op"},
            {"text": "cafe menu friday", "label": "café=bar"},
            {"text": "cafe menu saturday", "label": "cafe%bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("~~~", "***", "=%$!?^", "\uff5e\uff1d"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_quote_bracket_separators_merge(self):
        # Regression: quotes and brackets wrapping or joining a
        # label (ASCII apostrophe/quotation/grave, round, square,
        # curly and angle brackets, curly and low-9 quotation
        # marks, single/double angle quotation marks, prime and
        # double prime) loaded as labels distinct from
        # "customer support", splitting one class across phantom
        # labels. Fullwidth brackets fold to ASCII under NFKC,
        # so they merge too.
        seps = ["'", '"', "`", "(", ")", "[", "]", "{", "}",
                "<", ">", "\u2018", "\u2019", "\u201c", "\u201d",
                "\u201a", "\u201e", "\u201b", "\u201f", "\u2039",
                "\u203a", "\u00ab", "\u00bb", "\u2032", "\u2033"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "invoice bill payment",
             "label": "customer\uff08support"},
            {"text": "payment refund invoice",
             "label": "\u201ccustomer support\u201d"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 27, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only quotes/brackets is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2018(customer)[support]\u2019"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co'op"},
            {"text": "cafe menu friday", "label": "café<bar>"},
            {"text": "cafe menu saturday", "label": "cafe[bar]"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("'" * 3, '"' * 3, "([{}])<>",
                      "\u201c\u201d\u00ab\u00bb", "\uff08\uff09"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_joiner_lookalike_separators_merge(self):
        # Regression: look-alikes of already-folded joiners
        # (rule-delayed U+29F4 and mathematical rising diagonal
        # U+27CB for slash, caret insertion point U+2041 for
        # caret, triple plus U+29FB for plus) loaded as labels
        # distinct from "customer support", splitting one class
        # across phantom labels.
        seps = ["\u29f4", "\u2041", "\u27cb", "\u29fb"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these look-alikes is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u29f4customer\u2041\u27cbsupport\u29fb"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u29fbop"},
            {"text": "cafe menu friday", "label": "café\u27cbbar"},
            {"text": "cafe menu saturday", "label": "cafe\u29f4bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u29f4\u29f4\u29f4", "\u2041\u27cb",
                      "\u29fb\u29f4\u2041"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_operator_lookalike_separators_merge(self):
        # Regression: operator spellings of already-folded
        # joiners (long division U+27CC for slash, double plus
        # U+29FA for plus, asterism U+2042, asterisk operator
        # U+2217 and star operator U+22C6 for asterisk,
        # multiplication sign U+00D7 for the cross joiner, box
        # diagonal U+2572 for backslash) loaded as labels
        # distinct from "customer support", splitting one class
        # across phantom labels.
        seps = ["\u27cc", "\u29fa", "\u2042", "\u2217",
                "\u22c6", "\u00d7", "\u2572"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 7, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these operators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u27cccustomer\u29fa\u2217support\u2572"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u00d7op"},
            {"text": "cafe menu friday", "label": "café\u22c6bar"},
            {"text": "cafe menu saturday", "label": "cafe\u2042bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u27cc\u27cc\u27cc", "\u29fa\u2042",
                      "\u00d7\u2572\u2217"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_bar_tie_lookalike_separators_merge(self):
        # Regression: bar and tie look-alikes of pipe and
        # underscore (broken bar U+00A6, double vertical line
        # U+2016 and light vertical bar U+2758 for pipe;
        # character tie U+2040, undertie U+203F and inverted
        # undertie U+2054 for the underscore tie) loaded as
        # labels distinct from "customer support", splitting
        # one class across phantom labels. The fullwidth
        # broken bar U+FFE4 folds to U+00A6 under NFKC, so it
        # merges too.
        seps = ["\u00a6", "\u2016", "\u2758", "\u2040",
                "\u203f", "\u2054"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "invoice bill payment",
             "label": "customer\uffe4support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 7, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these bars/ties is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u00a6customer\u2040\u203fsupport\u2758"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u2054op"},
            {"text": "cafe menu friday", "label": "café\u2016bar"},
            {"text": "cafe menu saturday", "label": "cafe\u00a6bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u00a6\u00a6\u00a6", "\u2016\u2758",
                      "\u2040\u203f\u2054", "\uffe4\uffe4"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_division_multiply_dot_operator_separators_merge(self):
        # Regression: the remaining division, multiply and dot
        # operators (division sign U+00F7 for slash,
        # multiplication X U+2715 and heavy multiplication X
        # U+2716 for the cross joiner, low asterisk U+204E for
        # asterisk, bullet operator U+2219 and dot operator
        # U+22C5 for the middle dot) loaded as labels distinct
        # from "customer support", splitting one class across
        # phantom labels.
        seps = ["\u00f7", "\u2715", "\u2716", "\u204e",
                "\u2219", "\u22c5"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these operators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u00f7customer\u2715\u204esupport\u22c5"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u2716op"},
            {"text": "cafe menu friday", "label": "café\u2219bar"},
            {"text": "cafe menu saturday", "label": "cafe\u00f7bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u00f7\u00f7\u00f7", "\u2715\u2716",
                      "\u204e\u2219\u22c5"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_typographic_mark_separators_merge(self):
        # Regression: typographic marks documents join headings
        # with (dagger U+2020, double dagger U+2021, section
        # sign U+00A7, pilcrow U+00B6, per mille U+2030 for
        # percent, reference mark U+203B) loaded as labels
        # distinct from "customer support", splitting one
        # class across phantom labels.
        seps = ["\u2020", "\u2021", "\u00a7", "\u00b6",
                "\u2030", "\u203b"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2020customer\u00a7\u00b6support\u203b"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u2021op"},
            {"text": "cafe menu friday", "label": "café\u2030bar"},
            {"text": "cafe menu saturday", "label": "cafe\u2020bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u2020\u2020\u2020", "\u2021\u00a7",
                      "\u00b6\u2030\u203b"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_currency_sign_mark_separators_merge(self):
        # Regression: currency and sign marks pasted from price
        # and legal text (cent U+00A2, pound U+00A3, currency
        # sign U+00A4, yen U+00A5, euro U+20AC for the dollar
        # joiner, copyright U+00A9, registered U+00AE, degree
        # U+00B0, per ten thousand U+2031 for percent) loaded
        # as labels distinct from "customer support", splitting
        # one class across phantom labels.
        seps = ["\u00a2", "\u00a3", "\u00a4", "\u00a5", "\u20ac", "\u00a9", "\u00ae", "\u00b0", "\u2031"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 9, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u00a2customer\u00a3\u20acsupport\u2031"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u00a9op"},
            {"text": "cafe menu friday", "label": "café\u00b0bar"},
            {"text": "cafe menu saturday", "label": "cafe\u00a5bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u00a2\u00a2\u00a2", "\u00a3\u20ac", "\u00a9\u00ae\u00b0"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_math_relation_operator_separators_merge(self):
        # Regression: math relation operators pasted from
        # formulas (not equal U+2260, less/greater-or-equal
        # U+2264/U+2265, almost equal U+2248 for equals,
        # infinity U+221E, square root U+221A, plus-minus
        # U+00B1, minus-or-plus U+2213 for plus, tilde
        # operator U+223C for tilde) loaded as labels distinct
        # from "customer support", splitting one class across
        # phantom labels.
        seps = ["\u2260", "\u2264", "\u2265", "\u2248", "\u221e", "\u221a", "\u00b1", "\u2213", "\u223c"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 9, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these operators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2260customer\u2264\u2248support\u223c"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u221eop"},
            {"text": "cafe menu friday", "label": "café\u00b1bar"},
            {"text": "cafe menu saturday", "label": "cafe\u2265bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u2260\u2260\u2260", "\u2264\u2265", "\u221e\u221a\u00b1"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_arrow_separators_merge(self):
        # Regression: arrows pasted from flow and menu text
        # (left/up/right/down and left-right U+2190-U+2194,
        # rightwards double U+21D2, long rightwards U+27F6,
        # heavy wide-headed rightwards U+2794, black
        # right-pointing triangle U+25B6) loaded as labels
        # distinct from "customer support", splitting one
        # class across phantom labels.
        seps = ["\u2190", "\u2191", "\u2192", "\u2193", "\u2194", "\u21d2", "\u27f6", "\u2794", "\u25b6"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 9, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2192customer\u2190\u21d2support\u25b6"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u2192op"},
            {"text": "cafe menu friday", "label": "café\u2194bar"},
            {"text": "cafe menu saturday", "label": "cafe\u2794bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u2192\u2192\u2192", "\u2190\u2194", "\u21d2\u27f6\u25b6"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_star_suit_shape_check_mark_separators_merge(self):
        # Regression: star, suit, shape and check marks pasted
        # from rating and checklist text (black/white star
        # U+2605/U+2606 for asterisk, heart/diamond/club/spade
        # suits U+2665/U+2666/U+2663/U+2660, black square
        # U+25A0, black circle U+25CF for the bullet, check/
        # ballot marks U+2713/U+2714/U+2717/U+2718) loaded as
        # labels distinct from "customer support", splitting
        # one class across phantom labels.
        seps = ["\u2605", "\u2606", "\u2665", "\u2666", "\u2663", "\u2660", "\u25a0", "\u25cf", "\u2713", "\u2714", "\u2717", "\u2718"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 12, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2605customer\u2665\u2713support\u25cf"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u2605op"},
            {"text": "cafe menu friday", "label": "café\u2666bar"},
            {"text": "cafe menu saturday", "label": "cafe\u2714bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u2605\u2605\u2605", "\u2665\u2666", "\u25a0\u25cf\u2713"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_diagonal_double_long_arrow_separators_merge(self):
        # Regression: the remaining arrows pasted from flow,
        # trend and menu text (up-down and diagonals
        # U+2195-U+2199, left/up/down/left-right/up-down
        # double U+21D0/U+21D1/U+21D3-U+21D5, long leftwards
        # and left-right U+27F5/U+27F7) loaded as labels
        # distinct from "customer support", splitting one
        # class across phantom labels.
        seps = ["\u2195", "\u2196", "\u2197", "\u2198", "\u2199", "\u21d0", "\u21d1", "\u21d3", "\u21d4", "\u21d5", "\u27f5", "\u27f7"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 12, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2197customer\u2195\u21d4support\u27f7"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u2197op"},
            {"text": "cafe menu friday", "label": "café\u2196bar"},
            {"text": "cafe menu saturday", "label": "cafe\u21d0bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u2197\u2197\u2197", "\u2195\u2199", "\u21d0\u27f5\u21d4"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_geometric_shape_separators_merge(self):
        # Regression: the remaining geometric shapes pasted
        # from checklist and rating text (white square
        # U+25A1, black/white small square U+25AA/U+25AB,
        # black/white up-pointing triangle U+25B2/U+25B3,
        # black/white down-pointing triangle U+25BC/U+25BD,
        # black/white left-pointing triangle U+25C0/U+25C1,
        # black/white diamond U+25C6/U+25C7, white circle
        # U+25CB) loaded as labels distinct from
        # "customer support", splitting one class across
        # phantom labels.
        seps = ["\u25a1", "\u25aa", "\u25ab", "\u25b2", "\u25b3", "\u25bc", "\u25bd", "\u25c0", "\u25c1", "\u25c6", "\u25c7", "\u25cb"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 12, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u25a1customer\u25b2\u25c6support\u25cb"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u25b2op"},
            {"text": "cafe menu friday", "label": "café\u25c6bar"},
            {"text": "cafe menu saturday", "label": "cafe\u25a1bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u25a1\u25a1\u25a1", "\u25b2\u25bc", "\u25c6\u25cb\u25c0"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_patterned_square_rectangle_separators_merge(self):
        # Regression: the patterned squares and rectangles
        # pasted from legend and status text (white square
        # with rounded corners, white square containing
        # black small square and the filled squares
        # U+25A2-U+25A9, white rectangle, black/white
        # vertical rectangle and black/white parallelogram
        # U+25AD-U+25B1) loaded as labels distinct from
        # "customer support", splitting one class across
        # phantom labels.
        seps = ["\u25a2", "\u25a3", "\u25a4", "\u25a5", "\u25a6", "\u25a7", "\u25a8", "\u25a9", "\u25ad", "\u25ae", "\u25af", "\u25b0", "\u25b1"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 13, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u25a2customer\u25a4\u25adsupport\u25b1"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u25a6op"},
            {"text": "cafe menu friday", "label": "café\u25aebar"},
            {"text": "cafe menu saturday", "label": "cafe\u25a9bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u25a2\u25a2\u25a2", "\u25a4\u25ad", "\u25ae\u25b0\u25a9"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_small_triangle_pointer_diamond_circle_separators_merge(self):
        # Regression: the small triangles, pointers,
        # diamonds and circles pasted from menu and rating
        # text (black/white up-pointing small triangle
        # U+25B4/U+25B5, black/white right-pointing small
        # triangle U+25B8/U+25B9, white right-pointing
        # pointer U+25BB, black/white down-pointing small
        # triangle U+25BE/U+25BF, black/white left-pointing
        # small triangle and pointer U+25C2-U+25C5, white
        # diamond containing black small diamond, fisheye
        # and lozenge U+25C8-U+25CA, dotted circle, circle
        # with vertical fill and bullseye U+25CC-U+25CE)
        # loaded as labels distinct from "customer
        # support", splitting one class across phantom
        # labels.
        seps = ["\u25b4", "\u25b5", "\u25b8", "\u25b9", "\u25bb", "\u25be", "\u25bf", "\u25c2", "\u25c3", "\u25c4", "\u25c5", "\u25c8", "\u25c9", "\u25ca", "\u25cc", "\u25cd", "\u25ce"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 17, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u25b4customer\u25b8\u25c8support\u25ce"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u25bbop"},
            {"text": "cafe menu friday", "label": "café\u25c9bar"},
            {"text": "cafe menu saturday", "label": "cafe\u25ccbar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u25b4\u25b4\u25b4", "\u25b8\u25be", "\u25c8\u25ce\u25c2"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_rectangle_triangle_pointer_half_circle_separators_merge(self):
        # Regression: the black rectangle U+25AC, white right-pointing
        # triangle U+25B7, black right-pointing pointer
        # U+25BA and half/inverse/quadrant circles
        # U+25D0-U+25E1 pasted from status and progress text loaded as labels distinct
        # from "customer support", splitting one class
        # across phantom labels.
        seps = ["\u25ac", "\u25b7", "\u25ba", "\u25d0", "\u25d1", "\u25d2", "\u25d3", "\u25d4", "\u25d5", "\u25d6", "\u25d7", "\u25d8", "\u25d9", "\u25da", "\u25db", "\u25dc", "\u25dd", "\u25de", "\u25df", "\u25e0", "\u25e1"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 21, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u25accustomer\u25b7\u25d0support\u25e1"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u25baop"},
            {"text": "cafe menu friday", "label": "café\u25d8bar"},
            {"text": "cafe menu saturday", "label": "cafe\u25dcbar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u25ac\u25ac\u25ac", "\u25b7\u25ba", "\u25d0\u25e1\u25d8"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_corner_triangle_quadrant_medium_square_separators_merge(self):
        # Regression: the corner triangles, white bullet,
        # half/quadrant squares and circles, dotted/half
        # triangles, large circle and medium squares
        # U+25E2-U+25FF pasted from legend and rating text loaded as labels distinct
        # from "customer support", splitting one class
        # across phantom labels.
        seps = ["\u25e2", "\u25e3", "\u25e4", "\u25e5", "\u25e6", "\u25e7", "\u25e8", "\u25e9", "\u25ea", "\u25eb", "\u25ec", "\u25ed", "\u25ee", "\u25ef", "\u25f0", "\u25f1", "\u25f2", "\u25f3", "\u25f4", "\u25f5", "\u25f6", "\u25f7", "\u25f8", "\u25f9", "\u25fa", "\u25fb", "\u25fc", "\u25fd", "\u25fe", "\u25ff"]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 30, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u25e2customer\u25e6\u25fbsupport\u25ff"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u25efop"},
            {"text": "cafe menu friday", "label": "café\u25fcbar"},
            {"text": "cafe menu saturday", "label": "cafe\u25e7bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u25e2\u25e2\u25e2", "\u25e6\u25ef", "\u25fb\u25ff\u25e7"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_miscellaneous_symbol_separators_merge(self):
        # Regression: the miscellaneous symbols U+2600-U+26FF
        # pasted from weather, status, chess, music and
        # warning text loaded as labels distinct from
        # "customer support", splitting one class across
        # phantom labels; only the stars and suits folded.
        seps = [chr(cp) for cp in range(0x2600, 0x2700)]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 256, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2600customer\u2601\u26a0support\u26ff"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u265eop"},
            {"text": "cafe menu friday", "label": "café\u266bbar"},
            {"text": "cafe menu saturday", "label": "cafe\u2622bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u2600\u2600\u2600", "\u2601\u26a0",
                      "\u265e\u26ff\u266b"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_dingbat_separators_merge(self):
        # Regression: the dingbats U+2700-U+27FF pasted from
        # checklist, rating and ornament text loaded as
        # labels distinct from "customer support", splitting
        # one class across phantom labels; only the check,
        # multiplication, bar and arrow marks folded.
        seps = [chr(cp) for cp in range(0x2700, 0x2800)]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 256, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2700customer\u2701\u2764support\u27ff"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u2726op"},
            {"text": "cafe menu friday", "label": "café\u273fbar"},
            {"text": "cafe menu saturday", "label": "cafe\u2702bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u2700\u2700\u2700", "\u2701\u2764",
                      "\u2726\u27ff\u273f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_braille_pattern_separators_merge(self):
        # Regression: the braille patterns U+2800-U+28FF
        # pasted from accessibility and pattern text loaded
        # as labels distinct from "customer support",
        # splitting one class across phantom labels; none
        # of the block folded.
        seps = [chr(cp) for cp in range(0x2800, 0x2900)]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 256, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2800customer\u2801\u28c0support\u28ff"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u282eop"},
            {"text": "cafe menu friday", "label": "café\u283fbar"},
            {"text": "cafe menu saturday", "label": "cafe\u2809bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u2800\u2800\u2800", "\u2801\u28c0",
                      "\u282e\u28ff\u283f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_supplemental_arrow_separators_merge(self):
        # Regression: the supplemental arrows U+2900-U+29FF
        # pasted from diagram and technical text loaded as
        # labels distinct from "customer support", splitting
        # one class across phantom labels; only the slash
        # and bracket marks U+29F4-U+29FB folded.
        seps = [chr(cp) for cp in range(0x2900, 0x2A00)]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 256, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2900customer\u2901\u2934support\u29ff"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u2926op"},
            {"text": "cafe menu friday", "label": "café\u2933bar"},
            {"text": "cafe menu saturday", "label": "cafe\u2902bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u2900\u2900\u2900", "\u2901\u2934",
                      "\u2926\u29ff\u2933"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_supplemental_math_operator_separators_merge(self):
        # Regression: the supplemental mathematical
        # operators U+2A00-U+2AFF pasted from formula and
        # technical text loaded as labels distinct from
        # "customer support", splitting one class across
        # phantom labels; only the colon/equals marks
        # U+2A74-U+2A76 folded, through NFKC.
        seps = [chr(cp) for cp in range(0x2A00, 0x2B00)]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 256, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too --
        # including quadruple integral U+2A0C and forking
        # U+2ADC, which only reach the pattern through
        # their NFKC expansions -- a joined spelling stays
        # distinct, accents stay distinct, and a label of
        # only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2a00customer\u2a0c\u2adcsupport\u2aff"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u2a26op"},
            {"text": "cafe menu friday", "label": "café\u2a33bar"},
            {"text": "cafe menu saturday", "label": "cafe\u2a02bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u2a00\u2a00\u2a00", "\u2a0c\u2adc",
                      "\u2a26\u2aff\u2a33"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_miscellaneous_symbol_arrow_separators_merge(self):
        # Regression: the miscellaneous symbols and
        # arrows U+2B00-U+2BFF pasted from diagram, status
        # and rating text loaded as labels distinct from
        # "customer support", splitting one class across
        # phantom labels; none of the block folded.
        seps = [chr(cp) for cp in range(0x2B00, 0x2C00)]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 256, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a joined
        # spelling stays distinct, accents stay distinct, and
        # a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2b00customer\u2b01\u2b40support\u2bff"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u2b26op"},
            {"text": "cafe menu friday", "label": "café\u2b33bar"},
            {"text": "cafe menu saturday", "label": "cafe\u2b02bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u2b00\u2b00\u2b00", "\u2b01\u2b40",
                      "\u2b26\u2bff\u2b33"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_supplemental_punctuation_separators_merge(self):
        # Regression: the supplemental punctuation
        # U+2E00-U+2E7F pasted from editorial and
        # transcription text loaded as labels distinct
        # from "customer support", splitting one class
        # across phantom labels; none of the block folded.
        seps = [chr(cp) for cp in range(0x2E00, 0x2E80)]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 128, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too --
        # including vertical tilde U+2E2F -- a joined
        # spelling stays distinct, accents stay distinct,
        # and a label of only these marks is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2e00customer\u2e2f\u2e17support\u2e7f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u2e17op"},
            {"text": "cafe menu friday", "label": "café\u2e0abar"},
            {"text": "cafe menu saturday", "label": "cafe\u2e02bar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u2e00\u2e00\u2e00", "\u2e2f\u2e17",
                      "\u2e0a\u2e7f\u2e02"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_cjk_punctuation_separators_merge(self):
        # Regression: the punctuation and symbol
        # separators of the CJK symbols block
        # U+3000-U+303F pasted from Japanese and Chinese
        # text loaded as labels distinct from "customer
        # support", splitting one class across phantom
        # labels; only the ideographic space U+3000
        # folded. The letter-like iteration and closing
        # marks, the Hangzhou numerals and the tone marks
        # are not separators and stay part of the label.
        seps = ([chr(cp) for cp in range(0x3000, 0x3005)]
                + [chr(cp) for cp in range(0x3008, 0x3021)]
                + ["\u3030", "\u3036", "\u3037"]
                + [chr(cp) for cp in range(0x303D, 0x3040)])
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 36, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a
        # joined spelling stays distinct, accents stay
        # distinct, the letter-like marks and numerals
        # stay part of the label, and a label of only
        # these separators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u300ccustomer\u3001\u3002support\u3011"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u3001op"},
            {"text": "cafe menu friday", "label": "café\u303dbar"},
            {"text": "cafe menu saturday", "label": "cafe\u3002bar"},
            {"text": "cafe menu sunday",
             "label": "customer\u3005support"},
            {"text": "cafe menu monday",
             "label": "customer\u3038support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer\u3005support": 1,
                          "customer\u5341support": 1})
        for label in ("\u3001\u3001\u3001", "\u3002\u3010",
                      "\u303d\u303f\u3003"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_yijing_hexagram_separators_merge(self):
        # Regression: the Yijing hexagram symbols
        # U+4DC0-U+4DFF pasted from divination and
        # calendar text loaded as labels distinct from
        # "customer support", splitting one class across
        # phantom labels; none of the block folded.
        seps = [chr(cp) for cp in range(0x4DC0, 0x4E00)]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 64, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a
        # joined spelling stays distinct, accents stay
        # distinct, and a label of only these separators
        # is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u4dc0customer\u4dc1\u4dffsupport\u4dc2"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\u4dcaop"},
            {"text": "cafe menu friday", "label": "café\u4dcbbar"},
            {"text": "cafe menu saturday", "label": "cafe\u4dccbar"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1})
        for label in ("\u4dc0\u4dc0\u4dc0", "\u4dc1\u4dff",
                      "\u4dca\u4dcb\u4dcc"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_presentation_form_separators_merge(self):
        # Regression: the vertical presentation forms
        # U+FE10-U+FE1F, CJK compatibility forms
        # U+FE30-U+FE4F and small form variants
        # U+FE50-U+FE6F pasted from vertical and legacy
        # CJK text only partly folded -- most reach the
        # separator pattern through NFKC, but the sesame
        # dots U+FE45/U+FE46 do not decompose and the
        # overlines U+FE49-U+FE4C expand to space plus
        # combining overline U+0305, leaving that mark
        # behind -- so those variants loaded as labels
        # distinct from "customer support". The combining
        # half marks U+FE20-U+FE2F and variation
        # selectors U+FE00-U+FE0F are not separators and
        # stay part of the label.
        seps = ([chr(cp) for cp in range(0xFE10, 0xFE20)]
                + [chr(cp) for cp in range(0xFE30, 0xFE50)]
                + [chr(cp) for cp in range(0xFE50, 0xFE70)])
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 80, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a
        # joined spelling stays distinct, accents stay
        # distinct, the combining half marks and
        # variation selectors stay part of the label, and
        # a label of only these separators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ufe35customer\ufe45\ufe49support\ufe36"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow", "label": "co\ufe46op"},
            {"text": "cafe menu friday", "label": "café\ufe50bar"},
            {"text": "cafe menu saturday", "label": "cafe\ufe51bar"},
            {"text": "cafe menu sunday",
             "label": "customer\ufe26support"},
            {"text": "cafe menu monday",
             "label": "customer\ufe0fsupport"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer\ufe26support": 1,
                          "customer\ufe0fsupport": 1})
        for label in ("\ufe45\ufe46", "\ufe49\ufe4c",
                      "\ufe50\ufe51\ufe10"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_tai_xuan_jing_separators_merge(self):
        # Regression: the Tai Xuan Jing symbols
        # U+1D300-U+1D356 pasted from divination and
        # calendar text loaded as labels distinct from
        # "customer support", splitting one class across
        # phantom labels; none of the block folded. The
        # counting rod numerals after them and the
        # letter-like enclosed/compatibility CJK forms
        # are not separators and stay part of the label.
        seps = [chr(cp) for cp in range(0x1D300, 0x1D357)]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 87, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a
        # joined spelling stays distinct, accents stay
        # distinct, the counting rod numerals and the
        # enclosed/compatibility CJK forms stay part of
        # the label, and a label of only these
        # separators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001d300customer\U0001d301"
                      "\U0001d356support\U0001d302"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001d30aop"},
            {"text": "cafe menu friday",
             "label": "café\U0001d30bbar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001d30cbar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001d360support"},
            {"text": "cafe menu monday",
             "label": "customer\u322asupport"},
            {"text": "cafe menu tuesday",
             "label": "customer\u3300support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer\U0001d360support": 1,
                          "customer \u6708 support": 1,
                          "customer\u30a2\u30d1\u30fc\u30c8"
                          "support": 1})
        for label in ("\U0001d300\U0001d300\U0001d300",
                      "\U0001d301\U0001d356",
                      "\U0001d30a\U0001d30b\U0001d30c"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_musical_symbol_separators_merge(self):
        # Regression: the standalone musical symbols
        # U+1D100-U+1D1FF pasted from score and notation
        # text loaded as labels distinct from "customer
        # support", splitting one class across phantom
        # labels; none of the block folded. The
        # precomposed notes expand through NFKC to a
        # notehead plus combining stem and flag marks,
        # so those expansion marks fold too, while the
        # remaining combining marks and the beam/tie/
        # slur/phrase format controls stay part of the
        # label.
        seps = ([chr(cp) for cp in range(0x1D100, 0x1D127)]
                + [chr(cp) for cp in range(0x1D129, 0x1D165)]
                + [chr(cp) for cp in range(0x1D16A, 0x1D16D)]
                + [chr(cp) for cp in range(0x1D183, 0x1D185)]
                + [chr(cp) for cp in range(0x1D18C, 0x1D1AA)]
                + [chr(cp) for cp in range(0x1D1AE, 0x1D1EB)])
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 195, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a
        # joined spelling stays distinct, accents stay
        # distinct, the other combining marks and format
        # controls stay part of the label, and a label
        # of only these separators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001d100customer\U0001d15f"
                      "\U0001d160support\U0001d101"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001d102op"},
            {"text": "cafe menu friday",
             "label": "café\U0001d103bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001d104bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001d166support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001d173support"},
            {"text": "cafe menu tuesday",
             "label": "customer\U0001d17bsupport"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer\U0001d166support": 1,
                          "customer\U0001d173support": 1,
                          "customer\U0001d17bsupport": 1})
        for label in ("\U0001d100\U0001d101",
                      "\U0001d15f\U0001d160",
                      "\U0001d102\U0001d103\U0001d104"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_ancient_greek_musical_separators_merge(self):
        # Regression: the standalone ancient Greek
        # musical notation symbols U+1D200-U+1D241 and
        # leimma U+1D245 pasted from classical score
        # text loaded as labels distinct from "customer
        # support", splitting one class across phantom
        # labels; none of the block folded. The
        # combining triseme/tetraseme/pentaseme marks
        # U+1D242-U+1D244 stay part of the label.
        seps = ([chr(cp) for cp in range(0x1D200, 0x1D242)]
                + ["\U0001d245"])
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 67, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a
        # joined spelling stays distinct, accents stay
        # distinct, the combining duration marks stay
        # part of the label, and a label of only these
        # separators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001d200customer\U0001d201"
                      "\U0001d245support\U0001d202"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001d203op"},
            {"text": "cafe menu friday",
             "label": "café\U0001d204bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001d205bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001d242support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001d243support"},
            {"text": "cafe menu tuesday",
             "label": "customer\U0001d244support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer\U0001d242support": 1,
                          "customer\U0001d243support": 1,
                          "customer\U0001d244support": 1})
        for label in ("\U0001d200\U0001d201",
                      "\U0001d245\U0001d241",
                      "\U0001d203\U0001d204\U0001d205"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_mahjong_domino_card_separators_merge(self):
        # Regression: the mahjong tiles
        # U+1F000-U+1F02B, domino tiles
        # U+1F030-U+1F093 and playing cards
        # U+1F0A0-U+1F0F5 pasted from game and score
        # text loaded as labels distinct from "customer
        # support", splitting one class across phantom
        # labels; none folded. All are standalone
        # symbols and none expands through NFKC to
        # letters or numbers, so the whole assigned set
        # folds; the enclosed alphanumeric forms after
        # them, which expand to the digits and letters
        # they enclose, stay part of the label.
        seps = ([chr(cp) for cp in range(0x1F000, 0x1F02C)]
                + [chr(cp) for cp in range(0x1F030, 0x1F094)]
                + [chr(cp) for cp in range(0x1F0A0, 0x1F0AF)]
                + [chr(cp) for cp in range(0x1F0B1, 0x1F0C0)]
                + [chr(cp) for cp in range(0x1F0C1, 0x1F0D0)]
                + [chr(cp) for cp in range(0x1F0D1, 0x1F0F6)])
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 226, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a
        # joined spelling stays distinct, accents stay
        # distinct, the enclosed alphanumeric forms
        # stay part of the label, and a label of only
        # these separators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001f000customer\U0001f030"
                      "\U0001f0a1support\U0001f0f5"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001f004op"},
            {"text": "cafe menu friday",
             "label": "café\U0001f062bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001f0a0bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f110support"},
            {"text": "cafe menu tuesday",
             "label": "customer\U0001f1e6support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer a support": 1,
                          "customer\U0001f1e6support": 1})
        for label in ("\U0001f000\U0001f030",
                      "\U0001f0a1\U0001f0f5",
                      "\U0001f004\U0001f062\U0001f0a0"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_pictograph_separators_merge(self):
        # Regression: the miscellaneous symbols and
        # pictographs U+1F300-U+1F5FF pasted from chat
        # and status text loaded as labels distinct
        # from "customer support", splitting one class
        # across phantom labels; none folded. All are
        # standalone symbols and none expands through
        # NFKC to letters or numbers, so the whole
        # block folds, skin-tone modifiers included,
        # or a modified pictograph would leave its
        # modifier behind; the enclosed ideographic
        # forms before them, which expand to the
        # katakana and ideographs they enclose, stay
        # part of the label.
        seps = [chr(cp) for cp in range(0x1F300, 0x1F600)]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 768, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too,
        # a skin-tone-modified pictograph folds whole,
        # a joined spelling stays distinct, accents
        # stay distinct, the enclosed ideographic and
        # alphanumeric forms stay part of the label,
        # and a label of only these separators is
        # rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001f300customer\U0001f44d"
                      "\U0001f3fdsupport\U0001f5ff"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001f525op"},
            {"text": "cafe menu friday",
             "label": "café\U0001f31fbar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001f4a1bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f232support"},
            {"text": "cafe menu tuesday",
             "label": "customer\U0001f1e6support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer\u7981support": 1,
                          "customer\U0001f1e6support": 1})
        for label in ("\U0001f300\U0001f525",
                      "\U0001f44d\U0001f3fd",
                      "\U0001f31f\U0001f4a1\U0001f5ff"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_emoticon_transport_separators_merge(self):
        # Regression: the emoticons U+1F600-U+1F64F,
        # ornamental dingbats U+1F650-U+1F67F and
        # transport and map symbols U+1F680-U+1F6FF
        # pasted from chat and status text loaded as
        # labels distinct from "customer support",
        # splitting one class across phantom labels;
        # none folded. All assigned forms are
        # standalone symbols and none expands through
        # NFKC to letters or numbers, so the assigned
        # set folds; the enclosed alphanumeric and
        # ideographic forms before them stay part of
        # the label.
        seps = ([chr(cp) for cp in range(0x1F600, 0x1F650)]
                + [chr(cp) for cp in range(0x1F650, 0x1F680)]
                + [chr(cp) for cp in range(0x1F680, 0x1F6D8)]
                + [chr(cp) for cp in range(0x1F6DC, 0x1F6ED)]
                + [chr(cp) for cp in range(0x1F6F0, 0x1F6FD)])
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 246, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a
        # joined spelling stays distinct, accents stay
        # distinct, the enclosed alphanumeric and
        # ideographic forms stay part of the label, and
        # a label of only these separators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001f600customer\U0001f650"
                      "\U0001f680support\U0001f6fc"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001f642op"},
            {"text": "cafe menu friday",
             "label": "café\U0001f697bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001f64fbar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer\U0001f1e6support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer\U0001f1e6support": 1})
        for label in ("\U0001f600\U0001f642",
                      "\U0001f680\U0001f6fc",
                      "\U0001f650\U0001f697\U0001f64f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_alchemical_separators_merge(self):
        # Regression: the alchemical symbols U+1F700-U+1F77F pasted from historical
        # and esoteric text
        # loaded as labels distinct from
        # "customer support", splitting one class
        # across phantom labels; none folded. All
        # 124 assigned forms are standalone
        # symbols and none expands through NFKC to
        # letters or numbers, and no combining or
        # format marks sit among them, so the
        # assigned set folds; the enclosed
        # alphanumeric and ideographic forms stay
        # part of the label.
        seps = ([chr(cp) for cp in range(0x1F700, 0x1F777)]
                + [chr(cp) for cp in range(0x1F77B, 0x1F780)])
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 124, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a
        # joined spelling stays distinct, accents stay
        # distinct, the enclosed alphanumeric and
        # ideographic forms stay part of the label, and
        # a label of only these separators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001f700customer\U0001f701"
                      "\U0001f702support\U0001f77f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001f710op"},
            {"text": "cafe menu friday",
             "label": "café\U0001f714bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001f715bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer\U0001f1e6support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer\U0001f1e6support": 1})
        for label in ("\U0001f700\U0001f702",
                      "\U0001f701\U0001f77f",
                      "\U0001f714\U0001f715\U0001f710"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_geometric_extended_separators_merge(self):
        # Regression: the geometric shapes extended
        # U+1F780-U+1F7FF pasted from chart and status text
        # loaded as labels distinct from
        # "customer support", splitting one class
        # across phantom labels; none folded. All
        # 103 assigned forms are standalone
        # symbols and none expands through NFKC to
        # letters or numbers, and no combining or
        # format marks sit among them, so the
        # assigned set folds; the enclosed
        # alphanumeric and ideographic forms stay
        # part of the label.
        seps = ([chr(cp) for cp in range(0x1F780, 0x1F7DA)]
                + [chr(cp) for cp in range(0x1F7E0, 0x1F7EC)]
                + [chr(0x1F7F0)])
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 103, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a
        # joined spelling stays distinct, accents stay
        # distinct, the enclosed alphanumeric and
        # ideographic forms stay part of the label, and
        # a label of only these separators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001f780customer\U0001f781"
                      "\U0001f782support\U0001f7f0"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001f7e0op"},
            {"text": "cafe menu friday",
             "label": "café\U0001f7e1bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001f7ebbar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer\U0001f1e6support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer\U0001f1e6support": 1})
        for label in ("\U0001f780\U0001f782",
                      "\U0001f781\U0001f7f0",
                      "\U0001f7e0\U0001f7e1\U0001f7eb"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_supplemental_arrows_c_separators_merge(self):
        # Regression: the supplemental arrows-C
        # U+1F800-U+1F8FF pasted from diagram and status text
        # loaded as labels distinct from
        # "customer support", splitting one class
        # across phantom labels; none folded. All
        # 150 assigned forms are standalone
        # symbols and none expands through NFKC to
        # letters or numbers, and no combining or
        # format marks sit among them, so the
        # assigned set folds; the enclosed
        # alphanumeric and ideographic forms stay
        # part of the label.
        seps = ([chr(cp) for cp in range(0x1F800, 0x1F80C)]
                + [chr(cp) for cp in range(0x1F810, 0x1F848)]
                + [chr(cp) for cp in range(0x1F850, 0x1F85A)]
                + [chr(cp) for cp in range(0x1F860, 0x1F888)]
                + [chr(cp) for cp in range(0x1F890, 0x1F8AE)]
                + [chr(cp) for cp in range(0x1F8B0, 0x1F8B2)])
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 150, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a
        # joined spelling stays distinct, accents stay
        # distinct, the enclosed alphanumeric and
        # ideographic forms stay part of the label, and
        # a label of only these separators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001f800customer\U0001f801"
                      "\U0001f802support\U0001f8b1"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001f810op"},
            {"text": "cafe menu friday",
             "label": "café\U0001f850bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001f860bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer\U0001f1e6support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer\U0001f1e6support": 1})
        for label in ("\U0001f800\U0001f802",
                      "\U0001f801\U0001f8b1",
                      "\U0001f810\U0001f850\U0001f860"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_supplemental_symbols_a_separators_merge(self):
        # Regression: the supplemental symbols-A
        # U+1F900-U+1F9FF pasted from chat and status text
        # loaded as labels distinct from
        # "customer support", splitting one class
        # across phantom labels; none folded. All
        # 256 assigned forms are standalone
        # symbols and none expands through NFKC to
        # letters or numbers, and no combining or
        # format marks sit among them, so the
        # assigned set folds; the enclosed
        # alphanumeric and ideographic forms stay
        # part of the label.
        seps = [chr(cp) for cp in range(0x1F900, 0x1FA00)]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 256, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a
        # joined spelling stays distinct, accents stay
        # distinct, the enclosed alphanumeric and
        # ideographic forms stay part of the label, and
        # a label of only these separators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001f900customer\U0001f901"
                      "\U0001f902support\U0001f9ff"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001f910op"},
            {"text": "cafe menu friday",
             "label": "café\U0001f920bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001f930bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer\U0001f1e6support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer\U0001f1e6support": 1})
        for label in ("\U0001f900\U0001f902",
                      "\U0001f901\U0001f9ff",
                      "\U0001f910\U0001f920\U0001f930"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_supplemental_symbols_b_separators_merge(self):
        # Regression: the supplemental symbols-B
        # U+1FA00-U+1FAFF pasted from game, chat and
        # status text loaded as labels distinct from
        # "customer support", splitting one class
        # across phantom labels; none folded. All
        # 205 assigned forms are standalone
        # symbols and none expands through NFKC to
        # letters or numbers, and no combining or
        # format marks sit among them, so the
        # assigned set folds; the enclosed
        # alphanumeric and ideographic forms stay
        # part of the label, even where NFKC does
        # not expand them, because the negative
        # circled and squared letters, squared
        # words, regional indicator letters and
        # rounded ideograph symbols still encode
        # the letters, words and ideographs they
        # enclose.
        seps = ([chr(cp) for cp in range(0x1FA00, 0x1FA54)]
                + [chr(cp) for cp in range(0x1FA60, 0x1FA6E)]
                + [chr(cp) for cp in range(0x1FA70, 0x1FA7D)]
                + [chr(cp) for cp in range(0x1FA80, 0x1FA89)]
                + [chr(cp) for cp in range(0x1FA90, 0x1FABE)]
                + [chr(cp) for cp in range(0x1FABF, 0x1FAC6)]
                + [chr(cp) for cp in range(0x1FACE, 0x1FADC)]
                + [chr(cp) for cp in range(0x1FAE0, 0x1FAE9)]
                + [chr(cp) for cp in range(0x1FAF0, 0x1FAF9)])
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 205, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a
        # joined spelling stays distinct, accents stay
        # distinct, the enclosed alphanumeric and
        # ideographic forms stay part of the label, and
        # a label of only these separators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001fa00customer\U0001fa01"
                      "\U0001fa02support\U0001faf8"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001fa70op"},
            {"text": "cafe menu friday",
             "label": "café\U0001fa90bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001facebar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer\U0001f1e6support"},
            {"text": "cafe menu wednesday",
             "label": "customer\U0001f150support"},
            {"text": "cafe menu thursday",
             "label": "customer\U0001f197support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer\U0001f1e6support": 1,
                          "customer\U0001f150support": 1,
                          "customer\U0001f197support": 1})
        for label in ("\U0001fa00\U0001fa02",
                      "\U0001fa01\U0001faf8",
                      "\U0001fa70\U0001fa90\U0001face"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_legacy_computing_separators_merge(self):
        # Regression: the symbols for legacy
        # computing U+1FB00-U+1FBFF pasted from
        # terminal and retro-computing text loaded
        # as labels distinct from "customer
        # support", splitting one class across
        # phantom labels; none folded. The 202
        # assigned block, shade and chevron symbols
        # U+1FB00-U+1FBCA are standalone symbols
        # and none expands through NFKC to letters
        # or numbers, and no combining or format
        # marks sit among them, so they fold; the
        # segmented digits U+1FBF0-U+1FBF9 expand
        # through NFKC to the digits they display
        # and stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms.
        seps = ([chr(cp) for cp in range(0x1FB00, 0x1FB93)]
                + [chr(cp) for cp in range(0x1FB94, 0x1FBCB)])
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 202, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        # Mixed/doubled and edge separators fold too, a
        # joined spelling stays distinct, accents stay
        # distinct, the segmented digits and the
        # enclosed alphanumeric and ideographic forms
        # stay part of the label, and a label of only
        # these separators is rejected.
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001fb00customer\U0001fb01"
                      "\U0001fb02support\U0001fbca"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001fb10op"},
            {"text": "cafe menu friday",
             "label": "café\U0001fb20bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001fb30bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001fbf0support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001fbf9support"},
            {"text": "cafe menu tuesday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu wednesday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu thursday",
             "label": "customer\U0001f1e6support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0support": 1,
                          "customer9support": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer\U0001f1e6support": 1})
        for label in ("\U0001fb00\U0001fb02",
                      "\U0001fb01\U0001fbca",
                      "\U0001fb10\U0001fb20\U0001fb30"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_byzantine_musical_separators_merge(self):
        # Regression: the Byzantine musical symbols
        # U+1D000-U+1D0FF pasted from chant score
        # text loaded as labels distinct from
        # "customer support", splitting one class
        # across phantom labels; none folded. All
        # 246 assigned forms are standalone symbols
        # and none expands through NFKC to letters
        # or numbers, and no combining or format
        # marks sit among them, so the assigned set
        # folds; the enclosed alphanumeric and
        # ideographic forms stay part of the label.
        seps = [chr(cp) for cp in range(0x1D000, 0x1D0F6)]
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 246, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001d000customer\U0001d001"
                      "\U0001d002support\U0001d0f5"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001d010op"},
            {"text": "cafe menu friday",
             "label": "café\U0001d020bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001d030bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1})
        for label in ("\U0001d000\U0001d002",
                      "\U0001d001\U0001d0f5",
                      "\U0001d010\U0001d020\U0001d030"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_sutton_signwriting_separators_merge(self):
        # Regression: the Sutton SignWriting symbols
        # U+1D800-U+1DAAF pasted from sign notation
        # text loaded as labels distinct from
        # "customer support", splitting one class
        # across phantom labels; none folded. The
        # 540 standalone symbols and 5 punctuation
        # marks fold; the 127 combining head, fill
        # and rotation modifiers are not separators
        # and stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms. None expands through NFKC to
        # letters or numbers.
        seps = ([chr(cp) for cp in range(0x1D800, 0x1DA00)]
                + [chr(cp) for cp in range(0x1DA37, 0x1DA3B)]
                + [chr(cp) for cp in range(0x1DA6D, 0x1DA75)]
                + [chr(cp) for cp in range(0x1DA76, 0x1DA84)]
                + [chr(cp) for cp in range(0x1DA85, 0x1DA8C)])
        self.assertEqual(len(seps), 545)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 545, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001d800customer\U0001d801"
                      "\U0001d802support\U0001da8b"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001d810op"},
            {"text": "cafe menu friday",
             "label": "café\U0001d820bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001d830bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001da00support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001da84support"},
            {"text": "cafe menu tuesday",
             "label": "customer\U0001daafsupport"},
            {"text": "cafe menu wednesday",
             "label": "customer\U0001f100support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer\U0001da00support": 1,
                          "customer\U0001da84support": 1,
                          "customer\U0001daafsupport": 1,
                          "customer0 support": 1})
        for label in ("\U0001d800\U0001d802",
                      "\U0001d801\U0001da8b",
                      "\U0001d810\U0001d820\U0001d830"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_miscellaneous_technical_separators_merge(self):
        # Regression: the miscellaneous technical
        # symbols U+2300-U+23FF pasted from keyboard,
        # diagram and status text loaded as labels
        # distinct from "customer support", splitting
        # one class across phantom labels; only the
        # angle brackets U+2329/U+232A folded, through
        # their NFKC forms. All 256 assigned forms are
        # standalone symbols, brackets and math
        # symbols and none expands through NFKC to
        # letters or numbers, and no combining or
        # format marks sit among them, so the whole
        # block folds; the enclosed alphanumeric and
        # ideographic forms stay part of the label.
        seps = [chr(cp) for cp in range(0x2300, 0x2400)]
        self.assertEqual(len(seps), 256)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 256, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2300customer\u2318"
                      "\u23f0support\u23ff"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u2310op"},
            {"text": "cafe menu friday",
             "label": "café\u2320bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u2330bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1})
        for label in ("\u2300\u2318",
                      "\u2318\u23ff",
                      "\u2310\u2320\u2330"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_znamenny_separators_merge(self):
        # Regression: the Znamenny musical notation
        # symbols U+1CF00-U+1CFCF pasted from chant
        # score text loaded as labels distinct from
        # "customer support", splitting one class
        # across phantom labels; none folded. The
        # 116 standalone neumes fold; the 69
        # combining marks and modifiers are not
        # separators and stay part of the label, as
        # do the enclosed alphanumeric and
        # ideographic forms. None expands through
        # NFKC to letters or numbers.
        seps = [chr(cp) for cp in range(0x1CF50, 0x1CFC4)]
        self.assertEqual(len(seps), 116)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 116, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001cf50customer\U0001cf51"
                      "\U0001cf52support\U0001cfc3"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001cf60op"},
            {"text": "cafe menu friday",
             "label": "café\U0001cf70bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001cf80bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001cf00support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001cf46support"},
            {"text": "cafe menu tuesday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu wednesday",
             "label": "customer\U0001f201support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer\U0001cf00support": 1,
                          "customer\U0001cf46support": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1})
        for label in ("\U0001cf50\U0001cf52",
                      "\U0001cf51\U0001cfc3",
                      "\U0001cf60\U0001cf70\U0001cf80"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_mathematical_operators_separators_merge(self):
        # Regression: the mathematical operators
        # U+2200-U+22FF pasted from formula and
        # technical text loaded as labels distinct
        # from "customer support", splitting one
        # class across phantom labels; only 18 of
        # 256 folded. All 256 assigned forms are
        # math symbols and none expands through
        # NFKC to letters or numbers (the double
        # and triple integrals expand to integral
        # signs and the surface and volume
        # integrals to contour integrals, all
        # inside the block), and no combining or
        # format marks sit among them, so the whole
        # block folds; the enclosed alphanumeric
        # and ideographic forms stay part of the
        # label.
        seps = [chr(cp) for cp in range(0x2200, 0x2300)]
        self.assertEqual(len(seps), 256)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 256, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2200customer\u2211"
                      "\u222fsupport\u22ff"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u2208op"},
            {"text": "cafe menu friday",
             "label": "café\u2210bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u2220bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1})
        for label in ("\u2200\u2211",
                      "\u2211\u22ff",
                      "\u2208\u2210\u2220"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_box_drawing_separators_merge(self):
        # Regression: the box drawing symbols
        # U+2500-U+257F pasted from terminal,
        # diagram and table text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; only the diagonal lines
        # U+2571/U+2572 folded. All 128 assigned
        # forms are standalone symbols and none
        # expands through NFKC to letters or
        # numbers, and no combining or format
        # marks sit among them, so the whole block
        # folds; the enclosed alphanumeric and
        # ideographic forms stay part of the label.
        seps = [chr(cp) for cp in range(0x2500, 0x2580)]
        self.assertEqual(len(seps), 128)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 128, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2500customer\u2510"
                      "\u2540support\u257f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u2510op"},
            {"text": "cafe menu friday",
             "label": "café\u2540bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u2560bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1})
        for label in ("\u2500\u2510",
                      "\u2510\u257f",
                      "\u2510\u2540\u2560"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_control_pictures_ocr_separators_merge(self):
        # Regression: the control pictures and
        # optical character recognition symbols
        # U+2400-U+2426 and U+2440-U+244A pasted
        # from terminal, protocol and scan text
        # loaded as labels distinct from "customer
        # support", splitting one class across
        # phantom labels; none of the 50 assigned
        # forms folded. All 50 are standalone
        # symbols and none expands through NFKC
        # to letters or numbers, and no combining
        # or format marks sit among them, so the
        # whole assigned set folds; the enclosed
        # alphanumeric and ideographic forms stay
        # part of the label.
        seps = [chr(cp) for cp in range(0x2400, 0x2427)] + [
            chr(cp) for cp in range(0x2440, 0x244B)
        ]
        self.assertEqual(len(seps), 50)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 50, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2400customer\u2420"
                      "\u2440support\u244a"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u2420op"},
            {"text": "cafe menu friday",
             "label": "café\u2440bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u2426bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1})
        for label in ("\u2400\u2420",
                      "\u2420\u244a",
                      "\u2420\u2440\u2426"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_block_elements_separators_merge(self):
        # Regression: the block elements
        # U+2580-U+259F pasted from terminal,
        # chart and progress-bar text loaded as
        # labels distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 32 assigned forms
        # folded. All 32 are standalone symbols
        # and none expands through NFKC to letters
        # or numbers, and no combining or format
        # marks sit among them, so the whole block
        # folds; the enclosed alphanumeric and
        # ideographic forms stay part of the label.
        seps = [chr(cp) for cp in range(0x2580, 0x25A0)]
        self.assertEqual(len(seps), 32)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 32, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2580customer\u2588"
                      "\u2591support\u259f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u2588op"},
            {"text": "cafe menu friday",
             "label": "café\u2591bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u2593bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1})
        for label in ("\u2580\u2588",
                      "\u2588\u259f",
                      "\u2588\u2591\u2593"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_arrows_separators_merge(self):
        # Regression: the arrows U+2190-U+21FF
        # pasted from diagram, flow and
        # navigation text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; only 16 of the 112 assigned
        # forms folded. All 112 are standalone
        # math and other symbols and none
        # expands through NFKC to letters or
        # numbers, and no combining or format
        # marks sit among them, so the whole
        # block folds; the enclosed
        # alphanumeric and ideographic forms
        # stay part of the label.
        seps = [chr(cp) for cp in range(0x2190, 0x2200)]
        self.assertEqual(len(seps), 112)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 112, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2190customer\u21a9"
                      "\u21d2support\u21ff"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u21c4op"},
            {"text": "cafe menu friday",
             "label": "café\u21e2bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u21f8bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1})
        for label in ("\u2190\u21a9",
                      "\u21a9\u21ff",
                      "\u21a9\u21d2\u21e2"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_currency_symbols_separators_merge(self):
        # Regression: the currency symbols
        # U+20A0-U+20BF pasted from price and
        # invoice text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; only the euro sign of the 32
        # assigned forms folded. 31 are
        # standalone currency symbols expanding
        # through NFKC to no letters or
        # numbers, so they fold; the rupee
        # sign U+20A8 expands through NFKC to
        # the letters it abbreviates and stays
        # part of the label, as do the enclosed
        # alphanumeric and ideographic forms.
        seps = [chr(cp) for cp in range(0x20A0, 0x20C0)
                if cp != 0x20A8]
        self.assertEqual(len(seps), 31)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 31, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u20a0customer\u20ac"
                      "\u20b9support\u20bf"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u20acop"},
            {"text": "cafe menu friday",
             "label": "café\u20b9bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u20bdbar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1})
        for label in ("\u20a0\u20ac",
                      "\u20ac\u20bf",
                      "\u20ac\u20b9\u20bd"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_cjk_strokes_separators_merge(self):
        # Regression: the CJK strokes
        # U+31C0-U+31E3 pasted from stroke-order
        # and dictionary text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 36 assigned forms
        # folded. All 36 are standalone symbols
        # and none expands through NFKC to
        # letters or numbers, and no combining
        # or format marks sit among them, so
        # the whole block folds; the enclosed
        # alphanumeric and ideographic forms
        # and the rupee sign stay part of the
        # label.
        seps = [chr(cp) for cp in range(0x31C0, 0x31E4)]
        self.assertEqual(len(seps), 36)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 36, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u31c0customer\u31c1"
                      "\u31c2support\u31c3"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u31c4op"},
            {"text": "cafe menu friday",
             "label": "café\u31c5bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u31c6bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1})
        for label in ("\u31c0\u31c1",
                      "\u31c1\u31c3",
                      "\u31c1\u31c2\u31c5"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_ideographic_description_separators_merge(self):
        # Regression: the ideographic
        # description characters U+2FF0-U+2FFB
        # pasted from character-composition
        # text loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 12 assigned forms folded. All 12
        # are standalone symbols and none
        # expands through NFKC to letters or
        # numbers, and no combining or format
        # marks sit among them, so the whole
        # block folds; the enclosed
        # alphanumeric and ideographic forms
        # and the rupee sign stay part of the
        # label.
        seps = [chr(cp) for cp in range(0x2FF0, 0x2FFC)]
        self.assertEqual(len(seps), 12)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 12, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2ff0customer\u2ff1"
                      "\u2ff2support\u2ff3"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u2ff4op"},
            {"text": "cafe menu friday",
             "label": "café\u2ff5bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u2ff6bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1})
        for label in ("\u2ff0\u2ff1",
                      "\u2ff1\u2ff3",
                      "\u2ff1\u2ff2\u2ff5"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_yi_radicals_separators_merge(self):
        # Regression: the Yi radicals
        # U+A490-U+A4C6 pasted from Yi
        # dictionary and index text loaded as
        # labels distinct from "customer
        # support", splitting one class across
        # phantom labels; none of the 55
        # assigned forms folded. All 55 are
        # standalone symbols and none expands
        # through NFKC to letters or numbers,
        # and no combining or format marks sit
        # among them, so the whole block
        # folds; the enclosed alphanumeric and
        # ideographic forms and the rupee sign
        # stay part of the label.
        seps = [chr(cp) for cp in range(0xA490, 0xA4C7)]
        self.assertEqual(len(seps), 55)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 55, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua490customer\ua491"
                      "\ua492support\ua493"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\ua494op"},
            {"text": "cafe menu friday",
             "label": "café\ua495bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\ua496bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1})
        for label in ("\ua490\ua491",
                      "\ua491\ua493",
                      "\ua491\ua492\ua495"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_cjk_radicals_supplement_separators_merge(self):
        # Regression: the CJK radicals
        # supplement U+2E80-U+2EF3 pasted from
        # dictionary and index text loaded as
        # labels distinct from "customer
        # support", splitting one class across
        # phantom labels; none of the 115
        # assigned forms folded. 113 are
        # standalone symbols expanding through
        # NFKC to no letters or numbers, so
        # they fold; the mother radical
        # U+2E9F and the simplified turtle
        # radical U+2EF3 expand through NFKC
        # to the ideographs they stand for and
        # stay part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms and the rupee
        # sign.
        seps = [chr(cp) for cp in range(0x2E80, 0x2EF4)
                if cp not in (0x2E9A, 0x2E9F, 0x2EF3)]
        self.assertEqual(len(seps), 113)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 113, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2e80customer\u2e81"
                      "\u2e82support\u2e83"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u2e84op"},
            {"text": "cafe menu friday",
             "label": "café\u2e85bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u2e86bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu thursday",
             "label": "customer \u2ef3 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u9f9f support": 1})
        for label in ("\u2e80\u2e81",
                      "\u2e81\u2e83",
                      "\u2e81\u2e82\u2e85"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_phaistos_disc_separators_merge(self):
        # Regression: the Phaistos Disc signs
        # U+101D0-U+101FC pasted from inscription
        # and catalogue text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 45 assigned
        # standalone signs folded. All 45 are
        # standalone symbols and none expands
        # through NFKC to letters or numbers, so
        # they fold; the combining oblique stroke
        # U+101FD after them is not a separator
        # and stays part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms and the rupee sign.
        seps = [chr(cp) for cp in range(0x101D0, 0x101FD)]
        self.assertEqual(len(seps), 45)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 45, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U000101d0customer\U000101d1"
                      "\U000101d2support\U000101d3"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U000101d0op"},
            {"text": "cafe menu friday",
             "label": "café\U000101d1bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U000101d2bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \U000101fd support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U000101fd support": 1})
        for label in ("\U000101d0\U000101d1",
                      "\U000101d1\U000101d3",
                      "\U000101d1\U000101d2\U000101d5"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_modifier_tone_letters_separators_merge(self):
        # Regression: the modifier tone letters
        # U+A700-U+A716 pasted from phonetic and
        # dictionary text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 23 assigned forms
        # folded. All 23 are standalone modifier
        # symbols and none expands through NFKC
        # to letters or numbers, and no combining
        # or format marks sit among them, so the
        # whole block folds; the modifier letters
        # after them are letters and stay part of
        # the label, as do the enclosed
        # alphanumeric and ideographic forms and
        # the rupee sign.
        seps = [chr(cp) for cp in range(0xA700, 0xA717)]
        self.assertEqual(len(seps), 23)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 23, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua700customer\ua701"
                      "\ua702support\ua703"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\ua700op"},
            {"text": "cafe menu friday",
             "label": "café\ua701bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\ua702bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \ua717 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \ua717 support": 1})
        for label in ("\ua700\ua701",
                      "\ua701\ua703",
                      "\ua701\ua702\ua705"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_ancient_symbols_separators_merge(self):
        # Regression: the ancient symbols
        # U+10190-U+1019C and U+101A0 pasted
        # from inscription and catalogue text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 14 assigned forms folded. All 14
        # are standalone symbols and none
        # expands through NFKC to letters or
        # numbers, and no combining or format
        # marks sit among them, so they fold;
        # the ancient Greek number forms are
        # numbers and stay part of the label,
        # as do the enclosed alphanumeric and
        # ideographic forms and the rupee sign.
        seps = [chr(cp) for cp in range(0x10190, 0x1019D)] + [chr(0x101A0)]
        self.assertEqual(len(seps), 14)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 14, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00010190customer\U00010191"
                      "\U00010192support\U00010193"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U00010190op"},
            {"text": "cafe menu friday",
             "label": "café\U00010191bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U00010192bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \U00010140 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010140 support": 1})
        for label in ("\U00010190\U00010191",
                      "\U00010191\U00010193",
                      "\U00010191\U00010192\U00010193"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_aegean_separators_and_weights_merge(self):
        # Regression: the Aegean separators,
        # check mark and weight and measure
        # signs U+10100-U+10102 and
        # U+10137-U+1013F pasted from
        # inscription and catalogue text loaded
        # as labels distinct from "customer
        # support", splitting one class across
        # phantom labels; none of the 12
        # assigned forms folded. All 12 are
        # standalone punctuation or symbols and
        # none expands through NFKC to letters
        # or numbers, so they fold; the Aegean
        # numbers between them are numbers and
        # stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms and the rupee sign.
        seps = ([chr(cp) for cp in range(0x10100, 0x10103)]
                + [chr(cp) for cp in range(0x10137, 0x10140)])
        self.assertEqual(len(seps), 12)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 12, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00010100customer\U00010101"
                      "\U00010102support\U00010137"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U00010100op"},
            {"text": "cafe menu friday",
             "label": "café\U00010101bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U00010102bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \U00010107 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010107 support": 1})
        for label in ("\U00010100\U00010101",
                      "\U00010101\U00010137",
                      "\U00010101\U00010102\U00010137"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_ancient_greek_number_symbols_separators_merge(self):
        # Regression: the ancient Greek
        # number-block symbols
        # U+10179-U+10189 and
        # U+1018C-U+1018E pasted from
        # inscription and catalogue text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none
        # of the 20 assigned symbols folded.
        # All 20 are standalone symbols and
        # none expands through NFKC to
        # letters or numbers, and no
        # combining or format marks sit
        # among them, so they fold; the
        # acrophonic and fraction number
        # forms around them are numbers and
        # stay part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ([chr(cp) for cp in range(0x10179, 0x1018A)]
                + [chr(cp) for cp in range(0x1018C, 0x1018F)])
        self.assertEqual(len(seps), 20)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 20, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00010179customer\U0001017a"
                      "\U0001017bsupport\U0001018e"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U00010179op"},
            {"text": "cafe menu friday",
             "label": "café\U0001017abar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001017bbar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \U00010140 support"},
            {"text": "cafe menu thursday",
             "label": "customer \U00010175 support"},
            {"text": "cafe menu friday noon",
             "label": "customer \U0001018a support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010140 support": 1,
                          "customer \U00010175 support": 1,
                          "customer \U0001018a support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00010179\U0001017a",
                      "\U0001017a\U0001018c",
                      "\U0001017a\U0001017b\U0001018e"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_ethiopic_punctuation_separators_merge(self):
        # Regression: the Ethiopic
        # punctuation marks U+1360-U+1368
        # pasted from Ethiopic text loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 9 assigned forms folded. All
        # 9 are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Ethiopic letters, digits and
        # combining marks around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x1360, 0x1369)]
        self.assertEqual(len(seps), 9)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 9, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1360customer\u1361"
                      "\u1362support\u1368"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u1360op"},
            {"text": "cafe menu friday",
             "label": "café\u1361bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u1362bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u1200 support"},
            {"text": "cafe menu thursday",
             "label": "customer \u1369 support"},
            {"text": "cafe menu friday noon",
             "label": "customer \u135d support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1200 support": 1,
                          "customer \u1369 support": 1,
                          "customer \u135d support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1360\u1361",
                      "\u1361\u1368",
                      "\u1361\u1362\u1368"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_siddham_punctuation_separators_merge(self):
        # Regression: the Siddham
        # punctuation marks U+115C1-U+115D7
        # pasted from Siddham text loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 23 assigned forms folded. All
        # 23 are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Siddham letters and
        # combining marks around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x115C1, 0x115D8)]
        self.assertEqual(len(seps), 23)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 23, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U000115c1""customer""\U000115c2"
                      "support""\U000115d7"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co""\U000115c1""op"},
            {"text": "cafe menu friday",
             "label": "café""\U000115c2""bar"},
            {"text": "cafe menu saturday",
             "label": "cafe""\U000115c2""bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday",
             "label": "customer \U00011580 support"},
            {"text": "cafe menu monday",
             "label": "customer \U000115bc support"},
            {"text": "cafe menu tuesday",
             "label": "customer \U000115d8 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011580 support": 1,
                          "customer \U000115bc support": 1,
                          "customer \U000115d8 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U000115c1""\U000115c2",
                      "\U000115c2""\U000115d7",
                      "\U000115c1""\U000115c2""\U000115d7"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_samaritan_punctuation_separators_merge(self):
        # Regression: the Samaritan
        # punctuation marks U+0830-U+083E
        # pasted from Samaritan text loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 15 assigned forms folded. All
        # 15 are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Samaritan letters and
        # combining marks around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x0830, 0x083F)]
        self.assertEqual(len(seps), 15)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 15, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0830""customer""\u0831"
                      "support""\u083e"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co""\u0830""op"},
            {"text": "cafe menu friday",
             "label": "café""\u0831""bar"},
            {"text": "cafe menu saturday",
             "label": "cafe""\u0831""bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday",
             "label": "customer \u0800 support"},
            {"text": "cafe menu monday",
             "label": "customer \u0816 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u082d support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u0800 support": 1,
                          "customer \u0816 support": 1,
                          "customer \u082d support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0830""\u0831",
                      "\u0831""\u083e",
                      "\u0830""\u0831""\u083e"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_syriac_punctuation_separators_merge(self):
        # Regression: the Syriac
        # punctuation marks U+0700-U+070D
        # pasted from Syriac text loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 14 assigned forms folded. All
        # 14 are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Syriac letters,
        # combining marks and abbreviation mark around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x700, 0x70e)]
        self.assertEqual(len(seps), 14)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 14, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0700""customer""\u0701"
                      "support""\u070d"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co""\u0700""op"},
            {"text": "cafe menu friday",
             "label": "café""\u0701""bar"},
            {"text": "cafe menu saturday",
             "label": "cafe""\u0701""bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday",
             "label": "customer \u0710 support"},
            {"text": "cafe menu monday",
             "label": "customer \u0730 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u070f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u0710 support": 1,
                          "customer \u0730 support": 1,
                          "customer \u070f support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0700""\u0701",
                      "\u0701""\u070d",
                      "\u0700""\u0701""\u070d"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_nko_punctuation_separators_merge(self):
        # Regression: the NKo
        # punctuation marks U+07F7-U+07F9
        # pasted from NKo text loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 3 assigned forms folded. All
        # 3 are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the NKo letters, digits
        # and combining marks around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x7f7, 0x7fa)]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u07f7""customer""\u07f8"
                      "support""\u07f9"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co""\u07f7""op"},
            {"text": "cafe menu friday",
             "label": "café""\u07f8""bar"},
            {"text": "cafe menu saturday",
             "label": "cafe""\u07f8""bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday",
             "label": "customer \u07ca support"},
            {"text": "cafe menu monday",
             "label": "customer \u07c0 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u07eb support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u07ca support": 1,
                          "customer \u07c0 support": 1,
                          "customer \u07eb support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u07f7""\u07f8",
                      "\u07f8""\u07f9",
                      "\u07f7""\u07f8""\u07f9"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_armenian_punctuation_separators_merge(self):
        # Regression: the Armenian
        # punctuation marks U+055A-U+055F and U+0589-U+058A
        # pasted from Armenian text loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 8 assigned forms folded. All
        # 8 are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # # the Armenian letters and
        # modifier letter around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x55a, 0x560)] + [chr(0x589), chr(0x58a)]
        self.assertEqual(len(seps), 8)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 8, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u055a""customer""\u055d"
                      "support""\u058a"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co""\u055a""op"},
            {"text": "cafe menu friday",
             "label": "café""\u055d""bar"},
            {"text": "cafe menu saturday",
             "label": "cafe""\u055d""bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday",
             "label": "customer \u0561 support"},
            {"text": "cafe menu monday",
             "label": "customer \u0559 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u0561 support": 1,
                          "customer \u0559 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u055a""\u055d",
                      "\u055d""\u058a",
                      "\u055a""\u055d""\u058a"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_hebrew_punctuation_separators_merge(self):
        # Regression: the Hebrew
        # punctuation marks U+05F3-U+05F4
        # pasted from Hebrew text loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 2 assigned forms folded. All
        # 2 are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # # the Hebrew letters, combining
        # marks and ligatures around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(0x5f3), chr(0x5f4)]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u05f3""customer""\u05f4"
                      "support""\u05f3"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co""\u05f3""op"},
            {"text": "cafe menu friday",
             "label": "café""\u05f4""bar"},
            {"text": "cafe menu saturday",
             "label": "cafe""\u05f4""bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday",
             "label": "customer \u05d0 support"},
            {"text": "cafe menu monday",
             "label": "customer \u05b0 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u05f0 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u05d0 support": 1,
                          "customer \u05b0 support": 1,
                          "customer \u05f0 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u05f3""\u05f4",
                      "\u05f4""\u05f3",
                      "\u05f3""\u05f4""\u05f3"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_tibetan_punctuation_separators_merge(self):
        # Regression: the Tibetan
        # punctuation marks U+0F04-U+0F12 and U+0F14
        # pasted from Tibetan text loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 16 assigned forms folded. All
        # 16 are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Tibetan letters, combining marks, digits and symbols around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0xf04, 0xf13)] + [chr(0xf14)]
        self.assertEqual(len(seps), 16)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 16, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0f04""customer""\u0f14"
                      "support""\u0f04"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co""\u0f04""op"},
            {"text": "cafe menu friday",
             "label": "café""\u0f14""bar"},
            {"text": "cafe menu saturday",
             "label": "cafe""\u0f14""bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday",
             "label": "customer \u0f40 support"},
            {"text": "cafe menu monday",
             "label": "customer \u0f71 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u0f20 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u0f40 support": 1,
                          "customer \u0f71 support": 1,
                          "customer \u0f20 support": 1,
                          "customer \U0001f150 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0f04""\u0f14",
                      "\u0f14""\u0f04",
                      "\u0f04""\u0f14""\u0f04"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_mongolian_punctuation_separators_merge(self):
        # Regression: the Mongolian
        # punctuation marks U+1800-U+180A
        # pasted from Mongolian text loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 11 assigned forms folded. All
        # 11 are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Mongolian letters, digits and combining marks around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x1800, 0x180b)]
        self.assertEqual(len(seps), 11)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 11, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1800""customer""\u180a"
                      "support""\u1800"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co""\u1800""op"},
            {"text": "cafe menu friday",
             "label": "café""\u180a""bar"},
            {"text": "cafe menu saturday",
             "label": "cafe""\u180a""bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday",
             "label": "customer \u1820 support"},
            {"text": "cafe menu monday",
             "label": "customer \u1810 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u180b support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1820 support": 1,
                          "customer \u1810 support": 1,
                          "customer \u180b support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1800""\u180a",
                      "\u180a""\u1800",
                      "\u1800""\u180a""\u1800"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_tibetan_remaining_punctuation_separators_merge(self):
        # Regression: the remaining Tibetan
        # punctuation marks U+0F3A-U+0F3D,
        # U+0F85, U+0FD0-U+0FD4 and
        # U+0FD9-U+0FDA pasted from Tibetan
        # text loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none
        # of the 12 assigned forms folded. All
        # 12 are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Tibetan letters, combining marks, digits and symbols around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ([chr(cp) for cp in range(0xf3a, 0xf3e)]
                + [chr(0xf85)]
                + [chr(cp) for cp in range(0xfd0, 0xfd5)]
                + [chr(0xfd9), chr(0xfda)])
        self.assertEqual(len(seps), 12)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 12, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0f3a""customer""\u0fda"
                      "support""\u0f3a"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co""\u0f3a""op"},
            {"text": "cafe menu friday",
             "label": "café""\u0fda""bar"},
            {"text": "cafe menu saturday",
             "label": "cafe""\u0fda""bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday",
             "label": "customer \u0f40 support"},
            {"text": "cafe menu monday",
             "label": "customer \u0f71 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u0f20 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u0f40 support": 1,
                          "customer \u0f71 support": 1,
                          "customer \u0f20 support": 1,
                          "customer \U0001f150 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0f3a""\u0fda",
                      "\u0fda""\u0f3a",
                      "\u0f3a""\u0fda""\u0f3a"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_khmer_punctuation_separators_merge(self):
        # Regression: the Khmer punctuation
        # marks U+17D4-U+17D6 and
        # U+17D8-U+17DA pasted from Khmer
        # text loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none
        # of the 6 assigned forms folded. All
        # 6 are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Khmer letters, combining marks, digits, modifier letter and currency
        # symbol around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic forms,
        # the rupee sign and the Kangxi
        # radicals.
        seps = ([chr(cp) for cp in range(0x17d4, 0x17d7)]
                + [chr(cp) for cp in range(0x17d8, 0x17db)])
        self.assertEqual(len(seps), 6)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u17d4""customer""\u17da"
                      "support""\u17d4"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co""\u17d4""op"},
            {"text": "cafe menu friday",
             "label": "café""\u17da""bar"},
            {"text": "cafe menu saturday",
             "label": "cafe""\u17da""bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday",
             "label": "customer \u1780 support"},
            {"text": "cafe menu monday",
             "label": "customer \u17c6 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u17e0 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u17d7 support"},
            {"text": "cafe menu thursday",
             "label": "customer \u17dc support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1780 support": 1,
                          "customer \u17c6 support": 1,
                          "customer \u17e0 support": 1,
                          "customer \u17d7 support": 1,
                          "customer \u17dc support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u17d4""\u17da",
                      "\u17da""\u17d4",
                      "\u17d4""\u17da""\u17d4"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_myanmar_punctuation_separators_merge(self):
        # Regression: the Myanmar punctuation
        # marks U+104A-U+104F pasted from
        # Myanmar text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 6 assigned
        # forms folded. All 6 are standalone
        # punctuation and none expands
        # through NFKC to letters or
        # numbers, so they fold; the Myanmar
        # letters, combining marks, digits
        # and symbols around them stay part
        # of the label, as do the enclosed
        # alphanumeric and ideographic forms,
        # the rupee sign and the Kangxi
        # radicals.
        seps = [chr(cp) for cp in range(0x104a, 0x1050)]
        self.assertEqual(len(seps), 6)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u104a""customer""\u104f"
                      "support""\u104a"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co""\u104a""op"},
            {"text": "cafe menu friday",
             "label": "café""\u104f""bar"},
            {"text": "cafe menu saturday",
             "label": "cafe""\u104f""bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday",
             "label": "customer \u1000 support"},
            {"text": "cafe menu monday",
             "label": "customer \u102d support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u1040 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1000 support": 1,
                          "customer \u102d support": 1,
                          "customer \u1040 support": 1,
                          "customer \U0001f150 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u104a""\u104f",
                      "\u104f""\u104a",
                      "\u104a""\u104f""\u104a"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_philippine_punctuation_separators_merge(self):
        # Regression: the Philippine
        # punctuation marks U+1735-U+1736
        # pasted from Philippine text loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; neither of
        # the 2 assigned forms folded. Both
        # are standalone punctuation and
        # neither expands through NFKC to
        # letters or numbers, so they fold;
        # the Philippine letters and
        # combining marks around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x1735, 0x1737)]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1735""customer""\u1736"
                      "support""\u1735"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co""\u1735""op"},
            {"text": "cafe menu friday",
             "label": "café""\u1736""bar"},
            {"text": "cafe menu saturday",
             "label": "cafe""\u1736""bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday",
             "label": "customer \u1700 support"},
            {"text": "cafe menu monday",
             "label": "customer \u1712 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u1734 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1700 support": 1,
                          "customer \u1712 support": 1,
                          "customer \u1734 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1735""\u1736",
                      "\u1736""\u1735",
                      "\u1735""\u1736""\u1735"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_thai_punctuation_separators_merge(self):
        # Regression: the Thai punctuation
        # marks U+0E4F and U+0E5A-U+0E5B
        # pasted from Thai text loaded as
        # labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of the
        # 3 assigned forms folded. All 3 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Thai
        # letters, combining marks, digits
        # and currency symbol around them
        # stay part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\u0e4f", "\u0e5a", "\u0e5b"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0e4f""customer""\u0e5b"
                      "support""\u0e4f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co""\u0e4f""op"},
            {"text": "cafe menu friday",
             "label": "café""\u0e5b""bar"},
            {"text": "cafe menu saturday",
             "label": "cafe""\u0e5b""bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday",
             "label": "customer \u0e01 support"},
            {"text": "cafe menu monday",
             "label": "customer \u0e31 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u0e50 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u0e40 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u0e01 support": 1,
                          "customer \u0e31 support": 1,
                          "customer \u0e50 support": 1,
                          "customer \u0e40 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0e4f""\u0e5b",
                      "\u0e5b""\u0e4f",
                      "\u0e4f""\u0e5b""\u0e4f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_balinese_punctuation_separators_merge(self):
        # Regression: the Balinese
        # punctuation marks U+1B5E-U+1B60
        # pasted from Balinese text loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of the
        # 3 assigned forms folded. All 3 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the
        # Balinese letters, combining marks,
        # digits and musical symbols around
        # them stay part of the label, as do
        # the enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x1b5e, 0x1b61)]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1b5e""customer""\u1b60"
                      "support""\u1b5e"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co""\u1b5e""op"},
            {"text": "cafe menu friday",
             "label": "café""\u1b60""bar"},
            {"text": "cafe menu saturday",
             "label": "cafe""\u1b60""bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday",
             "label": "customer \u1b05 support"},
            {"text": "cafe menu monday",
             "label": "customer \u1b36 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u1b50 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1b05 support": 1,
                          "customer \u1b36 support": 1,
                          "customer \u1b50 support": 1,
                          "customer \U0001f150 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1b5e""\u1b60",
                      "\u1b60""\u1b5e",
                      "\u1b5e""\u1b60""\u1b5e"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_remaining_balinese_punctuation_separators_merge(self):
        # Regression: the remaining Balinese
        # punctuation marks U+1B5A-U+1B5D and
        # U+1B7D-U+1B7E pasted from Balinese
        # text loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 6 assigned forms folded. All 6
        # are standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Balinese
        # letters, combining marks, digits
        # and musical symbols around them
        # stay part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x1b5a, 0x1b5e)] + ["\u1b7d", "\u1b7e"]
        self.assertEqual(len(seps), 6)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1b5a" "customer" "\u1b7e"
                      "support" "\u1b5a"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u1b5a" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u1b7e" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u1b7e" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u1b05 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u1b36 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u1b50 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1b05 support": 1,
                          "customer \u1b36 support": 1,
                          "customer \u1b50 support": 1,
                          "customer \U0001f150 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1b5a" "\u1b7e",
                      "\u1b7e" "\u1b5a",
                      "\u1b5a" "\u1b7e" "\u1b5a"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_buginese_and_limbu_punctuation_separators_merge(self):
        # Regression: the Buginese and Limbu
        # punctuation marks U+1A1E-U+1A1F and
        # U+1944-U+1945 pasted from Buginese
        # and Limbu text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 4 assigned
        # forms folded. All 4 are standalone
        # punctuation and none expands
        # through NFKC to letters or numbers,
        # so they fold; the Buginese and
        # Limbu letters and combining marks,
        # and the Limbu digits and symbol,
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = ["\u1a1e", "\u1a1f", "\u1944", "\u1945"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1a1e" "customer" "\u1945"
                      "support" "\u1a1e"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u1a1e" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u1945" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u1945" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u1a00 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u1a17 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u1901 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u1920 support"},
            {"text": "cafe menu guard4",
             "label": "customer \u1946 support"},
            {"text": "cafe menu guard5",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1a00 support": 1,
                          "customer \u1a17 support": 1,
                          "customer \u1901 support": 1,
                          "customer \u1920 support": 1,
                          "customer \u1946 support": 1,
                          "customer \U0001f150 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1a1e" "\u1945",
                      "\u1945" "\u1a1e",
                      "\u1a1e" "\u1945" "\u1a1e"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_batak_punctuation_separators_merge(self):
        # Regression: the Batak
        # punctuation marks U+1BFC-U+1BFF pasted
        # from Batak text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 4 assigned
        # forms folded. All 4 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Batak letters and combining marks
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = [chr(cp) for cp in range(0x1bfc, 0x1c00)]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1bfc" "customer" "\u1bff"
                      "support" "\u1bfc"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u1bfc" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u1bff" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u1bff" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u1bc0 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u1be6 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u1be7 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1bc0 support": 1,
                          "customer \u1be6 support": 1,
                          "customer \u1be7 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1bfc" "\u1bff",
                      "\u1bff" "\u1bfc",
                      "\u1bfc" "\u1bff" "\u1bfc"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_lepcha_punctuation_separators_merge(self):
        # Regression: the Lepcha
        # punctuation marks U+1C3B-U+1C3F pasted
        # from Lepcha text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 5 assigned
        # forms folded. All 5 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Lepcha letters, combining marks and digits
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = [chr(cp) for cp in range(0x1c3b, 0x1c40)]
        self.assertEqual(len(seps), 5)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 5, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1c3b" "customer" "\u1c3f"
                      "support" "\u1c3b"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u1c3b" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u1c3f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u1c3f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u1c00 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u1c24 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u1c2c support"},
            {"text": "cafe menu guard3",
             "label": "customer \u1c40 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1c00 support": 1,
                          "customer \u1c24 support": 1,
                          "customer \u1c2c support": 1,
                          "customer \u1c40 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1c3b" "\u1c3f",
                      "\u1c3f" "\u1c3b",
                      "\u1c3b" "\u1c3f" "\u1c3b"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_ol_chiki_punctuation_separators_merge(self):
        # Regression: the Ol Chiki
        # punctuation marks U+1C7E-U+1C7F pasted
        # from Ol Chiki text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 2 assigned
        # forms folded. All 2 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Ol Chiki letters and digits
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = [chr(cp) for cp in range(0x1c7e, 0x1c80)]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1c7e" "customer" "\u1c7f"
                      "support" "\u1c7e"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u1c7e" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u1c7f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u1c7f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u1c50 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u1c5a support"},
            {"text": "cafe menu guard2",
             "label": "customer \u1c7d support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1c50 support": 1,
                          "customer \u1c5a support": 1,
                          "customer \u1c7d support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1c7e" "\u1c7f",
                      "\u1c7f" "\u1c7e",
                      "\u1c7e" "\u1c7f" "\u1c7e"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_cham_punctuation_separators_merge(self):
        # Regression: the Cham
        # punctuation marks U+AA5C-U+AA5F pasted
        # from Cham text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 4 assigned
        # forms folded. All 4 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Cham letters, combining marks and digits
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = [chr(cp) for cp in range(0xaa5c, 0xaa60)]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\uaa5c" "customer" "\uaa5f"
                      "support" "\uaa5c"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\uaa5c" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\uaa5f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\uaa5f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \uaa00 support"},
            {"text": "cafe menu guard1",
             "label": "customer \uaa29 support"},
            {"text": "cafe menu guard2",
             "label": "customer \uaa50 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \uaa00 support": 1,
                          "customer \uaa29 support": 1,
                          "customer \uaa50 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\uaa5c" "\uaa5f",
                      "\uaa5f" "\uaa5c",
                      "\uaa5c" "\uaa5f" "\uaa5c"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_kayah_li_punctuation_separators_merge(self):
        # Regression: the Kayah Li
        # punctuation marks U+A92E-U+A92F pasted
        # from Kayah Li text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 2 assigned
        # forms folded. All 2 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Kayah Li letters, combining marks and digits
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = [chr(cp) for cp in range(0xa92e, 0xa930)]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua92e" "customer" "\ua92f"
                      "support" "\ua92e"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ua92e" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ua92f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ua92f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ua90a support"},
            {"text": "cafe menu guard1",
             "label": "customer \ua926 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua900 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \ua90a support": 1,
                          "customer \ua926 support": 1,
                          "customer \ua900 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ua92e" "\ua92f",
                      "\ua92f" "\ua92e",
                      "\ua92e" "\ua92f" "\ua92e"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_javanese_punctuation_separators_merge(self):
        # Regression: the Javanese
        # punctuation marks U+A9C1-U+A9CD and U+A9DE-U+A9DF pasted
        # from Javanese text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 15 assigned
        # forms folded. All 15 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Javanese letters, combining marks and digits
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = ([chr(cp) for cp in range(0xa9c1, 0xa9ce)]
                + [chr(0xa9de), chr(0xa9df)])
        self.assertEqual(len(seps), 15)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 15, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua9c1" "customer" "\ua9df"
                      "support" "\ua9c1"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ua9c1" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ua9df" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ua9df" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ua984 support"},
            {"text": "cafe menu guard1",
             "label": "customer \ua980 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua9d0 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \ua984 support": 1,
                          "customer \ua980 support": 1,
                          "customer \ua9d0 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ua9c1" "\ua9df",
                      "\ua9df" "\ua9c1",
                      "\ua9c1" "\ua9df" "\ua9c1"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_rejang_punctuation_separators_merge(self):
        # Regression: the Rejang
        # punctuation marks U+A95F pasted
        # from Rejang text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 1 assigned
        # forms folded. All 1 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Rejang letters and combining marks
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = [chr(0xa95f)]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": "customer\ua95fsupport"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua95f" "customer" "\ua95f"
                      "support" "\ua95f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ua95f" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ua95f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ua95f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ua930 support"},
            {"text": "cafe menu guard1",
             "label": "customer \ua947 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua952 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \ua930 support": 1, "customer \ua947 support": 1, "customer \ua952 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ua95f" "\ua95f",
                      "\ua95f" "\ua95f",
                      "\ua95f" "\ua95f" "\ua95f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_tai_viet_punctuation_separators_merge(self):
        # Regression: the Tai Viet
        # punctuation marks U+AADE-U+AADF pasted
        # from Tai Viet text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 2 assigned
        # forms folded. All 2 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Tai Viet letters, combining marks and modifier letter
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = [chr(cp) for cp in range(0xaade, 0xaae0)]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\uaade" "customer" "\uaadf"
                      "support" "\uaade"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\uaade" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\uaadf" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\uaadf" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \uaa80 support"},
            {"text": "cafe menu guard1",
             "label": "customer \uaab0 support"},
            {"text": "cafe menu guard2",
             "label": "customer \uaadd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \uaa80 support": 1, "customer \uaab0 support": 1, "customer \uaadd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\uaade" "\uaadf",
                      "\uaadf" "\uaade",
                      "\uaade" "\uaadf" "\uaade"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_meetei_mayek_punctuation_separators_merge(self):
        # Regression: the Meetei Mayek
        # punctuation marks U+ABEB and
        # U+AAF0-U+AAF1 pasted
        # from Meetei Mayek text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 3 assigned
        # forms folded. All 3 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Meetei Mayek letters, combining marks, digits and modifier letters
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = [chr(cp) for cp in (0xabeb, 0xaaf0, 0xaaf1)]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\uabeb" "customer" "\uaaf1"
                      "support" "\uabeb"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\uabeb" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\uaaf1" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\uaaf1" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \uabe0 support"},
            {"text": "cafe menu guard1",
             "label": "customer \uabe3 support"},
            {"text": "cafe menu guard2",
             "label": "customer \uabf0 support"},
            {"text": "cafe menu guard3",
             "label": "customer \uaaf3 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \uabe0 support": 1, "customer \uabe3 support": 1, "customer \uabf0 support": 1, "customer \uaaf3 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\uabeb" "\uaaf1",
                      "\uaaf1" "\uabeb",
                      "\uabeb" "\uaaf1" "\uabeb"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_phags_pa_punctuation_separators_merge(self):
        # Regression: the Phags-Pa
        # punctuation marks U+A874-U+A877 pasted
        # from Phags-Pa text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 4 assigned
        # forms folded. All 4 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Phags-Pa letters
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = [chr(cp) for cp in range(0xa874, 0xa878)]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua874" "customer" "\ua877"
                      "support" "\ua874"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ua874" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ua877" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ua877" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ua840 support"},
            {"text": "cafe menu guard1",
             "label": "customer \ua85c support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua873 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \ua840 support": 1, "customer \ua85c support": 1, "customer \ua873 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ua874" "\ua877",
                      "\ua877" "\ua874",
                      "\ua874" "\ua877" "\ua874"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_saurashtra_punctuation_separators_merge(self):
        # Regression: the Saurashtra
        # punctuation marks U+A8CE-U+A8CF pasted
        # from Saurashtra text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 2 assigned
        # forms folded. All 2 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Saurashtra letters, combining marks and digits
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = [chr(cp) for cp in range(0xa8ce, 0xa8d0)]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua8ce" "customer" "\ua8cf"
                      "support" "\ua8ce"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ua8ce" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ua8cf" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ua8cf" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ua882 support"},
            {"text": "cafe menu guard1",
             "label": "customer \ua880 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua8c4 support"},
            {"text": "cafe menu guard3",
             "label": "customer \ua8d0 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \ua882 support": 1, "customer \ua880 support": 1, "customer \ua8c4 support": 1, "customer \ua8d0 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ua8ce" "\ua8cf",
                      "\ua8cf" "\ua8ce",
                      "\ua8ce" "\ua8cf" "\ua8ce"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_tai_tham_punctuation_separators_merge(self):
        # Regression: the Tai Tham
        # punctuation marks U+1AA0-U+1AA6 and
        # U+1AA8-U+1AAD pasted
        # from Tai Tham text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 13 assigned
        # forms folded. All 13 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Tai Tham letters, combining marks, digits and modifier letter
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = [chr(cp) for cp in list(range(0x1aa0, 0x1aa7))
                + list(range(0x1aa8, 0x1aae))]
        self.assertEqual(len(seps), 13)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 13, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1aa0" "customer" "\u1aad"
                      "support" "\u1aa0"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u1aa0" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u1aad" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u1aad" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u1a20 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u1a55 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u1a56 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u1a80 support"},
            {"text": "cafe menu guard4",
             "label": "customer \u1aa7 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1a20 support": 1, "customer \u1a55 support": 1, "customer \u1a56 support": 1, "customer \u1a80 support": 1, "customer \u1aa7 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1aa0" "\u1aad",
                      "\u1aad" "\u1aa0",
                      "\u1aa0" "\u1aad" "\u1aa0"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_sundanese_supplement_punctuation_separators_merge(self):
        # Regression: the Sundanese Supplement
        # punctuation marks U+1CC0-U+1CC7 pasted
        # from Sundanese Supplement text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 8 assigned
        # forms folded. All 8 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Sundanese letters, combining marks and digits
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = [chr(cp) for cp in range(0x1cc0, 0x1cc8)]
        self.assertEqual(len(seps), 8)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 8, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1cc0" "customer" "\u1cc7"
                      "support" "\u1cc0"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u1cc0" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u1cc7" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u1cc7" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u1b83 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u1ba1 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u1ba2 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u1bb0 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1b83 support": 1, "customer \u1ba1 support": 1, "customer \u1ba2 support": 1, "customer \u1bb0 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1cc0" "\u1cc7",
                      "\u1cc7" "\u1cc0",
                      "\u1cc0" "\u1cc7" "\u1cc0"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_vedic_extensions_punctuation_separators_merge(self):
        # Regression: the Vedic Extensions
        # punctuation marks U+1CD3 pasted
        # from Vedic Extensions text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; the 1 assigned
        # form did not fold. It is
        # standalone punctuation and does not
        # expand through NFKC to letters or
        # numbers, so they fold; the Vedic letters and combining marks
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = [chr(0x1cd3)]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": "customer\u1cd3support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1cd3" "customer" "\u1cd3"
                      "support" "\u1cd3"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u1cd3" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u1cd3" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u1cd3" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u1cd0 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u1ce1 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u1ce9 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u1cf2 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1cd0 support": 1, "customer \u1ce1 support": 1, "customer \u1ce9 support": 1, "customer \u1cf2 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1cd3" "\u1cd3",
                      "\u1cd3" "\u1cd3",
                      "\u1cd3" "\u1cd3" "\u1cd3"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_mongolian_supplement_punctuation_separators_merge(self):
        # Regression: the Mongolian Supplement
        # punctuation marks U+11660-U+1166C pasted
        # from Mongolian Supplement text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 13 assigned
        # forms folded. All 13 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Mongolian letters, combining marks and digits
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = [chr(cp) for cp in range(0x11660, 0x1166d)]
        self.assertEqual(len(seps), 13)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 13, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011660" "customer" "\U0001166c"
                      "support" "\U00011660"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011660" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001166c" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001166c" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u1820 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u180b support"},
            {"text": "cafe menu guard2",
             "label": "customer \u1810 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u1843 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1820 support": 1, "customer \u180b support": 1, "customer \u1810 support": 1, "customer \u1843 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00011660" "\U0001166c",
                      "\U0001166c" "\U00011660",
                      "\U00011660" "\U0001166c" "\U00011660"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_kawi_punctuation_separators_merge(self):
        # Regression: the Kawi
        # punctuation marks U+11F43-U+11F4F pasted
        # from Kawi text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 13 assigned
        # forms folded. All 13 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Kawi letters, combining marks and digits
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = [chr(cp) for cp in range(0x11f43, 0x11f50)]
        self.assertEqual(len(seps), 13)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 13, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011f43" "customer" "\U00011f4f"
                      "support" "\U00011f43"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011f43" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00011f4f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00011f4f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011f04 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00011f00 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00011f50 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00011f12 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011f04 support": 1, "customer \U00011f00 support": 1, "customer \U00011f50 support": 1, "customer \U00011f12 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00011f43" "\U00011f4f",
                      "\U00011f4f" "\U00011f43",
                      "\U00011f43" "\U00011f4f" "\U00011f43"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_tamil_supplement_punctuation_separators_merge(self):
        # Regression: the Tamil Supplement
        # punctuation marks U+11FFF pasted
        # from Tamil text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 1 assigned
        # forms folded. All 1 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Tamil fractions, currency signs, other signs, letters and digits around it
        # stay part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(0x11fff)]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": "customer\U00011fffsupport"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011fff" "customer" "\U00011fff"
                      "support" "\U00011fff"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011fff" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00011fff" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00011fff" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011fc0 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f152 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U0001f153 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u0b95 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011fc0 support": 1, "customer \U0001f152 support": 1, "customer \U0001f153 support": 1, "customer \u0b95 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00011fff" "\U00011fff",
                      "\U00011fff" "\U00011fff",
                      "\U00011fff" "\U00011fff" "\U00011fff"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_cuneiform_punctuation_separators_merge(self):
        # Regression: the Cuneiform
        # punctuation marks U+12470-U+12474 pasted
        # from Cuneiform text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 5 assigned
        # forms folded. All 5 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Cuneiform numeric signs and syllabic signs around them
        # stay part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x12470, 0x12475)]
        self.assertEqual(len(seps), 5)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 5, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00012470" "customer" "\U00012474"
                      "support" "\U00012470"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00012470" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00012474" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00012474" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00012400 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00012000 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U0001243f support"},
            {"text": "cafe menu guard3",
             "label": "customer \U0001244f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00012400 support": 1, "customer \U00012000 support": 1, "customer \U0001243f support": 1, "customer \U0001244f support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00012470" "\U00012474",
                      "\U00012474" "\U00012470",
                      "\U00012470" "\U00012474" "\U00012470"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_cypro_minoan_punctuation_separators_merge(self):
        # Regression: the Cypro-Minoan
        # punctuation marks U+12FF1-U+12FF2 pasted
        # from Cypro-Minoan text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 2 assigned
        # forms folded. All 2 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Cypro-Minoan sign U+12FF0 around them
        # stay part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x12ff1, 0x12ff3)]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00012ff1" "customer" "\U00012ff2"
                      "support" "\U00012ff1"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00012ff1" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00012ff2" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00012ff2" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00012ff0 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00010800 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00010802 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00010000 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00012ff0 support": 1, "customer \U00010800 support": 1, "customer \U00010802 support": 1, "customer \U00010000 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00012ff1" "\U00012ff2",
                      "\U00012ff2" "\U00012ff1",
                      "\U00012ff1" "\U00012ff2" "\U00012ff1"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_mro_punctuation_separators_merge(self):
        # Regression: the Mro
        # punctuation marks U+16A6E-U+16A6F pasted
        # from Mro text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 2 assigned
        # forms folded. All 2 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Mro letters and digits around them
        # stay part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x16a6e, 0x16a70)]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00016a6e" "customer" "\U00016a6f"
                      "support" "\U00016a6e"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00016a6e" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00016a6f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00016a6f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00016a40 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00016a60 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00016a41 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00016a61 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00016a40 support": 1, "customer \U00016a60 support": 1, "customer \U00016a41 support": 1, "customer \U00016a61 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00016a6e" "\U00016a6f",
                      "\U00016a6f" "\U00016a6e",
                      "\U00016a6e" "\U00016a6f" "\U00016a6e"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_makasar_punctuation_separators_merge(self):
        # Regression: the Makasar
        # punctuation marks U+11EF7-U+11EF8 pasted
        # from Makasar text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 2 assigned
        # forms folded. All 2 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Makasar letters and combining marks around them
        # stay part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x11ef7, 0x11ef9)]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011ef7" "customer" "\U00011ef8"
                      "support" "\U00011ef7"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011ef7" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00011ef8" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00011ef8" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011ee0 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00011ef2 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00011ee1 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00011ef3 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011ee0 support": 1, "customer \U00011ef2 support": 1, "customer \U00011ee1 support": 1, "customer \U00011ef3 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00011ef7" "\U00011ef8",
                      "\U00011ef8" "\U00011ef7",
                      "\U00011ef7" "\U00011ef8" "\U00011ef7"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_medefaidrin_punctuation_separators_merge(self):
        # Regression: the Medefaidrin
        # punctuation marks U+16E97-U+16E9A pasted
        # from Medefaidrin text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 4 assigned
        # forms folded. All 4 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Medefaidrin letters and digits around them
        # stay part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x16e97, 0x16e9b)]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00016e97" "customer" "\U00016e9a"
                      "support" "\U00016e97"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00016e97" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00016e9a" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00016e9a" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00016e60 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00016e80 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00016e61 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00016e81 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00016e60 support": 1, "customer \U00016e80 support": 1, "customer \U00016e61 support": 1, "customer \U00016e81 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00016e97" "\U00016e9a",
                      "\U00016e9a" "\U00016e97",
                      "\U00016e97" "\U00016e9a" "\U00016e97"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_adlam_punctuation_separators_merge(self):
        # Regression: the Adlam
        # punctuation marks U+1E95E-U+1E95F pasted
        # from Adlam text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 2 assigned
        # forms folded. All 2 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Adlam letters, combining marks and digits around them
        # stay part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = [chr(cp) for cp in range(0x1e95e, 0x1e960)]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001e95e" "customer" "\U0001e95f"
                      "support" "\U0001e95e"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001e95e" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001e95f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001e95f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001e922 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001e950 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U0001e923 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U0001e951 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001e922 support": 1, "customer \U0001e950 support": 1, "customer \U0001e923 support": 1, "customer \U0001e951 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U0001e95e" "\U0001e95f",
                      "\U0001e95f" "\U0001e95e",
                      "\U0001e95e" "\U0001e95f" "\U0001e95e"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_duployan_punctuation_separators_merge(self):
        # Regression: the Duployan
        # punctuation mark U+1BC9F pasted
        # from Duployan text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 1 assigned
        # form folded. It is
        # standalone punctuation and does not
        # expand through NFKC to letters or
        # numbers, so it folds; the Duployan letters, combining marks and sign around it
        # stay part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\U0001bc9f"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": "customer\U0001bc9fsupport"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001bc9f" "customer" "\U0001bc9f"
                      "support" "\U0001bc9f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001bc9f" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001bc9f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001bc9f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001bc00 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U0001bc01 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U0001bc9e support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001bc00 support": 1, "customer \U0001f151 support": 1, "customer \U0001bc01 support": 1, "customer \U0001bc9e support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U0001bc9f", "\U0001bc9f" "\U0001bc9f",
                      "\U0001bc9f" "\U0001bc9f" "\U0001bc9f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_bassa_vah_punctuation_separators_merge(self):
        # Regression: the Bassa Vah
        # punctuation mark U+16AF5 pasted
        # from Bassa Vah text loaded as
        # labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of the
        # 1 assigned form folded. It is
        # standalone punctuation and does
        # not expand through NFKC to letters
        # or numbers, so it folds; the Bassa
        # Vah letters and combining marks
        # around it stay part of the label,
        # as do the enclosed alphanumeric
        # and ideographic forms, the rupee
        # sign and the Kangxi radicals.
        seps = ["\U00016af5"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": "customer\U00016af5support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00016af5" "customer" "\U00016af5"
                      "support" "\U00016af5"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00016af5" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00016af5" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00016af5" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00016ad0 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00016af0 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00016adf support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00016af2 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00016ad0 support": 1, "customer \U00016af0 support": 1, "customer \U00016adf support": 1, "customer \U00016af2 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00016af5" "\U00016af5",
                      "\U00016af5" "\U00016af5",
                      "\U00016af5" "\U00016af5" "\U00016af5"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_pahawh_hmong_punctuation_separators_merge(self):
        # Regression: the Pahawh Hmong
        # punctuation marks U+16B37-U+16B3B
        # and U+16B44 pasted from Pahawh
        # Hmong text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 6 assigned
        # forms folded. All 6 are standalone
        # punctuation and none expands
        # through NFKC to letters or
        # numbers, so they fold; the Pahawh
        # Hmong letters, combining marks,
        # modifier letters, signs and digits
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = ["\U00016b37", "\U00016b38", "\U00016b39", "\U00016b3a", "\U00016b3b", "\U00016b44"]
        self.assertEqual(len(seps), 6)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00016b37" "customer" "\U00016b44"
                      "support" "\U00016b37"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00016b37" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00016b44" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00016b44" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00016b00 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00016b50 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00016b30 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00016b40 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00016b00 support": 1, "customer \U00016b50 support": 1, "customer \U00016b30 support": 1, "customer \U00016b40 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00016b37" "\U00016b44",
                      "\U00016b44" "\U00016b37",
                      "\U00016b37" "\U00016b44" "\U00016b37"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_ugaritic_punctuation_separators_merge(self):
        # Regression: the Ugaritic
        # punctuation mark U+1039F pasted
        # from Ugaritic text loaded as
        # labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of the
        # 1 assigned form folded. It is
        # standalone punctuation and does
        # not expand through NFKC to letters
        # or numbers, so it folds; the
        # Ugaritic letters around it stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\U0001039f"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": "customer\U0001039fsupport"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001039f" "customer" "\U0001039f"
                      "support" "\U0001039f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001039f" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001039f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001039f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00010380 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001038f support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00010381 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00010390 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010380 support": 1, "customer \U0001038f support": 1, "customer \U00010381 support": 1, "customer \U00010390 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U0001039f" "\U0001039f",
                      "\U0001039f" "\U0001039f",
                      "\U0001039f" "\U0001039f" "\U0001039f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_old_persian_punctuation_separators_merge(self):
        # Regression: the Old Persian
        # punctuation mark U+103D0 pasted
        # from Old Persian text loaded as
        # labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of the
        # 1 assigned form folded. It is
        # standalone punctuation and does
        # not expand through NFKC to letters
        # or numbers, so it folds; the Old
        # Persian signs and number signs
        # around it stay part of the label,
        # as do the enclosed alphanumeric
        # and ideographic forms, the rupee
        # sign and the Kangxi radicals.
        seps = ["\U000103d0"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": "customer\U000103d0support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U000103d0" "customer" "\U000103d0"
                      "support" "\U000103d0"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U000103d0" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U000103d0" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U000103d0" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U000103a0 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U000103d1 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U000103a1 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U000103d2 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U000103a0 support": 1, "customer \U000103d1 support": 1, "customer \U000103a1 support": 1, "customer \U000103d2 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U000103d0" "\U000103d0",
                      "\U000103d0" "\U000103d0",
                      "\U000103d0" "\U000103d0" "\U000103d0"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_caucasian_albanian_punctuation_separators_merge(self):
        # Regression: the Caucasian Albanian
        # punctuation mark U+1056F pasted
        # from Caucasian Albanian text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none
        # of the 1 assigned form folded. It
        # is standalone punctuation and does
        # not expand through NFKC to letters
        # or numbers, so it folds; the
        # Caucasian Albanian letters around
        # it stay part of the label, as do
        # the enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\U0001056f"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": "customer\U0001056fsupport"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001056f" "customer" "\U0001056f"
                      "support" "\U0001056f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001056f" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001056f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001056f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00010530 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001054a support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00010531 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U0001054b support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010530 support": 1, "customer \U0001054a support": 1, "customer \U00010531 support": 1, "customer \U0001054b support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U0001056f" "\U0001056f",
                      "\U0001056f" "\U0001056f",
                      "\U0001056f" "\U0001056f" "\U0001056f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_imperial_aramaic_punctuation_separators_merge(self):
        # Regression: the Imperial Aramaic
        # punctuation mark U+10857 pasted
        # from Imperial Aramaic text loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of the
        # 1 assigned form folded. It is
        # standalone punctuation and does
        # not expand through NFKC to letters
        # or numbers, so it folds; the
        # Imperial Aramaic letters and
        # numbers around it stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = ["\U00010857"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": "customer\U00010857support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00010857" "customer" "\U00010857"
                      "support" "\U00010857"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00010857" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00010857" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00010857" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00010840 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00010858 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00010841 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00010859 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010840 support": 1, "customer \U00010858 support": 1, "customer \U00010841 support": 1, "customer \U00010859 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00010857" "\U00010857",
                      "\U00010857" "\U00010857",
                      "\U00010857" "\U00010857" "\U00010857"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_phoenician_punctuation_separators_merge(self):
        # Regression: the Phoenician
        # punctuation mark U+1091F pasted
        # from Phoenician text loaded as
        # labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of the
        # 1 assigned form folded. It is
        # standalone punctuation and does
        # not expand through NFKC to letters
        # or numbers, so it folds; the
        # Phoenician letters and numbers
        # around it stay part of the label,
        # as do the enclosed alphanumeric
        # and ideographic forms, the rupee
        # sign and the Kangxi radicals.
        seps = ["\U0001091f"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": "customer\U0001091fsupport"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001091f" "customer" "\U0001091f"
                      "support" "\U0001091f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001091f" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001091f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001091f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00010900 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00010916 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00010901 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00010917 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010900 support": 1, "customer \U00010916 support": 1, "customer \U00010901 support": 1, "customer \U00010917 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U0001091f" "\U0001091f",
                      "\U0001091f" "\U0001091f",
                      "\U0001091f" "\U0001091f" "\U0001091f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_lydian_punctuation_separators_merge(self):
        # Regression: the Lydian punctuation
        # mark U+1093F pasted from Lydian
        # text loaded as labels distinct
        # from "customer support", splitting
        # one class across phantom labels;
        # none of the 1 assigned form
        # folded. It is standalone
        # punctuation and does not expand
        # through NFKC to letters or
        # numbers, so it folds; the Lydian
        # letters around it stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = ["\U0001093f"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": "customer\U0001093fsupport"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001093f" "customer" "\U0001093f"
                      "support" "\U0001093f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001093f" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001093f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001093f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00010920 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001092d support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00010921 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U0001092e support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010920 support": 1, "customer \U0001092d support": 1, "customer \U00010921 support": 1, "customer \U0001092e support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U0001093f" "\U0001093f",
                      "\U0001093f" "\U0001093f",
                      "\U0001093f" "\U0001093f" "\U0001093f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_kharoshthi_punctuation_separators_merge(self):
        # Regression: the Kharoshthi
        # punctuation marks U+10A50-U+10A58 pasted
        # from Kharoshthi text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 9 assigned
        # forms folded. All 9 are standalone
        # punctuation and none expands
        # through NFKC to letters or
        # numbers, so they fold; the Kharoshthi
        # letters, combining marks and digits around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = ["\U00010a50", "\U00010a51", "\U00010a52", "\U00010a53", "\U00010a54", "\U00010a55", "\U00010a56", "\U00010a57", "\U00010a58"]
        self.assertEqual(len(seps), 9)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 9, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00010a50" "customer" "\U00010a58"
                      "support" "\U00010a50"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00010a50" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00010a58" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00010a58" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00010a00 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00010a01 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00010a10 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00010a40 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010a00 support": 1, "customer \U00010a01 support": 1, "customer \U00010a10 support": 1, "customer \U00010a40 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00010a50" "\U00010a58",
                      "\U00010a58" "\U00010a50",
                      "\U00010a50" "\U00010a58" "\U00010a50"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_manichaean_punctuation_separators_merge(self):
        # Regression: the Manichaean
        # punctuation marks U+10AF0-U+10AF6 pasted
        # from Manichaean text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 7 assigned
        # forms folded. All 7 are standalone
        # punctuation and none expands
        # through NFKC to letters or
        # numbers, so they fold; the Manichaean
        # letters, sign, combining marks and numbers around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = ["\U00010af0", "\U00010af1", "\U00010af2", "\U00010af3", "\U00010af4", "\U00010af5", "\U00010af6"]
        self.assertEqual(len(seps), 7)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 7, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00010af0" "customer" "\U00010af6"
                      "support" "\U00010af0"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00010af0" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00010af6" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00010af6" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00010ac0 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00010ae5 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00010aeb support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010ac0 support": 1, "customer \U0001f150 support": 1, "customer \U00010ae5 support": 1, "customer \U00010aeb support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00010af0" "\U00010af6",
                      "\U00010af6" "\U00010af0",
                      "\U00010af0" "\U00010af6" "\U00010af0"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_old_south_arabian_punctuation_separators_merge(self):
        # Regression: the Old South Arabian
        # punctuation mark U+10A7F pasted
        # from Old South Arabian text loaded as a label
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; the 1 assigned
        # form did not fold. It is standalone
        # punctuation and does not expand
        # through NFKC to letters or
        # numbers, so it folds; the Old South Arabian
        # letters and numbers around it stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = ["\U00010a7f"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": "customer\U00010a7fsupport"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00010a7f" "customer" "\U00010a7f"
                      "support" "\U00010a7f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00010a7f" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00010a7f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00010a7f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00010a60 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00010a71 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00010a7d support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00010a7e support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010a60 support": 1, "customer \U00010a71 support": 1, "customer \U00010a7d support": 1, "customer \U00010a7e support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00010a7f" "\U00010a7f",
                      "\U00010a7f" "\U00010a7f" "\U00010a7f",
                      "\U00010a7f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_avestan_punctuation_separators_merge(self):
        # Regression: the Avestan
        # punctuation marks U+10B39-U+10B3F pasted
        # from Avestan text loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 7 assigned
        # forms folded. All 7 are standalone
        # punctuation and none expands
        # through NFKC to letters or
        # numbers, so they fold; the Avestan
        # letters around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = ["\U00010b39", "\U00010b3a", "\U00010b3b", "\U00010b3c", "\U00010b3d", "\U00010b3e", "\U00010b3f"]
        self.assertEqual(len(seps), 7)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 7, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00010b39" "customer" "\U00010b3f"
                      "support" "\U00010b39"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00010b39" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00010b3f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00010b3f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00010b00 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00010b0a support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00010b1f support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00010b35 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010b00 support": 1, "customer \U00010b0a support": 1, "customer \U00010b1f support": 1, "customer \U00010b35 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00010b39" "\U00010b3f",
                      "\U00010b3f" "\U00010b39",
                      "\U00010b39" "\U00010b3f" "\U00010b39"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_psalter_pahlavi_punctuation_separators_merge(self):
        # Regression: the Psalter Pahlavi
        # punctuation marks U+10B99-U+10B9C
        # pasted from Psalter Pahlavi text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 4 assigned forms folded. All 4 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Psalter
        # Pahlavi letters and numbers around
        # them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00010b99", "\U00010b9a", "\U00010b9b", "\U00010b9c"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00010b99" "customer" "\U00010b9c"
                      "support" "\U00010b99"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00010b99" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00010b9c" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00010b9c" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00010b80 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00010b8a support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00010ba9 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00010baa support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010b80 support": 1, "customer \U00010b8a support": 1, "customer \U00010ba9 support": 1, "customer \U00010baa support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00010b99" "\U00010b9c",
                      "\U00010b9c" "\U00010b99",
                      "\U00010b99" "\U00010b9c" "\U00010b99"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_yezidi_punctuation_separators_merge(self):
        # Regression: the Yezidi punctuation
        # mark U+10EAD pasted from Yezidi text
        # loaded as a label distinct from
        # "customer support", splitting one
        # class across phantom labels; the 1
        # assigned form did not fold. It is
        # standalone punctuation and does not
        # expand through NFKC to letters or
        # numbers, so it folds; the Yezidi
        # letters and combining marks around it
        # stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00010ead"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": "customer\U00010eadsupport"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00010ead" "customer" "\U00010ead"
                      "support" "\U00010ead"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00010ead" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00010ead" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00010ead" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00010e80 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00010eab support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00010eac support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00010eb0 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010e80 support": 1, "customer \U00010eab support": 1, "customer \U00010eac support": 1, "customer \U00010eb0 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00010ead" "\U00010ead",
                      "\U00010ead" "\U00010ead" "\U00010ead",
                      "\U00010ead"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_sogdian_punctuation_separators_merge(self):
        # Regression: the Sogdian
        # punctuation marks U+10F55-U+10F59
        # pasted from Sogdian text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 5 assigned forms folded. All 5 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Sogdian
        # letters, combining marks and numbers around
        # them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00010f55", "\U00010f56", "\U00010f57", "\U00010f58", "\U00010f59"]
        self.assertEqual(len(seps), 5)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 5, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00010f55" "customer" "\U00010f59"
                      "support" "\U00010f55"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00010f55" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00010f59" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00010f59" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00010f30 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00010f46 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00010f51 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00010f54 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010f30 support": 1, "customer \U00010f46 support": 1, "customer \U00010f51 support": 1, "customer \U00010f54 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00010f55" "\U00010f59",
                      "\U00010f59" "\U00010f55",
                      "\U00010f55" "\U00010f59" "\U00010f55"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_old_uyghur_punctuation_separators_merge(self):
        # Regression: the Old Uyghur
        # punctuation marks U+10F86-U+10F89
        # pasted from Old Uyghur text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 4 assigned forms folded. All 4 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Old Uyghur
        # letters and combining marks around
        # them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00010f86", "\U00010f87", "\U00010f88", "\U00010f89"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": "customer\U00010f86support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 5, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00010f86" "customer" "\U00010f89"
                      "support" "\U00010f86"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00010f86" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00010f89" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00010f89" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00010f70 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00010f81 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00010f82 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00010f85 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00010f70 support": 1, "customer \U00010f81 support": 1, "customer \U00010f82 support": 1, "customer \U00010f85 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00010f86" "\U00010f89",
                      "\U00010f89" "\U00010f86",
                      "\U00010f86" "\U00010f89" "\U00010f86"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_brahmi_punctuation_separators_merge(self):
        # Regression: the Brahmi
        # punctuation marks U+11047-U+1104D
        # pasted from Brahmi text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 7 assigned forms folded. All 7 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Brahmi
        # letters, combining marks and numbers around
        # them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00011047", "\U00011048", "\U00011049", "\U0001104a", "\U0001104b", "\U0001104c", "\U0001104d"]
        self.assertEqual(len(seps), 7)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 7, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011047" "customer" "\U0001104d"
                      "support" "\U00011047"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011047" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001104d" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001104d" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011005 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00011038 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00011052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00011046 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011005 support": 1, "customer \U00011038 support": 1, "customer \U00011052 support": 1, "customer \U00011046 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00011047" "\U0001104d",
                      "\U0001104d" "\U00011047",
                      "\U00011047" "\U0001104d" "\U00011047"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_kaithi_punctuation_separators_merge(self):
        # Regression: the Kaithi
        # punctuation marks U+110BB-U+110BC and U+110BE-U+110C1
        # pasted from Kaithi text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 6 assigned forms folded. All 6 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Kaithi
        # letters, combining marks and number sign around
        # them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U000110bb", "\U000110bc", "\U000110be", "\U000110bf", "\U000110c0", "\U000110c1"]
        self.assertEqual(len(seps), 6)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U000110bb" "customer" "\U000110c1"
                      "support" "\U000110bb"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U000110bb" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U000110c1" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U000110c1" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011083 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U000110b0 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U000110bd support"},
            {"text": "cafe menu guard3",
             "label": "customer \U000110ba support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011083 support": 1, "customer \U000110b0 support": 1, "customer \U000110bd support": 1, "customer \U000110ba support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U000110bb" "\U000110c1",
                      "\U000110c1" "\U000110bb",
                      "\U000110bb" "\U000110c1" "\U000110bb"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_chakma_punctuation_separators_merge(self):
        # Regression: the Chakma
        # punctuation marks U+11140-U+11143
        # pasted from Chakma text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 4 assigned forms folded. All 4 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Chakma
        # letters, combining marks and digits around
        # them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00011140", "\U00011141", "\U00011142", "\U00011143"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011140" "customer" "\U00011143"
                      "support" "\U00011140"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011140" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00011143" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00011143" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011100 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00011134 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00011136 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00011144 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011100 support": 1, "customer \U00011134 support": 1, "customer \U00011136 support": 1, "customer \U00011144 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00011140" "\U00011143",
                      "\U00011143" "\U00011140",
                      "\U00011140" "\U00011143" "\U00011140"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_mahajani_punctuation_separators_merge(self):
        # Regression: the Mahajani
        # punctuation marks U+11174-U+11175
        # pasted from Mahajani text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 2 assigned forms folded. All 2 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Mahajani
        # letters and combining marks around
        # them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00011174", "\U00011175"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011174" "customer" "\U00011175"
                      "support" "\U00011174"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011174" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00011175" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00011175" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00011173 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00011176 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00011170 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011150 support": 1, "customer \U00011173 support": 1, "customer \U00011176 support": 1, "customer \U00011170 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00011174" "\U00011175",
                      "\U00011175" "\U00011174",
                      "\U00011174" "\U00011175" "\U00011174"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_sharada_punctuation_separators_merge(self):
        # Regression: the Sharada
        # punctuation marks U+111C5-U+111C8, U+111CD,
        # U+111DB and U+111DD-U+111DF
        # pasted from Sharada text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 9 assigned forms folded. All 9 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Sharada
        # letters, combining marks and digits around
        # them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U000111c5", "\U000111c6", "\U000111c7", "\U000111c8", "\U000111cd", "\U000111db", "\U000111dd", "\U000111de", "\U000111df"]
        self.assertEqual(len(seps), 9)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 9, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U000111c5" "customer" "\U000111df"
                      "support" "\U000111c5"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U000111c5" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U000111df" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U000111df" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011183 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U000111c9 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U000111d0 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U000111dc support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011183 support": 1, "customer \U000111c9 support": 1, "customer \U000111d0 support": 1, "customer \U000111dc support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U000111c5" "\U000111df",
                      "\U000111df" "\U000111c5",
                      "\U000111c5" "\U000111df" "\U000111c5"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_khojki_punctuation_separators_merge(self):
        # Regression: the Khojki
        # punctuation marks U+11238-U+1123D
        # pasted from Khojki text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 6 assigned forms folded. All 6 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Khojki
        # letters and combining marks around
        # them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00011238", "\U00011239", "\U0001123a", "\U0001123b", "\U0001123c", "\U0001123d"]
        self.assertEqual(len(seps), 6)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011238" "customer" "\U0001123d"
                      "support" "\U00011238"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011238" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001123d" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001123d" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011200 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00011237 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U0001123e support"},
            {"text": "cafe menu guard3",
             "label": "customer \U0001123f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011200 support": 1, "customer \U00011237 support": 1, "customer \U0001123e support": 1, "customer \U0001123f support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00011238" "\U0001123d",
                      "\U0001123d" "\U00011238",
                      "\U00011238" "\U0001123d" "\U00011238"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_multani_punctuation_separators_merge(self):
        # Regression: the Multani
        # punctuation mark U+112A9
        # pasted from Multani text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 1 assigned form folded. It is
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so it folds; the Multani
        # letters around
        # it stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U000112a9"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": f"customer{seps[0]}support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U000112a9" "customer" "\U000112a9"
                      "support" "\U000112a9"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U000112a9" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U000112a9" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U000112a9" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011280 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U000112a8 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U000112aa support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00011287 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011280 support": 1, "customer \U000112a8 support": 1, "customer \U000112aa support": 1, "customer \U00011287 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U000112a9" "\U000112a9",
                      "\U000112a9" "\U000112a9",
                      "\U000112a9" "\U000112a9" "\U000112a9"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_newa_punctuation_separators_merge(self):
        # Regression: the Newa
        # punctuation marks U+1144B-U+1144F, U+1145A-U+1145B and U+1145D
        # pasted from Newa text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 8 assigned forms folded. All 8 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Newa
        # letters, combining marks and digits around
        # them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U0001144b", "\U0001144c", "\U0001144d", "\U0001144e", "\U0001144f", "\U0001145a", "\U0001145b", "\U0001145d"]
        self.assertEqual(len(seps), 8)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 8, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001144b" "customer" "\U0001145d"
                      "support" "\U0001144b"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001144b" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001145d" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001145d" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011400 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001144a support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00011450 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U0001145c support"},
            {"text": "cafe menu guard4",
             "label": "customer \U0001145e support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011400 support": 1, "customer \U0001144a support": 1, "customer \U00011450 support": 1, "customer \U0001145c support": 1, "customer \U0001145e support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U0001144b" "\U0001145d",
                      "\U0001145d" "\U0001144b",
                      "\U0001144b" "\U0001145d" "\U0001144b"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_tirhuta_punctuation_separators_merge(self):
        # Regression: the Tirhuta
        # punctuation mark U+114C6
        # pasted from Tirhuta text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 1 assigned form folded. It is
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so it folds; the Tirhuta
        # letters, combining marks and digits around
        # it stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U000114c6"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": f"customer{seps[0]}support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U000114c6" "customer" "\U000114c6"
                      "support" "\U000114c6"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U000114c6" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U000114c6" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U000114c6" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011480 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U000114c5 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U000114c7 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U000114d0 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011480 support": 1, "customer \U000114c5 support": 1, "customer \U000114c7 support": 1, "customer \U000114d0 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U000114c6" "\U000114c6",
                      "\U000114c6" "\U000114c6",
                      "\U000114c6" "\U000114c6" "\U000114c6"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_modi_punctuation_separators_merge(self):
        # Regression: the Modi
        # punctuation marks U+11641-U+11643
        # pasted from Modi text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 3 assigned forms folded. All 3 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Modi
        # letters, combining marks and digits around
        # them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00011641", "\U00011642", "\U00011643"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011641" "customer" "\U00011643"
                      "support" "\U00011641"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011641" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00011643" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00011643" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011600 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00011640 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00011644 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00011650 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011600 support": 1, "customer \U00011640 support": 1, "customer \U00011644 support": 1, "customer \U00011650 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00011641" "\U00011643",
                      "\U00011643" "\U00011641",
                      "\U00011641" "\U00011643" "\U00011641"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_takri_punctuation_separators_merge(self):
        # Regression: the Takri
        # punctuation mark U+116B9
        # pasted from Takri text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 1 assigned form folded. It is
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so it folds; the Takri
        # letters, combining marks and digits around
        # it stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U000116b9"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": f"customer{seps[0]}support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U000116b9" "customer" "\U000116b9"
                      "support" "\U000116b9"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U000116b9" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U000116b9" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U000116b9" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011680 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U000116b8 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U000116c0 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U000116ab support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011680 support": 1, "customer \U000116b8 support": 1, "customer \U000116c0 support": 1, "customer \U000116ab support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U000116b9" "\U000116b9",
                      "\U000116b9" "\U000116b9",
                      "\U000116b9" "\U000116b9" "\U000116b9"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_ahom_punctuation_separators_merge(self):
        # Regression: the Ahom
        # punctuation marks U+1173C-U+1173E
        # pasted from Ahom text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 3 assigned forms folded. All 3 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Ahom
        # letters, combining marks, digits and numbers around
        # them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U0001173c", "\U0001173d", "\U0001173e"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001173c" "customer" "\U0001173e"
                      "support" "\U0001173c"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001173c" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001173e" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001173e" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011700 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001173b support"},
            {"text": "cafe menu guard2",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00011730 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011700 support": 1, "customer \U0001173b support": 1, "customer \U0001f151 support": 1, "customer \U00011730 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U0001173c" "\U0001173e",
                      "\U0001173e" "\U0001173c",
                      "\U0001173c" "\U0001173e" "\U0001173c"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_dogra_punctuation_separators_merge(self):
        # Regression: the Dogra
        # punctuation mark U+1183B
        # pasted from Dogra text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 1 assigned form folded. It is
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so it folds; the Dogra
        # letters and combining marks around
        # it stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U0001183b"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": f"customer{seps[0]}support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001183b" "customer" "\U0001183b"
                      "support" "\U0001183b"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001183b" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001183b" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001183b" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011800 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001183a support"},
            {"text": "cafe menu guard2",
             "label": "customer \U0001182c support"},
            {"text": "cafe menu guard3",
             "label": "customer \U0001180a support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011800 support": 1, "customer \U0001183a support": 1, "customer \U0001182c support": 1, "customer \U0001180a support": 1, 
                          "customer \u4e00 support": 1})
        for label in ("\U0001183b" "\U0001183b",
                      "\U0001183b" "\U0001183b",
                      "\U0001183b" "\U0001183b" "\U0001183b"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_dives_akuru_punctuation_separators_merge(self):
        # Regression: the Dives Akuru
        # punctuation marks U+11944-U+11946
        # pasted from Dives Akuru text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 3 assigned forms folded. All 3 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Dives Akuru
        # letters, combining marks and digits around
        # them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00011944", "\U00011945", "\U00011946"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011944" "customer" "\U00011946"
                      "support" "\U00011944"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011944" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00011946" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00011946" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011900 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00011943 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00011950 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00011930 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011900 support": 1, "customer \U00011943 support": 1, "customer \U00011950 support": 1, "customer \U00011930 support": 1, 
                          "customer \u4e00 support": 1})
        for label in ("\U00011944" "\U00011946",
                      "\U00011946" "\U00011944",
                      "\U00011944" "\U00011946" "\U00011944"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_nandinagari_punctuation_separators_merge(self):
        # Regression: the Nandinagari
        # punctuation mark U+119E2
        # pasted from Nandinagari text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 1 assigned form folded. It is
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so it folds; the Nandinagari
        # letters and combining marks around
        # it stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U000119e2"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": f"customer{seps[0]}support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U000119e2" "customer" "\U000119e2"
                      "support" "\U000119e2"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U000119e2" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U000119e2" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U000119e2" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U000119a0 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U000119e1 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U000119e0 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U000119d1 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U000119a0 support": 1, "customer \U000119e1 support": 1, "customer \U000119e0 support": 1, "customer \U000119d1 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U000119e2" "\U000119e2",
                      "\U000119e2" "\U000119e2",
                      "\U000119e2" "\U000119e2" "\U000119e2"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_zanabazar_punctuation_separators_merge(self):
        # Regression: the Zanabazar
        # punctuation marks U+11A3F-U+11A46
        # pasted from Zanabazar text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 8 assigned forms folded. All 8 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Zanabazar
        # letters and combining marks around
        # them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00011a3f", "\U00011a40", "\U00011a41", "\U00011a42", "\U00011a43", "\U00011a44", "\U00011a45", "\U00011a46"]
        self.assertEqual(len(seps), 8)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 8, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011a3f" "customer" "\U00011a46"
                      "support" "\U00011a3f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011a3f" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00011a46" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00011a46" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011a00 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00011a3e support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00011a47 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00011a39 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011a00 support": 1, "customer \U00011a3e support": 1, "customer \U00011a47 support": 1, "customer \U00011a39 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00011a3f" "\U00011a46",
                      "\U00011a46" "\U00011a3f",
                      "\U00011a3f" "\U00011a46" "\U00011a3f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_soyombo_punctuation_separators_merge(self):
        # Regression: the Soyombo
        # punctuation marks U+11A9A-U+11A9C and U+11A9E-U+11AA2
        # pasted from Soyombo text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 8 assigned forms folded. All 8 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Soyombo letters (including
        # the pluta U+11A9D) and combining marks
        # around them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00011a9a", "\U00011a9b", "\U00011a9c", "\U00011a9e", "\U00011a9f", "\U00011aa0", "\U00011aa1", "\U00011aa2"]
        self.assertEqual(len(seps), 8)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 8, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011a9a" "customer" "\U00011aa2"
                      "support" "\U00011a9a"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011a9a" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00011aa2" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00011aa2" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011a50 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00011a9d support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00011a5c support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00011a8a support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011a50 support": 1, "customer \U00011a9d support": 1, "customer \U00011a5c support": 1, "customer \U00011a8a support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00011a9a" "\U00011aa2",
                      "\U00011aa2" "\U00011a9a",
                      "\U00011a9a" "\U00011aa2" "\U00011a9a"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_devanagari_extended_a_punctuation_separators_merge(self):
        # Regression: the Devanagari Extended-A
        # punctuation marks U+11B00-U+11B09
        # pasted from Devanagari Extended-A text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 10 assigned forms folded. All 10 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Devanagari letters and
        # combining marks
        # around them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00011b00", "\U00011b01", "\U00011b02", "\U00011b03", "\U00011b04", "\U00011b05", "\U00011b06", "\U00011b07", "\U00011b08", "\U00011b09"]
        self.assertEqual(len(seps), 10)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 10, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011b00" "customer" "\U00011b09"
                      "support" "\U00011b00"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011b00" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00011b09" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00011b09" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00000905 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00000915 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U0000093c support"},
            {"text": "cafe menu guard3",
             "label": "customer \U0000093e support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00000905 support": 1, "customer \U00000915 support": 1, "customer \U0000093c support": 1, "customer \U0000093e support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00011b00" "\U00011b09",
                      "\U00011b09" "\U00011b00",
                      "\U00011b00" "\U00011b09" "\U00011b00"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_bhaiksuki_punctuation_separators_merge(self):
        # Regression: the Bhaiksuki
        # punctuation marks U+11C41-U+11C45
        # pasted from Bhaiksuki text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none of
        # the 5 assigned forms folded. All 5 are
        # standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Bhaiksuki letters,
        # combining marks and digits
        # around them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00011c41", "\U00011c42", "\U00011c43", "\U00011c44", "\U00011c45"]
        self.assertEqual(len(seps), 5)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 5, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011c41" "customer" "\U00011c45"
                      "support" "\U00011c41"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011c41" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00011c45" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00011c45" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011c00 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00011c40 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00011c30 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00011c50 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011c00 support": 1, "customer \U00011c40 support": 1, "customer \U00011c30 support": 1, "customer \U00011c50 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00011c41" "\U00011c45",
                      "\U00011c45" "\U00011c41",
                      "\U00011c41" "\U00011c45" "\U00011c41"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_marchen_punctuation_separators_merge(self):
        # Regression: the Marchen
        # punctuation marks U+11C70-U+11C71
        # pasted from Marchen text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; neither of
        # the 2 assigned forms folded. Both are
        # standalone punctuation and neither
        # expands through NFKC to letters or
        # numbers, so they fold; the Marchen letters and
        # combining marks
        # around them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00011c70", "\U00011c71"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011c70" "customer" "\U00011c71"
                      "support" "\U00011c70"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011c70" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00011c71" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00011c71" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00011c72 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00011c8f support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00011c92 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00011cb6 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00011c72 support": 1, "customer \U00011c8f support": 1, "customer \U00011c92 support": 1, "customer \U00011cb6 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00011c70" "\U00011c71",
                      "\U00011c71" "\U00011c70",
                      "\U00011c70" "\U00011c71" "\U00011c70"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_old_chinese_punctuation_separators_merge(self):
        # Regression: the Old Chinese
        # punctuation mark U+16FE2
        # pasted from Old Chinese text
        # loaded as a label distinct from
        # "customer support", splitting one
        # class across phantom labels; the 1
        # assigned form did not fold. It is
        # standalone punctuation and does not
        # expand through NFKC to letters or
        # numbers, so it folds; the iteration
        # and combining marks
        # around it stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\U00016fe2"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "refund invoice payment extra",
             "label": f"customer{seps[0]}support"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00016fe2" "customer" "\U00016fe2"
                      "support" "\U00016fe2"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00016fe2" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00016fe2" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00016fe2" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U00016fe0 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U00016fe1 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U00016fe3 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U00016fe4 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U00016fe0 support": 1, "customer \U00016fe1 support": 1, "customer \U00016fe3 support": 1, "customer \U00016fe4 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00016fe2" "\U00016fe2",
                      "\U00016fe2" "\U00016fe2",
                      "\U00016fe2" "\U00016fe2" "\U00016fe2"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_inverted_punctuation_separators_merge(self):
        # Regression: the inverted
        # punctuation marks U+00A1 and U+00BF
        # pasted from Spanish text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; neither of
        # the 2 assigned forms folded. Both are
        # standalone punctuation and neither
        # expands through NFKC to letters or
        # numbers, so they fold; the ordinal
        # indicators, superscript numbers and
        # micro sign
        # around them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\u00a1", "\u00bf"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u00a1" "customer" "\u00bf"
                      "support" "\u00a1"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u00a1" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u00bf" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u00bf" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u00aa support"},
            {"text": "cafe menu guard1",
             "label": "customer \u00ba support"},
            {"text": "cafe menu guard2",
             "label": "customer \u00b2 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u00b5 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer a support": 1, "customer o support": 1, "customer 2 support": 1, "customer \u03bc support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u00a1" "\u00bf",
                      "\u00bf" "\u00a1",
                      "\u00a1" "\u00bf" "\u00a1"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_hebrew_maqaf_paseq_punctuation_separators_merge(self):
        # Regression: the Hebrew maqaf and
        # paseq punctuation marks U+05BE and
        # U+05C0 pasted from Hebrew text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; neither of
        # the 2 assigned forms folded. Both are
        # standalone punctuation and neither
        # expands through NFKC to letters or
        # numbers, so they fold; the Hebrew
        # points and letters
        # around them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\u05be", "\u05c0"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u05be" "customer" "\u05c0"
                      "support" "\u05be"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u05be" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u05c0" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u05c0" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u05bd support"},
            {"text": "cafe menu guard1",
             "label": "customer \u05bf support"},
            {"text": "cafe menu guard2",
             "label": "customer \u05c1 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u05d0 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u05bd support": 1, "customer \u05bf support": 1, "customer \u05c1 support": 1, "customer \u05d0 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u05be" "\u05c0",
                      "\u05c0" "\u05be",
                      "\u05be" "\u05c0" "\u05be"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_hebrew_sof_pasuq_nun_hafukha_punctuation_separators_merge(self):
        # Regression: the Hebrew sof pasuq and
        # nun hafukha punctuation marks U+05C3
        # and U+05C6 pasted from Hebrew text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; neither of
        # the 2 assigned forms folded. Both are
        # standalone punctuation and neither
        # expands through NFKC to letters or
        # numbers, so they fold; the Hebrew
        # points and marks
        # around them stay part of the label, as do the
        # enclosed alphanumeric and ideographic
        # forms, the rupee sign and the Kangxi
        # radicals.
        seps = ["\u05c3", "\u05c6"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u05c3" "customer" "\u05c6"
                      "support" "\u05c3"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u05c3" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u05c6" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u05c6" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u05c2 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u05c4 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u05c5 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u05c7 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u05c2 support": 1, "customer \u05c4 support": 1, "customer \u05c5 support": 1, "customer \u05c7 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u05c3" "\u05c6",
                      "\u05c6" "\u05c3",
                      "\u05c3" "\u05c6" "\u05c3"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_arabic_per_mille_comma_date_punctuation_separators_merge(self):
        # Regression: the Arabic per mille,
        # per ten thousand, comma and date
        # separator punctuation marks
        # U+0609, U+060A, U+060C and U+060D
        # pasted from Arabic text loaded as
        # labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 4 assigned forms folded. All
        # are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Arabic math, currency and
        # verse signs around them stay part
        # of the label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = ["\u0609", "\u060a", "\u060c", "\u060d"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0609" "customer" "\u060a"
                      "support" "\u0609"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u0609" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u060a" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u060a" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u0608 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u0606 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard3",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u0608 support": 1, "customer \u0606 support": 1, "customer \U0001f151 support": 1, "customer \U0001f150 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0609" "\u060a",
                      "\u060a" "\u0609",
                      "\u0609" "\u060a" "\u0609"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_arabic_semicolon_question_punctuation_separators_merge(self):
        # Regression: the Arabic semicolon,
        # end of text, triple dot and
        # question punctuation marks
        # U+061B, U+061D, U+061E and U+061F
        # pasted from Arabic text loaded as
        # labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 4 assigned forms folded. All
        # are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Arabic combining marks,
        # letter mark and letters around
        # them stay part of the label, as do
        # the enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\u061b", "\u061d", "\u061e", "\u061f"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u061b" "customer" "\u061d"
                      "support" "\u061b"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u061b" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u061d" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u061d" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u061a support"},
            {"text": "cafe menu guard1",
             "label": "customer \u061c support"},
            {"text": "cafe menu guard2",
             "label": "customer \u0620 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u0621 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u061a support": 1, "customer \u061c support": 1, "customer \u0620 support": 1, "customer \u0621 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u061b" "\u061d",
                      "\u061d" "\u061b",
                      "\u061b" "\u061d" "\u061b"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_arabic_percent_decimal_thousands_star_full_stop_punctuation_separators_merge(self):
        # Regression: the Arabic percent,
        # decimal separator, thousands
        # separator, five pointed star and
        # full stop punctuation marks
        # U+066A, U+066B, U+066C, U+066D and
        # U+06D4 pasted from Arabic text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none
        # of the 5 assigned forms folded. All
        # are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Arabic digits and letters
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = ["\u066a", "\u066b", "\u066c", "\u066d", "\u06d4"]
        self.assertEqual(len(seps), 5)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 5, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u066a" "customer" "\u066b"
                      "support" "\u066a"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u066a" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u066b" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u066b" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u0669 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u066e support"},
            {"text": "cafe menu guard2",
             "label": "customer \u06d3 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u06d5 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u0669 support": 1, "customer \u066e support": 1, "customer \u06d3 support": 1, "customer \u06d5 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u066a" "\u066b",
                      "\u066b" "\u066a",
                      "\u066a" "\u066b" "\u066a"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_mandaic_devanagari_danda_abbreviation_punctuation_separators_merge(self):
        # Regression: the Mandaic
        # punctuation and Devanagari danda,
        # double danda and abbreviation sign
        # punctuation marks U+085E, U+0964,
        # U+0965 and U+0970 pasted from
        # Mandaic and Devanagari text loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 4 assigned forms folded. All
        # are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Mandaic and Devanagari marks,
        # digits and letters around them
        # stay part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\u085e", "\u0964", "\u0965", "\u0970"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u085e" "customer" "\u0964"
                      "support" "\u085e"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u085e" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u0964" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u0964" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u0859 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u0963 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u0966 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u0971 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u0859 support": 1, "customer \u0963 support": 1, "customer \u0966 support": 1, "customer \u0971 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u085e" "\u0964",
                      "\u0964" "\u085e",
                      "\u085e" "\u0964" "\u085e"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_bengali_gurmukhi_gujarati_abbreviation_punctuation_separators_merge(self):
        # Regression: the Bengali, Gurmukhi
        # and Gujarati abbreviation sign
        # punctuation marks U+09FD, U+0A76
        # and U+0AF0 pasted from Bengali,
        # Gurmukhi and Gujarati text loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 3 assigned forms folded. All
        # are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Bengali, Gurmukhi and Gujarati
        # letters, marks, digits and
        # currency sign around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\u09fd", "\u0a76", "\u0af0"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u09fd" "customer" "\u0a76"
                      "support" "\u09fd"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u09fd" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u0a76" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u0a76" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u09fc support"},
            {"text": "cafe menu guard1",
             "label": "customer \u0a75 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u0aef support"},
            {"text": "cafe menu guard3",
             "label": "customer \u0a85 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u09fc support": 1, "customer \u0a75 support": 1, "customer \u0aef support": 1, "customer \u0a85 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u09fd" "\u0a76",
                      "\u0a76" "\u09fd",
                      "\u09fd" "\u0a76" "\u09fd"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_telugu_kannada_sinhala_georgian_siddham_kunddaliya_paragraph_punctuation_separators_merge(self):
        # Regression: the Telugu and Kannada
        # siddham, Sinhala kunddaliya and
        # Georgian paragraph separator
        # punctuation marks U+0C77, U+0C84,
        # U+0DF4 and U+10FB pasted from
        # Telugu, Kannada, Sinhala and
        # Georgian text loaded as labels
        # distinct from "customer support",
        # splitting one class across
        # phantom labels; none of the 4
        # assigned forms folded. All are
        # standalone punctuation and none
        # expands through NFKC to letters
        # or numbers, so they fold; the
        # Telugu, Kannada, Sinhala and
        # Georgian letters, marks and
        # fraction digits around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\u0c77", "\u0c84", "\u0df4", "\u10fb"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0c77" "customer" "\u0c84"
                      "support" "\u0c77"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u0c77" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u0c84" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u0c84" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u0c78 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u0c83 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u0df3 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u10fa support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u0c78 support": 1, "customer \u0c83 support": 1, "customer \u0df3 support": 1, "customer \u10fa support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0c77" "\u0c84",
                      "\u0c84" "\u0c77",
                      "\u0c77" "\u0c84" "\u0c77"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_canadian_ogham_runic_hyphen_feather_cross_punctuation_separators_merge(self):
        # Regression: the Canadian syllabics
        # hyphen and full stop, Ogham feather
        # and reversed feather, and Runic
        # single, multiple and cross
        # punctuation marks U+1400, U+166E,
        # U+169B, U+169C, U+16EB, U+16EC and
        # U+16ED pasted from Canadian
        # syllabics, Ogham and Runic text
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none
        # of the 7 assigned forms folded. All
        # are standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Canadian
        # syllabics, Ogham and Runic letters,
        # signs and number around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\u1400", "\u166e", "\u169b", "\u169c", "\u16eb", "\u16ec", "\u16ed"]
        self.assertEqual(len(seps), 7)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 7, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1400" "customer" "\u166e"
                      "support" "\u1400"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u1400" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u166e" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u166e" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \u1401 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u166f support"},
            {"text": "cafe menu guard2",
             "label": "customer \u169a support"},
            {"text": "cafe menu guard3",
             "label": "customer \u16ee support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \u1401 support": 1, "customer \u166f support": 1, "customer \u169a support": 1, "customer \u16ee support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1400" "\u166e",
                      "\u166e" "\u1400",
                      "\u1400" "\u166e" "\u1400"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_double_low_line_reversed_prime_punctuation_separators_merge(self):
        # Regression: the double low line
        # and reversed prime punctuation
        # marks U+2017 and U+2035 loaded as
        # labels distinct from "customer
        # support", splitting one class
        # across phantom labels; neither of
        # the 2 assigned forms folded. Both
        # are standalone punctuation and
        # neither expands through NFKC to
        # letters or numbers (U+2017 expands
        # only to a space and the combining
        # double low line U+0333, which
        # folds with it, and the reversed
        # double and triple primes expand
        # only to U+2035), so they fold; the
        # caret and combining marks around
        # them stay part of the label, as do
        # the enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\u2017", "\u2035"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2017" "customer" "\u2035"
                      "support" "\u2017"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u2017" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u2035" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u2035" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u0332 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u0300 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u00b4 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \u0332 support": 1, "customer \u0300 support": 1, "customer \u0301 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u2017" "\u2035",
                      "\u2035" "\u2017",
                      "\u2017" "\u2035" "\u2017"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_caret_interrobang_punctuation_separators_merge(self):
        # Regression: the caret and
        # interrobang punctuation marks
        # U+2038 and U+203D loaded as
        # labels distinct from "customer
        # support", splitting one class
        # across phantom labels; neither of
        # the 2 assigned forms folded. Both
        # are standalone punctuation and
        # neither expands through NFKC to
        # letters or numbers, so they fold;
        # the reversed semicolon, modifier
        # letter and combining marks around
        # them stay part of the label, as do
        # the enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\u2038", "\u203d"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2038" "customer" "\u203d"
                      "support" "\u2038"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u2038" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u203d" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u203d" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u02c6 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u0332 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u00b4 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \u02c6 support": 1, "customer \u0332 support": 1, "customer \u0301 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u2038" "\u203d",
                      "\u203d" "\u2038",
                      "\u2038" "\u203d" "\u2038"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_quill_bracket_tironian_reversed_pilcrow_bullet_punctuation_separators_merge(self):
        # Regression: the left and right
        # square bracket with quill,
        # Tironian sign et, reversed
        # pilcrow sign and black leftwards
        # and rightwards bullet punctuation
        # marks U+2045, U+2046, U+204A,
        # U+204B, U+204C and U+204D loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 6 assigned forms folded. All
        # are standalone punctuation and none
        # expands through NFKC to letters or
        # numbers, so they fold; the
        # reversed semicolon, close up, two
        # asterisks aligned vertically and
        # swung dash punctuation marks around
        # them stay part of the label, as do
        # the enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\u2045", "\u2046", "\u204a", "\u204b", "\u204c", "\u204d"]
        self.assertEqual(len(seps), 6)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2045" "customer" "\u2046"
                      "support" "\u2045"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u2045" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u2046" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u2046" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua8fb support"},
            {"text": "cafe menu guard3",
             "label": "customer \ua8fd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \U0001f151 support": 1, "customer \ua8fb support": 1, "customer \ua8fd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u2045" "\u2046",
                      "\u2046" "\u2045",
                      "\u2045" "\u2046" "\u2045"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_reversed_semicolon_close_up_two_asterisks_punctuation_separators_merge(self):
        # Regression: the reversed
        # semicolon, close up and two
        # asterisks aligned vertically
        # punctuation marks U+204F, U+2050
        # and U+2051 loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 3 assigned
        # forms folded. All are standalone
        # punctuation and none expands
        # through NFKC to letters or numbers,
        # so they fold; the commercial minus
        # sign and four, five and two dot
        # punctuation marks around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\u204f", "\u2050", "\u2051"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u204f" "customer" "\u2050"
                      "support" "\u204f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u204f" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u2050" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u2050" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard2",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard3",
             "label": "customer \ua8fb support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \U0001f151 support": 1, "customer \ua8fb support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u204f" "\u2050",
                      "\u2050" "\u204f",
                      "\u204f" "\u2050" "\u204f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_swung_dash_flower_three_dot_punctuation_separators_merge(self):
        # Regression: the swung dash,
        # flower punctuation mark and three
        # dot punctuation marks U+2053,
        # U+2055 and U+2056 loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 3 assigned
        # forms folded. All are standalone
        # punctuation and none expands
        # through NFKC to letters or numbers,
        # so they fold; the commercial minus
        # sign and four, five and two dot
        # punctuation marks around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\u2053", "\u2055", "\u2056"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2053" "customer" "\u2055"
                      "support" "\u2053"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u2053" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u2055" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u2055" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua8fb support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2052 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \U0001f151 support": 1, "customer \ua8fb support": 1, "customer \u2052 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u2053" "\u2055",
                      "\u2055" "\u2053",
                      "\u2053" "\u2055" "\u2053"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_four_five_two_dot_punctuation_separators_merge(self):
        # Regression: the four, five and two dot
        # punctuation marks U+2058, U+2059
        # and U+205A loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 3 assigned forms folded. All
        # are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the commercial minus
        # sign and four dot mark punctuation
        # marks around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\u2058", "\u2059", "\u205a"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2058" "customer" "\u2059"
                      "support" "\u2058"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u2058" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u2059" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u2059" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua8fb support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2052 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \U0001f151 support": 1, "customer \ua8fb support": 1, "customer \u2052 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u2058" "\u2059",
                      "\u2059" "\u2058",
                      "\u2058" "\u2059" "\u2058"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_four_dot_mark_dotted_cross_tricolon_vertical_four_dots_punctuation_separators_merge(self):
        # Regression: the four dot mark,
        # dotted cross, tricolon and
        # vertical four dots
        # punctuation marks U+205B,
        # U+205C, U+205D and U+205E loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 4 assigned forms folded. All
        # are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the commercial minus
        # sign and Coptic punctuation marks around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\u205b", "\u205c", "\u205d", "\u205e"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u205b" "customer" "\u205c"
                      "support" "\u205b"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u205b" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u205c" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u205c" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua8fb support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2052 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \U0001f151 support": 1, "customer \ua8fb support": 1, "customer \u2052 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u205b" "\u205c",
                      "\u205c" "\u205b",
                      "\u205b" "\u205c" "\u205b"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_coptic_old_nubian_full_stop_direct_indirect_question_verse_divider_punctuation_separators_merge(self):
        # Regression: the Coptic old Nubian
        # full stop, direct question mark,
        # indirect question mark and verse
        # divider punctuation marks U+2CF9,
        # U+2CFA, U+2CFB and U+2CFC loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 4 assigned forms folded. All
        # are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Coptic fraction one half and
        # Lisu punctuation marks around
        # them stay part of the label, as
        # do the enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\u2cf9", "\u2cfa", "\u2cfb", "\u2cfc"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2cf9" "customer" "\u2cfa"
                      "support" "\u2cf9"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u2cf9" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u2cfa" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u2cfa" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua8fb support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard4",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \U0001f151 support": 1, "customer \ua8fb support": 1, "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u2cf9" "\u2cfa",
                      "\u2cfa" "\u2cf9",
                      "\u2cf9" "\u2cfa" "\u2cf9"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_coptic_full_stop_morphological_divider_tifinagh_separator_katakana_hiragana_double_hyphen_punctuation_separators_merge(self):
        # Regression: the Coptic full stop,
        # Coptic morphological divider,
        # Tifinagh separator mark and
        # katakana-hiragana double hyphen
        # punctuation marks U+2CFE, U+2CFF,
        # U+2D70 and U+30A0 loaded as labels
        # distinct from "customer support",
        # splitting one class across
        # phantom labels; none of the 4
        # assigned forms folded. All are
        # standalone punctuation and none
        # expands through NFKC to letters
        # or numbers, so they fold; the
        # Coptic fraction one half and Lisu
        # punctuation marks around them
        # stay part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\u2cfe", "\u2cff", "\u2d70", "\u30a0"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2cfe" "customer" "\u2cff"
                      "support" "\u2cfe"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u2cfe" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u2cff" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u2cff" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua8fb support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard4",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \U0001f151 support": 1, "customer \ua8fb support": 1, "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u2cfe" "\u2cff",
                      "\u2cff" "\u2cfe",
                      "\u2cfe" "\u2cff" "\u2cfe"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_lisu_punctuation_comma_full_stop_separators_merge(self):
        # Regression: the Lisu punctuation
        # comma and Lisu punctuation full
        # stop marks U+A4FE and U+A4FF loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 2 assigned forms folded. Both
        # are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Slavonic asterisk, Cyrillic
        # kavyka and Bamum punctuation marks
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = ["\ua4fe", "\ua4ff"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua4fe" "customer" "\ua4ff"
                      "support" "\ua4fe"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ua4fe" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ua4ff" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ua4ff" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua8fb support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard4",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \U0001f151 support": 1, "customer \ua8fb support": 1, "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ua4fe" "\ua4ff",
                      "\ua4ff" "\ua4fe",
                      "\ua4fe" "\ua4ff" "\ua4fe"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_vai_comma_full_stop_question_mark_punctuation_separators_merge(self):
        # Regression: the Vai comma, Vai
        # full stop and Vai question mark
        # punctuation marks U+A60D, U+A60E
        # and U+A60F loaded as labels
        # distinct from "customer support",
        # splitting one class across
        # phantom labels; none of the 3
        # assigned forms folded. All are
        # standalone punctuation and none
        # expands through NFKC to letters
        # or numbers, so they fold; the
        # Slavonic asterisk, Cyrillic
        # kavyka and Bamum punctuation marks
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = ["\ua60d", "\ua60e", "\ua60f"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua60d" "customer" "\ua60e"
                      "support" "\ua60d"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ua60d" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ua60e" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ua60e" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua8fb support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard4",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \U0001f151 support": 1, "customer \ua8fb support": 1, "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ua60d" "\ua60e",
                      "\ua60e" "\ua60d",
                      "\ua60d" "\ua60e" "\ua60d"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_slavonic_asterisk_cyrillic_kavyka_punctuation_separators_merge(self):
        # Regression: the Slavonic asterisk
        # and Cyrillic kavyka punctuation
        # marks U+A673 and U+A67E loaded as
        # labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 2 assigned forms folded. Both
        # are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Bamum semicolon, Bamum
        # question mark and Devanagari
        # punctuation marks around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\ua673", "\ua67e"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua673" "customer" "\ua67e"
                      "support" "\ua673"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ua673" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ua67e" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ua67e" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua8fb support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard4",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \U0001f151 support": 1, "customer \ua8fb support": 1, "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ua673" "\ua67e",
                      "\ua67e" "\ua673",
                      "\ua673" "\ua67e" "\ua673"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_bamum_njaemli_full_stop_colon_comma_punctuation_separators_merge(self):
        # Regression: the Bamum njaemli,
        # Bamum full stop, Bamum colon and
        # Bamum comma punctuation marks
        # U+A6F2, U+A6F3, U+A6F4 and U+A6F5
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none
        # of the 4 assigned forms folded.
        # All are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Bamum semicolon, Bamum
        # question mark and Devanagari
        # punctuation marks around them stay
        # part of the label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\ua6f2", "\ua6f3", "\ua6f4", "\ua6f5"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua6f2" "customer" "\ua6f3"
                      "support" "\ua6f2"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ua6f2" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ua6f3" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ua6f3" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua8fb support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard4",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \U0001f151 support": 1, "customer \ua8fb support": 1, "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ua6f2" "\ua6f3",
                      "\ua6f3" "\ua6f2",
                      "\ua6f2" "\ua6f3" "\ua6f2"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_bamum_semicolon_question_mark_punctuation_separators_merge(self):
        # Regression: the Bamum semicolon
        # and Bamum question mark
        # punctuation marks U+A6F6 and
        # U+A6F7 loaded as
        # labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 2 assigned forms folded. Both
        # are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the ornate left and right
        # parenthesis punctuation marks
        # around them stay part of the
        # label, as do the
        # enclosed alphanumeric and
        # ideographic forms, the rupee sign
        # and the Kangxi radicals.
        seps = ["\ua6f6", "\ua6f7"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua6f6" "customer" "\ua6f7"
                      "support" "\ua6f6"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ua6f6" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ua6f7" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ua6f7" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua8fb support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard4",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \U0001f151 support": 1, "customer \ua8fb support": 1, "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ua6f6" "\ua6f7",
                      "\ua6f7" "\ua6f6",
                      "\ua6f6" "\ua6f7" "\ua6f6"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_devanagari_sign_pushpika_gap_filler_caret_sign_siddham_punctuation_separators_merge(self):
        # Regression: the Devanagari sign
        # pushpika, Devanagari gap filler,
        # Devanagari caret and Devanagari
        # sign siddham punctuation marks
        # U+A8F8, U+A8F9, U+A8FA and U+A8FC
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none
        # of the 4 assigned forms folded.
        # All are standalone punctuation and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the Devanagari headstroke and Jain
        # om letters and the ornate
        # parenthesis punctuation marks
        # around them stay part of the
        # label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = ["\ua8f8", "\ua8f9", "\ua8fa", "\ua8fc"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua8f8" "customer" "\ua8f9"
                      "support" "\ua8f8"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ua8f8" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ua8f9" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ua8f9" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua8fb support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard4",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \U0001f151 support": 1, "customer \ua8fb support": 1, "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ua8f8" "\ua8f9",
                      "\ua8f9" "\ua8f8",
                      "\ua8f8" "\ua8f9" "\ua8f8"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_ornate_left_right_parenthesis_punctuation_separators_merge(self):
        # Regression: the ornate left
        # parenthesis and ornate right
        # parenthesis punctuation marks
        # U+FD3E and U+FD3F loaded as
        # labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 2 assigned forms folded, and
        # they were the last unfolded
        # punctuation marks. Both are
        # standalone punctuation and none
        # expands through NFKC to letters
        # or numbers, so they fold; the
        # commercial minus sign, Coptic
        # fraction one half and Devanagari
        # headstroke letter stay part of
        # the label, as do the enclosed
        # alphanumeric and ideographic
        # forms, the rupee sign and the
        # Kangxi radicals.
        seps = ["\ufd3e", "\ufd3f"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ufd3e" "customer" "\ufd3f"
                      "support" "\ufd3e"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ufd3e" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ufd3f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ufd3f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f151 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua8fb support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard4",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer \U0001f150 support": 1, "customer \U0001f151 support": 1, "customer \ua8fb support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ufd3e" "\ufd3f",
                      "\ufd3f" "\ufd3e",
                      "\ufd3e" "\ufd3f" "\ufd3e"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_remaining_currency_symbol_separators_merge(self):
        # Regression: the remaining
        # currency symbols U+058F, U+060B,
        # U+07FE, U+07FF, U+09F2, U+09F3,
        # U+09FB, U+0AF1, U+0BF9, U+0E3F,
        # U+17DB, U+20C0, U+A838,
        # U+11FDD-U+11FE0, U+1E2FF and
        # U+1ECB0 loaded as labels distinct
        # from "customer support", splitting
        # one class across phantom labels;
        # none of the 19 assigned forms
        # folded, unlike the currency signs
        # already folded. All are standalone
        # currency symbols and none expands
        # through NFKC to letters or
        # numbers, so they fold; the rupee
        # sign U+20A8 and rial sign U+FDFC
        # stay, because they expand through
        # NFKC to the letters they
        # abbreviate, as do the commercial
        # minus sign, Coptic fraction one
        # half, enclosed alphanumeric and
        # ideographic forms and the Kangxi
        # radicals.
        seps = ["\u058f", "\u060b", "\u07fe", "\u07ff", "\u09f2", "\u09f3", "\u09fb", "\u0af1", "\u0bf9", "\u0e3f", "\u17db", "\u20c0", "\ua838", "\U00011fdd", "\U00011fde", "\U00011fdf", "\U00011fe0", "\U0001e2ff", "\U0001ecb0"]
        self.assertEqual(len(seps), 19)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 19, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u058f" "customer" "\u060b"
                      "support" "\u058f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u058f" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u060b" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u060b" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u058f" "\u060b",
                      "\u060b" "\u058f",
                      "\u058f" "\u060b" "\u058f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_cyrillic_thousands_armenian_eternity_other_symbol_separators_merge(self):
        # Regression: the Cyrillic thousands
        # sign and right-facing and
        # left-facing Armenian eternity signs
        # U+0482, U+058D and U+058E loaded as
        # labels distinct from "customer
        # support", splitting one class across
        # phantom labels; none of the 3
        # assigned forms folded. All are
        # standalone other symbols and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Arabic
        # other symbols, commercial minus
        # sign, Coptic fraction one half,
        # rupee and rial signs, enclosed
        # alphanumeric and ideographic forms
        # and the Kangxi radicals stay.
        seps = ["\u0482", "\u058d", "\u058e"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0482" "customer" "\u058d"
                      "support" "\u0482"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u0482" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u0482" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u0482" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0482" "\u058e",
                      "\u058e" "\u0482",
                      "\u0482" "\u058e" "\u0482"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_arabic_poetic_verse_misra_rub_el_hizb_sajdah_sindhi_other_symbol_separators_merge(self):
        # Regression: the Arabic poetic verse
        # sign, Arabic sign misra, Arabic
        # start of rub el hizb, Arabic place
        # of sajdah, Arabic sign Sindhi
        # ampersand and Arabic sign Sindhi
        # postposition men U+060E, U+060F,
        # U+06DE, U+06E9, U+06FD and U+06FE
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none
        # of the 6 assigned forms folded.
        # All are standalone other symbols
        # and none expands through NFKC to
        # letters or numbers, so they fold;
        # the Nko and Bengali other symbols,
        # commercial minus sign, Coptic
        # fraction one half, rupee and rial
        # signs, enclosed alphanumeric and
        # ideographic forms and the Kangxi
        # radicals stay.
        seps = ["\u060e", "\u060f", "\u06de", "\u06e9", "\u06fd", "\u06fe"]
        self.assertEqual(len(seps), 6)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u060e" "customer" "\u060f"
                      "support" "\u060e"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u060e" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u060e" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u060e" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u060e" "\u06fe",
                      "\u06fe" "\u060e",
                      "\u060e" "\u06fe" "\u060e"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_nko_oo_dennen_bengali_oriya_isshar_other_symbol_separators_merge(self):
        # Regression: the Nko symbol oo
        # dennen, Bengali isshar and Oriya
        # isshar other symbols U+07F6, U+09FA
        # and U+0B70 loaded as labels distinct
        # from "customer support", splitting
        # one class across phantom labels;
        # none of the 3 assigned forms
        # folded. All are standalone other
        # symbols and none expands through
        # NFKC to letters or numbers, so
        # they fold; the Tamil other symbols,
        # commercial minus sign, Coptic
        # fraction one half, rupee and rial
        # signs, enclosed alphanumeric and
        # ideographic forms and the Kangxi
        # radicals stay.
        seps = ["\u07f6", "\u09fa", "\u0b70"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u07f6" "customer" "\u0b70"
                      "support" "\u07f6"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u07f6" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u07f6" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u07f6" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u07f6" "\u0b70",
                      "\u0b70" "\u07f6",
                      "\u07f6" "\u0b70" "\u07f6"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_tamil_day_month_year_debit_credit_as_above_number_other_symbol_separators_merge(self):
        # Regression: the Tamil day sign,
        # Tamil month sign, Tamil year sign,
        # Tamil debit sign, Tamil credit
        # sign, Tamil as above sign and Tamil
        # number sign other symbols U+0BF3,
        # U+0BF4, U+0BF5, U+0BF6, U+0BF7,
        # U+0BF8 and U+0BFA loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 7 assigned
        # forms folded. All are standalone
        # other symbols and none expands
        # through NFKC to letters or numbers,
        # so they fold; the Telugu and
        # Malayalam other symbols, commercial
        # minus sign, Coptic fraction one
        # half, rupee and rial signs,
        # enclosed alphanumeric and
        # ideographic forms and the Kangxi
        # radicals stay.
        seps = ["\u0bf3", "\u0bf4", "\u0bf5", "\u0bf6", "\u0bf7", "\u0bf8", "\u0bfa"]
        self.assertEqual(len(seps), 7)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 7, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0bf3" "customer" "\u0bfa"
                      "support" "\u0bf3"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u0bf3" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u0bf3" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u0bf3" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0bf3" "\u0bfa",
                      "\u0bfa" "\u0bf3",
                      "\u0bf3" "\u0bfa" "\u0bf3"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_telugu_tuumu_malayalam_para_date_mark_other_symbol_separators_merge(self):
        # Regression: the Telugu sign tuumu,
        # Malayalam sign para and Malayalam
        # date mark other symbols U+0C7F,
        # U+0D4F and U+0D79 loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 3 assigned
        # forms folded. All are standalone
        # other symbols and none expands
        # through NFKC to letters or numbers,
        # so they fold; the Tibetan other
        # symbols, commercial minus sign,
        # Coptic fraction one half, rupee and
        # rial signs, enclosed alphanumeric
        # and ideographic forms and the
        # Kangxi radicals stay.
        seps = ["\u0c7f", "\u0d4f", "\u0d79"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0c7f" "customer" "\u0d79"
                      "support" "\u0c7f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u0c7f" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u0c7f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u0c7f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0c7f" "\u0d79",
                      "\u0d79" "\u0c7f",
                      "\u0c7f" "\u0d79" "\u0c7f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_tibetan_gter_yig_mgo_other_symbol_separators_merge(self):
        # Regression: the Tibetan mark gter
        # yig mgo truncated a, Tibetan mark
        # gter yig mgo -um rnam bcad ma and
        # Tibetan mark gter yig mgo -um gter
        # tsheg ma other symbols U+0F01,
        # U+0F02 and U+0F03 loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 3 assigned
        # forms folded. All are standalone
        # other symbols and none expands
        # through NFKC to letters or numbers,
        # so they fold; the remaining Tibetan
        # other symbols, commercial minus
        # sign, Coptic fraction one half,
        # rupee and rial signs, enclosed
        # alphanumeric and ideographic forms
        # and the Kangxi radicals stay.
        seps = ["\u0f01", "\u0f02", "\u0f03"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0f01" "customer" "\u0f03"
                      "support" "\u0f01"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u0f01" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u0f01" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u0f01" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0f01" "\u0f03",
                      "\u0f03" "\u0f01",
                      "\u0f01" "\u0f03" "\u0f01"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_tibetan_caret_logotype_astrological_other_symbol_separators_merge(self):
        # Regression: the Tibetan mark caret
        # -dzud rtags me long can, Tibetan
        # logotype sign chad rtags, Tibetan
        # logotype sign lhag rtags and
        # Tibetan astrological sign sgra
        # gcan -char rtags other symbols
        # U+0F13, U+0F15, U+0F16 and U+0F17
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none
        # of the 4 assigned forms folded.
        # All are standalone other symbols
        # and none expands through NFKC to
        # letters or numbers, so they fold;
        # the remaining Tibetan other
        # symbols, commercial minus sign,
        # Coptic fraction one half, rupee
        # and rial signs, enclosed
        # alphanumeric and ideographic forms
        # and the Kangxi radicals stay.
        seps = ["\u0f13", "\u0f15", "\u0f16", "\u0f17"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0f13" "customer" "\u0f17"
                      "support" "\u0f13"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u0f13" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u0f13" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u0f13" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0f13" "\u0f17",
                      "\u0f17" "\u0f13",
                      "\u0f13" "\u0f17" "\u0f13"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_tibetan_rdel_dkar_nag_other_symbol_separators_merge(self):
        # Regression: the Tibetan sign rdel
        # dkar gcig, rdel dkar gnyis, rdel
        # dkar gsum, rdel nag gcig, rdel nag
        # gnyis and rdel dkar rdel nag other
        # symbols U+0F1A, U+0F1B, U+0F1C,
        # U+0F1D, U+0F1E and U+0F1F loaded
        # as labels distinct from "customer
        # support", splitting one class
        # across phantom labels; none of
        # the 6 assigned forms folded. All
        # are standalone other symbols and
        # none expands through NFKC to
        # letters or numbers, so they fold;
        # the remaining Tibetan other
        # symbols, commercial minus sign,
        # Coptic fraction one half, rupee
        # and rial signs, enclosed
        # alphanumeric and ideographic forms
        # and the Kangxi radicals stay.
        seps = ["\u0f1a", "\u0f1b", "\u0f1c", "\u0f1d", "\u0f1e", "\u0f1f"]
        self.assertEqual(len(seps), 6)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0f1a" "customer" "\u0f1f"
                      "support" "\u0f1a"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u0f1a" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u0f1a" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u0f1a" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0f1a" "\u0f1f",
                      "\u0f1f" "\u0f1a",
                      "\u0f1a" "\u0f1f" "\u0f1a"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_tibetan_bsdus_caret_che_mgo_other_symbol_separators_merge(self):
        # Regression: the Tibetan mark bsdus
        # rtags, Tibetan mark caret -dzud
        # rtags bzhi mig can and Tibetan mark
        # che mgo other symbols U+0F34,
        # U+0F36 and U+0F38 loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 3 assigned
        # forms folded. All are standalone
        # other symbols and none expands
        # through NFKC to letters or numbers,
        # so they fold; the remaining Tibetan
        # other symbols, commercial minus
        # sign, Coptic fraction one half,
        # rupee and rial signs, enclosed
        # alphanumeric and ideographic forms
        # and the Kangxi radicals stay.
        seps = ["\u0f34", "\u0f36", "\u0f38"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0f34" "customer" "\u0f38"
                      "support" "\u0f34"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u0f34" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u0f34" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u0f34" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0f34" "\u0f38",
                      "\u0f38" "\u0f34",
                      "\u0f34" "\u0f38" "\u0f34"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_tibetan_ku_ru_kha_other_symbol_separators_merge(self):
        # Regression: the Tibetan ku ru kha
        # and Tibetan ku ru kha bzhi mig can
        # other symbols U+0FBE and U+0FBF
        # loaded as labels distinct from
        # "customer support", splitting one
        # class across phantom labels; none
        # of the 2 assigned forms folded.
        # Both are standalone other symbols
        # and neither expands through NFKC
        # to letters or numbers, so they
        # fold; the remaining Tibetan other
        # symbols, commercial minus sign,
        # Coptic fraction one half, rupee
        # and rial signs, enclosed
        # alphanumeric and ideographic forms
        # and the Kangxi radicals stay.
        seps = ["\u0fbe", "\u0fbf"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0fbe" "customer" "\u0fbf"
                      "support" "\u0fbe"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u0fbe" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u0fbe" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u0fbe" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0fbe" "\u0fbf",
                      "\u0fbf" "\u0fbe",
                      "\u0fbe" "\u0fbf" "\u0fbe"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_tibetan_cantillation_dril_bu_rdo_rje_other_symbol_separators_merge(self):
        # Regression: the Tibetan cantillation
        # sign heavy beat, light beat, cang
        # te-u and sbub -chal and Tibetan
        # symbol dril bu and rdo rje other
        # symbols U+0FC0, U+0FC1, U+0FC2,
        # U+0FC3, U+0FC4 and U+0FC5 loaded as
        # labels distinct from "customer
        # support", splitting one class across
        # phantom labels; none of the 6
        # assigned forms folded. All are
        # standalone other symbols and none
        # expands through NFKC to letters or
        # numbers, so they fold; the Tibetan
        # symbol padma gdan combining mark
        # U+0FC6, the remaining Tibetan other
        # symbols, commercial minus sign,
        # Coptic fraction one half, rupee and
        # rial signs, enclosed alphanumeric
        # and ideographic forms and the
        # Kangxi radicals stay.
        seps = ["\u0fc0", "\u0fc1", "\u0fc2", "\u0fc3", "\u0fc4", "\u0fc5"]
        self.assertEqual(len(seps), 6)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0fc0" "customer" "\u0fc5"
                      "support" "\u0fc0"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u0fc0" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u0fc0" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u0fc0" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0fc0" "\u0fc5",
                      "\u0fc5" "\u0fc0",
                      "\u0fc0" "\u0fc5" "\u0fc0"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_tibetan_rdo_rje_rgya_gram_phur_pa_nor_bu_other_symbol_separators_merge(self):
        # Regression: the Tibetan symbol rdo
        # rje rgya gram, phur pa, nor bu, nor
        # bu nyis -khyil, nor bu gsum -khyil
        # and nor bu bzhi -khyil other
        # symbols U+0FC7, U+0FC8, U+0FC9,
        # U+0FCA, U+0FCB and U+0FCC loaded as
        # labels distinct from "customer
        # support", splitting one class across
        # phantom labels; none of the 6
        # assigned forms folded. All are
        # standalone other symbols and none
        # expands through NFKC to letters or
        # numbers, so they fold; the remaining
        # Tibetan other symbols, commercial
        # minus sign, Coptic fraction one
        # half, rupee and rial signs, enclosed
        # alphanumeric and ideographic forms
        # and the Kangxi radicals stay.
        seps = ["\u0fc7", "\u0fc8", "\u0fc9", "\u0fca", "\u0fcb", "\u0fcc"]
        self.assertEqual(len(seps), 6)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0fc7" "customer" "\u0fcc"
                      "support" "\u0fc7"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u0fc7" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u0fc7" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u0fc7" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0fc7" "\u0fcc",
                      "\u0fcc" "\u0fc7",
                      "\u0fc7" "\u0fcc" "\u0fc7"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_tibetan_rdel_nag_other_symbol_separators_merge(self):
        # Regression: the Tibetan sign rdel nag
        # rdel dkar and Tibetan sign rdel nag
        # gsum other symbols U+0FCE and
        # U+0FCF loaded as labels distinct
        # from "customer support", splitting
        # one class across phantom labels;
        # neither of the 2 assigned forms
        # folded. Both are standalone other
        # symbols and none expands through
        # NFKC to letters or numbers, so they
        # fold; the remaining other symbols,
        # commercial minus sign, Coptic
        # fraction one half, rupee and rial
        # signs, enclosed alphanumeric and
        # ideographic forms and the Kangxi
        # radicals stay.
        seps = ["\u0fce", "\u0fcf"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0fce" "customer" "\u0fcf"
                      "support" "\u0fce"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u0fce" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u0fce" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u0fce" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0fce" "\u0fcf",
                      "\u0fcf" "\u0fce",
                      "\u0fce" "\u0fcf" "\u0fce"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_svasti_sign_other_symbol_separators_merge(self):
        # Regression: the right-facing svasti
        # sign, left-facing svasti sign,
        # right-facing svasti sign with dots
        # and left-facing svasti sign with
        # dots other symbols U+0FD5, U+0FD6,
        # U+0FD7 and U+0FD8 loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 4 assigned forms
        # folded. All are standalone other
        # symbols and none expands through
        # NFKC to letters or numbers, so they
        # fold; the remaining other symbols,
        # commercial minus sign, Coptic
        # fraction one half, rupee and rial
        # signs, enclosed alphanumeric and
        # ideographic forms and the Kangxi
        # radicals stay.
        seps = ["\u0fd5", "\u0fd6", "\u0fd7", "\u0fd8"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u0fd5" "customer" "\u0fd8"
                      "support" "\u0fd5"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u0fd5" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u0fd5" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u0fd5" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u0fd5" "\u0fd8",
                      "\u0fd8" "\u0fd5",
                      "\u0fd5" "\u0fd8" "\u0fd5"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_myanmar_shan_symbol_other_symbol_separators_merge(self):
        # Regression: the Myanmar symbol shan one
        # and Myanmar symbol shan exclamation
        # other symbols U+109E and U+109F loaded
        # as labels distinct from "customer
        # support", splitting one class across
        # phantom labels; neither of the 2
        # assigned forms folded. Both are
        # standalone other symbols and none
        # expands through NFKC to letters or
        # numbers, so they fold; the remaining
        # other symbols, commercial minus sign,
        # Coptic fraction one half, rupee and
        # rial signs, enclosed alphanumeric and
        # ideographic forms and the Kangxi
        # radicals stay.
        seps = ["\u109e", "\u109f"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u109e" "customer" "\u109f"
                      "support" "\u109e"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u109e" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u109e" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u109e" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u109e" "\u109f",
                      "\u109f" "\u109e",
                      "\u109e" "\u109f" "\u109e"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_ethiopic_tonal_mark_other_symbol_separators_merge(self):
        # Regression: the Ethiopic tonal mark
        # yizet, deret, rikrik, short rikrik,
        # difat, kenat, chiret, hidet,
        # deret-hidet and kurt other symbols
        # U+1390, U+1391, U+1392, U+1393,
        # U+1394, U+1395, U+1396, U+1397,
        # U+1398 and U+1399 loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; none of the 10 assigned forms
        # folded. All are standalone other
        # symbols and none expands through
        # NFKC to letters or numbers, so they
        # fold; the remaining other symbols,
        # commercial minus sign, Coptic
        # fraction one half, rupee and rial
        # signs, enclosed alphanumeric and
        # ideographic forms and the Kangxi
        # radicals stay.
        seps = ["\u1390", "\u1391", "\u1392", "\u1393", "\u1394", "\u1395", "\u1396", "\u1397", "\u1398", "\u1399"]
        self.assertEqual(len(seps), 10)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 10, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1390" "customer" "\u1399"
                      "support" "\u1390"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u1390" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u1390" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u1390" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1390" "\u1399",
                      "\u1399" "\u1390",
                      "\u1390" "\u1399" "\u1390"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_canadian_chi_limbu_loo_other_symbol_separators_merge(self):
        # Regression: the Canadian syllabics chi
        # sign and Limbu sign loo other symbols
        # U+166D and U+1940 loaded as labels
        # distinct from "customer support",
        # splitting one class across phantom
        # labels; neither of the 2 assigned forms
        # folded. Both are standalone other
        # symbols and none expands through NFKC
        # to letters or numbers, so they fold;
        # the remaining other symbols,
        # commercial minus sign, Coptic
        # fraction one half, rupee and rial
        # signs, enclosed alphanumeric and
        # ideographic forms and the Kangxi
        # radicals stay.
        seps = ["\u166d", "\u1940"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u166d" "customer" "\u1940"
                      "support" "\u166d"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u166d" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u166d" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u166d" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u166d" "\u1940",
                      "\u1940" "\u166d",
                      "\u166d" "\u1940" "\u166d"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_new_tai_lue_sign_other_symbol_separators_merge(self):
        # Regression: the New Tai Lue sign lae
        # and New Tai Lue sign laev other
        # symbols U+19DE and U+19DF loaded as
        # labels distinct from "customer
        # support", splitting one class across
        # phantom labels; neither of the 2
        # assigned forms folded. Both are
        # standalone other symbols and none
        # expands through NFKC to letters or
        # numbers, so they fold; the remaining
        # other symbols, commercial minus sign,
        # Coptic fraction one half, rupee and
        # rial signs, enclosed alphanumeric and
        # ideographic forms and the Kangxi
        # radicals stay.
        seps = ["\u19de", "\u19df"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u19de" "customer" "\u19df"
                      "support" "\u19de"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u19de" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u19de" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u19de" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u19de" "\u19df",
                      "\u19df" "\u19de",
                      "\u19de" "\u19df" "\u19de"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_khmer_koet_other_symbol_separators_merge(self):
        # Regression: the Khmer symbol pathamasat and koet other
        # symbols U+19E0-U+19EF loaded as
        # labels distinct from "customer
        # support", splitting one class across
        # phantom labels; none of the 16
        # assigned forms folded. All are
        # standalone other symbols and none
        # expands through NFKC to letters or
        # numbers, so they fold; the remaining
        # other symbols, commercial minus sign,
        # Coptic fraction one half, rupee and
        # rial signs, enclosed alphanumeric and
        # ideographic forms and the Kangxi
        # radicals stay.
        seps = ["\u19e0", "\u19e1", "\u19e2", "\u19e3", "\u19e4",
                "\u19e5", "\u19e6", "\u19e7", "\u19e8", "\u19e9",
                "\u19ea", "\u19eb", "\u19ec", "\u19ed", "\u19ee",
                "\u19ef"]
        self.assertEqual(len(seps), 16)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 16, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u19e0" "customer" "\u19ef"
                      "support" "\u19e0"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u19e0" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u19e0" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u19e0" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u19e0" "\u19ef",
                      "\u19ef" "\u19e0",
                      "\u19e0" "\u19ef" "\u19e0"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_khmer_roc_other_symbol_separators_merge(self):
        # Regression: the Khmer symbol tuteyasat and roc other
        # symbols U+19F0-U+19FF loaded as
        # labels distinct from "customer
        # support", splitting one class across
        # phantom labels; none of the 16
        # assigned forms folded. All are
        # standalone other symbols and none
        # expands through NFKC to letters or
        # numbers, so they fold; the remaining
        # other symbols, commercial minus sign,
        # Coptic fraction one half, rupee and
        # rial signs, enclosed alphanumeric and
        # ideographic forms and the Kangxi
        # radicals stay.
        seps = ["\u19f0", "\u19f1", "\u19f2", "\u19f3", "\u19f4",
                "\u19f5", "\u19f6", "\u19f7", "\u19f8", "\u19f9",
                "\u19fa", "\u19fb", "\u19fc", "\u19fd", "\u19fe",
                "\u19ff"]
        self.assertEqual(len(seps), 16)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 16, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u19f0" "customer" "\u19ff"
                      "support" "\u19f0"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u19f0" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u19f0" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u19f0" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u19f0" "\u19ff",
                      "\u19ff" "\u19f0",
                      "\u19f0" "\u19ff" "\u19f0"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_balinese_musical_dong_dang_gede_other_symbol_separators_merge(self):
        # Regression: the Balinese musical symbol dong through
        # dang gede other symbols U+1B61-U+1B6A loaded as
        # labels distinct from "customer
        # support", splitting one class across
        # phantom labels; none of the 10
        # assigned forms folded. All are
        # standalone other symbols and none
        # expands through NFKC to letters or
        # numbers, so they fold; the remaining
        # other symbols, commercial minus sign,
        # Coptic fraction one half, rupee and
        # rial signs, enclosed alphanumeric and
        # ideographic forms and the Kangxi
        # radicals stay.
        seps = ["\u1b61", "\u1b62", "\u1b63", "\u1b64", "\u1b65",
                "\u1b66", "\u1b67", "\u1b68", "\u1b69", "\u1b6a"]
        self.assertEqual(len(seps), 10)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 10, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1b61" "customer" "\u1b6a"
                      "support" "\u1b61"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u1b61" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u1b61" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u1b61" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1b61" "\u1b6a",
                      "\u1b6a" "\u1b61",
                      "\u1b61" "\u1b6a" "\u1b61"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_balinese_musical_hand_other_symbol_separators_merge(self):
        # Regression: the Balinese musical symbol right-hand
        # and left-hand other symbols U+1B74-U+1B7C loaded as
        # labels distinct from "customer
        # support", splitting one class across
        # phantom labels; none of the 9
        # assigned forms folded. All are
        # standalone other symbols and none
        # expands through NFKC to letters or
        # numbers, so they fold; the remaining
        # other symbols, commercial minus sign,
        # Coptic fraction one half, rupee and
        # rial signs, enclosed alphanumeric and
        # ideographic forms and the Kangxi
        # radicals stay.
        seps = ["\u1b74", "\u1b75", "\u1b76", "\u1b77", "\u1b78",
                "\u1b79", "\u1b7a", "\u1b7b", "\u1b7c"]
        self.assertEqual(len(seps), 9)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 9, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u1b74" "customer" "\u1b7c"
                      "support" "\u1b74"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u1b74" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u1b74" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u1b74" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u1b74" "\u1b7c",
                      "\u1b7c" "\u1b74",
                      "\u1b74" "\u1b7c" "\u1b74"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_letterlike_centre_line_ounce_other_symbol_separators_merge(self):
        # Regression: the centre line symbol through ounce sign other symbols
        # U+2104, U+2108, U+2114, U+2117, U+211E, U+211F, U+2123 and U+2125 loaded as
        # labels distinct from "customer
        # support", splitting one class across
        # phantom labels; none of the 8
        # assigned forms folded. All are
        # standalone other symbols and none
        # expands through NFKC to letters or
        # numbers, so they fold; the NFKC-
        # expanding letterlike forms, the
        # remaining other symbols, commercial
        # minus sign, Coptic fraction one half,
        # rupee and rial signs, enclosed
        # alphanumeric and ideographic forms
        # and the Kangxi radicals stay.
        seps = ["\u2104", "\u2108", "\u2114", "\u2117", "\u211e",
                "\u211f", "\u2123", "\u2125"]
        self.assertEqual(len(seps), 8)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 8, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2104" "customer" "\u2125"
                      "support" "\u2104"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u2104" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u2104" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u2104" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u2100 support"},
            {"text": "cafe menu guard5",
             "label": "customer \u2122 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a c support": 1,
                          "customer tm support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u2104" "\u2125",
                      "\u2125" "\u2104",
                      "\u2104" "\u2125" "\u2104"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_letterlike_inverted_ohm_samaritan_source_other_symbol_separators_merge(self):
        # Regression: the inverted ohm sign through symbol for samaritan source other symbols
        # U+2127, U+2129, U+212E, U+213A, U+214A, U+214C, U+214D and U+214F loaded as
        # labels distinct from "customer
        # support", splitting one class across
        # phantom labels; none of the 8
        # assigned forms folded. All are
        # standalone other symbols and none
        # expands through NFKC to letters or
        # numbers, so they fold; the NFKC-
        # expanding letterlike forms, the
        # remaining other symbols, commercial
        # minus sign, Coptic fraction one half,
        # rupee and rial signs, enclosed
        # alphanumeric and ideographic forms
        # and the Kangxi radicals stay.
        seps = ["\u2127", "\u2129", "\u212e", "\u213a", "\u214a",
                "\u214c", "\u214d", "\u214f"]
        self.assertEqual(len(seps), 8)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 8, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2127" "customer" "\u214f"
                      "support" "\u2127"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u2127" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u2127" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u2127" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u2100 support"},
            {"text": "cafe menu guard5",
             "label": "customer \u2122 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a c support": 1,
                          "customer tm support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u2127" "\u214f",
                      "\u214f" "\u2127",
                      "\u2127" "\u214f" "\u2127"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_turned_digit_other_symbol_separators_merge(self):
        # Regression: the turned digit two and turned digit three other symbols
        # U+218A and U+218B loaded as labels distinct from "customer
        # support", splitting one class across phantom labels; neither
        # of the 2 assigned forms folded. Both are standalone other
        # symbols and neither expands through NFKC to letters or
        # numbers, so they fold; the parenthesized and circled letter
        # other symbols, the remaining other symbols, commercial
        # minus sign, Coptic fraction one half, rupee and rial signs,
        # enclosed alphanumeric and ideographic forms and the CJK
        # and Kangxi radicals stay.
        seps = ["\u218a", "\u218b"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u218a" "customer" "\u218b"
                      "support" "\u218a"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u218a" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u218a" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u218a" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u218a" "\u218b",
                      "\u218b" "\u218a",
                      "\u218a" "\u218b" "\u218a"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_coptic_symbol_mi_ro_shima_sima_other_symbol_separators_merge(self):
        # Regression: the Coptic symbol mi ro through shima sima other symbols
        # U+2CE5-U+2CEA loaded as labels distinct from "customer
        # support", splitting one class across phantom labels; none
        # of the 6 assigned forms folded. All are standalone other
        # symbols and none expands through NFKC to letters or
        # numbers, so they fold; the parenthesized and circled letter
        # other symbols, the remaining other symbols, commercial
        # minus sign, Coptic fraction one half, rupee and rial signs,
        # enclosed alphanumeric and ideographic forms and the CJK
        # and Kangxi radicals stay.
        seps = ["\u2ce5", "\u2ce6", "\u2ce7", "\u2ce8", "\u2ce9", "\u2cea"]
        self.assertEqual(len(seps), 6)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 6, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u2ce5" "customer" "\u2cea"
                      "support" "\u2ce5"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u2ce5" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u2ce5" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u2ce5" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u2ce5" "\u2cea",
                      "\u2cea" "\u2ce5",
                      "\u2ce5" "\u2cea" "\u2ce5"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )



    def test_label_ideographic_annotation_linking_reverse_other_symbol_separators_merge(self):
        # Regression: the ideographic annotation linking mark and
        # reverse mark other symbols U+3190 and U+3191 loaded as
        # labels distinct from "customer support", splitting one
        # class across phantom labels; neither of the 2 assigned
        # forms folded. Both are standalone other symbols and
        # neither expands through NFKC to letters or numbers, so
        # they fold; the enclosed CJK and Korean other symbols,
        # the remaining other symbols, commercial minus sign,
        # Coptic fraction one half, rupee and rial signs, enclosed
        # alphanumeric and ideographic forms and the CJK and
        # Kangxi radicals stay.
        seps = ["\u3190", "\u3191"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u3190" "customer" "\u3191"
                      "support" "\u3190"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u3190" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u3191" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u3191" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u3190" "\u3191",
                      "\u3191" "\u3190",
                      "\u3190" "\u3191" "\u3190"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_syloti_nagri_poetry_mark_other_symbol_separators_merge(self):
        # Regression: the Syloti Nagri poetry mark other symbols
        # U+A828-U+A82B loaded as labels distinct from "customer
        # support", splitting one class across phantom labels;
        # none of the 4 assigned forms folded. All are standalone
        # other symbols and none expands through NFKC to letters
        # or numbers, so they fold; the North Indic mark other
        # symbols, the remaining other symbols, commercial minus
        # sign, Coptic fraction one half, rupee and rial signs,
        # enclosed alphanumeric and ideographic forms and the CJK
        # and Kangxi radicals stay.
        seps = ["\ua828", "\ua829", "\ua82a", "\ua82b"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua828" "customer" "\ua82b"
                      "support" "\ua828"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ua828" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ua82b" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ua82b" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ua828" "\ua82b",
                      "\ua82b" "\ua828",
                      "\ua828" "\ua82b" "\ua828"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_korean_standard_symbol_other_symbol_separators_merge(self):
        # Regression: the Korean standard symbol other symbol
        # U+327F loaded as a label distinct from "customer
        # support", splitting one class across phantom labels;
        # the 1 assigned form did not fold. It is a standalone
        # other symbol and does not expand through NFKC to
        # letters or numbers, so it folds; the enclosed CJK and
        # Korean other symbols, the remaining other symbols,
        # commercial minus sign, Coptic fraction one half,
        # rupee and rial signs, enclosed alphanumeric and
        # ideographic forms and the CJK and Kangxi radicals
        # stay.
        seps = ["\u327f"]
        self.assertEqual(len(seps), 1)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps * 2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u327f" "customer" "\u327f"
                      "support" "\u327f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u327f" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u327f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u327f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u327f" "\u327f",
                      "\u327f" "\u327f",
                      "\u327f" "\u327f" "\u327f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_north_indic_quarter_placeholder_quantity_mark_other_symbol_separators_merge(self):
        # Regression: the North Indic quarter, placeholder and
        # quantity mark other symbols U+A836, U+A837 and U+A839
        # loaded as labels distinct from "customer support",
        # splitting one class across phantom labels; none of
        # the 3 assigned forms folded. All are standalone other
        # symbols and none expands through NFKC to letters or
        # numbers, so they fold; the Myanmar Aiton symbol other
        # symbols, the remaining other symbols, commercial
        # minus sign, Coptic fraction one half, rupee and rial
        # signs, enclosed alphanumeric and ideographic forms
        # and the CJK and Kangxi radicals stay.
        seps = ["\ua836", "\ua837", "\ua839"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua836" "customer" "\ua839"
                      "support" "\ua836"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ua836" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ua839" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ua839" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ua836" "\ua839",
                      "\ua839" "\ua836",
                      "\ua836" "\ua839" "\ua836"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_myanmar_symbol_aiton_other_symbol_separators_merge(self):
        # Regression: the Myanmar symbol Aiton other symbols
        # U+AA77, U+AA78 and U+AA79 loaded as labels distinct
        # from "customer support", splitting one class across
        # phantom labels; none of the 3 assigned forms folded.
        # All are standalone other symbols and none expands
        # through NFKC to letters or numbers, so they fold; the
        # Manichaean sign ud other symbol, the remaining other
        # symbols, commercial
        # minus sign, Coptic fraction one half, rupee and rial
        # signs, enclosed alphanumeric and ideographic forms
        # and the CJK and Kangxi radicals stay.
        seps = ["\uaa77", "\uaa78", "\uaa79"]
        self.assertEqual(len(seps), 3)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 3, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\uaa77" "customer" "\uaa79"
                      "support" "\uaa77"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\uaa77" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\uaa79" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\uaa79" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\uaa77" "\uaa79",
                      "\uaa79" "\uaa77",
                      "\uaa77" "\uaa79" "\uaa77"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_arabic_ligature_other_symbol_separators_merge(self):
        # Regression: the Arabic ligature other symbols
        # U+FD40-U+FD4F, U+FDCF and U+FDFD-U+FDFF loaded as
        # labels distinct from "customer support", splitting
        # one class across phantom labels; none of the 20
        # assigned forms folded. All are standalone other
        # symbols and none expands through NFKC to letters or
        # numbers, so they fold; the Arabic ligature letter
        # forms, the Manichaean sign ud other symbol, the
        # remaining other symbols, commercial minus sign,
        # Coptic fraction one half, rupee and rial signs,
        # enclosed alphanumeric
        # and ideographic forms and the CJK and Kangxi
        # radicals stay.
        seps = [
            "\ufd40", "\ufd41", "\ufd42", "\ufd43", "\ufd44",
            "\ufd45", "\ufd46", "\ufd47", "\ufd48", "\ufd49",
            "\ufd4a", "\ufd4b", "\ufd4c", "\ufd4d", "\ufd4e",
            "\ufd4f", "\ufdcf", "\ufdfd", "\ufdfe", "\ufdff",
        ]
        self.assertEqual(len(seps), 20)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 20, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ufd40" "customer" "\ufdff"
                      "support" "\ufdcf"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ufd40" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ufdff" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ufdff" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu guard7",
             "label": "customer \ufdf2 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer الله support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ufd40" "\ufdff",
                      "\ufdff" "\ufd40",
                      "\ufd40" "\ufdcf" "\ufdff"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_object_replacement_character_other_symbol_separators_merge(self):
        # Regression: the object replacement and replacement
        # character other symbols U+FFFC and U+FFFD loaded as
        # labels distinct from "customer support", splitting
        # one class across phantom labels; none of the 2
        # assigned forms folded. Both are standalone other
        # symbols and neither expands through NFKC to letters
        # or numbers, so they fold; the Manichaean sign ud
        # other symbol, the remaining other symbols,
        # commercial minus sign, Coptic fraction one half,
        # rupee and rial signs, enclosed alphanumeric and
        # ideographic forms and the CJK and Kangxi radicals
        # stay.
        seps = ["\ufffc", "\ufffd"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ufffc" "customer" "\ufffd"
                      "support" "\ufffc"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ufffc" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ufffd" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ufffd" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\ufffc" "\ufffd",
                      "\ufffd" "\ufffc",
                      "\ufffc" "\ufffd" "\ufffc"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_palmyrene_fleuron_other_symbol_separators_merge(self):
        # Regression: the Palmyrene left-pointing and
        # right-pointing fleuron other symbols U+10877 and
        # U+10878 loaded as labels distinct from "customer
        # support", splitting one class across phantom
        # labels; none of the 2 assigned forms folded. Both
        # are standalone other symbols and neither expands
        # through NFKC to letters or numbers, so they fold;
        # the Manichaean sign ud other symbol, the remaining
        # other symbols, commercial minus sign, Coptic
        # fraction one half, rupee and rial signs, enclosed
        # alphanumeric and ideographic forms and the CJK and
        # Kangxi radicals stay.
        seps = ["\U00010877", "\U00010878"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00010877" "customer" "\U00010878"
                      "support" "\U00010877"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00010877" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00010878" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00010878" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00010877" "\U00010878",
                      "\U00010878" "\U00010877",
                      "\U00010877" "\U00010878" "\U00010877"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_manichaean_sign_ud_ahom_symbol_vi_other_symbol_separators_merge(self):
        # Regression: the Manichaean sign ud and Ahom symbol vi
        # other symbols U+10AC8 and U+1173F loaded as labels
        # distinct from "customer support", splitting one class
        # across phantom labels; none of the 2 assigned forms
        # folded. Both are standalone other symbols and neither
        # expands through NFKC to letters or numbers, so they
        # fold; the Pahawh Hmong sign other symbol, the
        # remaining other symbols, commercial minus sign, Coptic
        # fraction one half, rupee and rial signs, enclosed
        # alphanumeric and ideographic forms and the CJK and
        # Kangxi radicals stay.
        seps = ["\U00010ac8", "\U0001173f"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00010ac8" "customer" "\U0001173f"
                      "support" "\U00010ac8"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00010ac8" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001173f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001173f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00010ac8" "\U0001173f",
                      "\U0001173f" "\U00010ac8",
                      "\U00010ac8" "\U0001173f" "\U0001173f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_tamil_sign_other_symbol_separators_merge(self):
        # Regression: the Tamil sign other symbols
        # U+11FD5-U+11FDC and U+11FE1-U+11FF1 loaded as labels
        # distinct from "customer support", splitting one class
        # across phantom labels; none of the 25 assigned forms
        # folded. All are standalone other symbols and none
        # expands through NFKC to letters or numbers, so they
        # fold; the Pahawh Hmong sign other symbol, the
        # remaining other symbols, commercial minus sign, Coptic
        # fraction one half, rupee and rial signs, enclosed
        # alphanumeric and ideographic forms and the CJK and
        # Kangxi radicals stay.
        seps = ["\U00011fd5", "\U00011fd6", "\U00011fd7", "\U00011fd8", 
                "\U00011fd9", "\U00011fda", "\U00011fdb", "\U00011fdc", 
                "\U00011fe1", "\U00011fe2", "\U00011fe3", "\U00011fe4", 
                "\U00011fe5", "\U00011fe6", "\U00011fe7", "\U00011fe8", 
                "\U00011fe9", "\U00011fea", "\U00011feb", "\U00011fec", 
                "\U00011fed", "\U00011fee", "\U00011fef", "\U00011ff0", 
                "\U00011ff1"]
        self.assertEqual(len(seps), 25)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 25, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00011fd5" "customer" "\U00011ff1"
                      "support" "\U00011fd5"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00011fd5" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00011ff1" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00011ff1" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00011fd5" "\U00011ff1",
                      "\U00011ff1" "\U00011fd5",
                      "\U00011fd5" "\U00011fe5" "\U00011ff1"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_pahawh_hmong_sign_other_symbol_separators_merge(self):
        # Regression: the Pahawh Hmong sign other symbols
        # U+16B3C-U+16B3F and U+16B45 loaded as labels
        # distinct from "customer support", splitting one class
        # across phantom labels; none of the 5 assigned forms
        # folded. All are standalone other symbols and none
        # expands through NFKC to letters or numbers, so they
        # fold; the circled zero with slash other symbol, the
        # remaining other symbols, commercial minus sign, Coptic
        # fraction one half, rupee and rial signs, enclosed
        # alphanumeric and ideographic forms and the CJK and
        # Kangxi radicals stay.
        seps = ["\U00016b3c", "\U00016b3d", "\U00016b3e", "\U00016b3f",
                "\U00016b45"]
        self.assertEqual(len(seps), 5)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 5, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U00016b3c" "customer" "\U00016b45"
                      "support" "\U00016b3c"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U00016b3c" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U00016b45" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U00016b45" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U00016b3c" "\U00016b45",
                      "\U00016b45" "\U00016b3c",
                      "\U00016b3c" "\U00016b3e" "\U00016b45"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_duployan_nyiakeng_siyaq_other_symbol_separators_merge(self):
        # Regression: the Duployan sign o with cross, Nyiakeng Puachue Hmong circled ca, Indic Siyaq placeholder and Ottoman Siyaq marratan other symbols
        # U+1BC9C, U+1E14F, U+1ECAC and U+1ED2E loaded as labels
        # distinct from "customer support", splitting one class
        # across phantom labels; none of the 4 assigned forms
        # folded. All are standalone other symbols and none
        # expands through NFKC to letters or numbers, so they
        # fold; the circled zero with slash other symbol, the
        # remaining other symbols, commercial minus sign, Coptic
        # fraction one half, rupee and rial signs, enclosed
        # alphanumeric and ideographic forms and the CJK and
        # Kangxi radicals stay.
        seps = ["\U0001bc9c", "\U0001e14f", "\U0001ecac", "\U0001ed2e"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001bc9c" "customer" "\U0001ed2e"
                      "support" "\U0001bc9c"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001bc9c" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001ed2e" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001ed2e" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U0001bc9c" "\U0001ed2e",
                      "\U0001ed2e" "\U0001bc9c",
                      "\U0001bc9c" "\U0001ecac" "\U0001ed2e"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )


    def test_label_circled_copyleft_other_symbol_separators_merge(self):
        # Regression: the circled zero with slash, circled anticlockwise arrow, circled dollar sign with overlaid backslash and copyleft other symbols
        # U+1F10D, U+1F10E, U+1F10F, U+1F12F loaded as labels
        # distinct from "customer support", splitting one class
        # across phantom labels; none of the 4 assigned forms
        # folded. All are standalone other symbols and none
        # expands through NFKC to letters or numbers, so they
        # fold; the negative circled letter other symbols, the
        # remaining other symbols, commercial minus sign, Coptic
        # fraction one half, rupee and rial signs, enclosed
        # alphanumeric and ideographic forms and the CJK and
        # Kangxi radicals stay.
        seps = ["\U0001f10d", "\U0001f10e", "\U0001f10f", "\U0001f12f"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001f10d" "customer" "\U0001f12f"
                      "support" "\U0001f10d"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001f10d" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001f12f" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001f12f" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U0001f10d" "\U0001f12f",
                      "\U0001f12f" "\U0001f10d",
                      "\U0001f10d" "\U0001f10f" "\U0001f12f"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_circled_human_mask_work_other_symbol_separators_merge(self):
        # Regression: the circled human figure and mask work other symbols
        # U+1F16F, U+1F1AD loaded as labels
        # distinct from "customer support", splitting one class
        # across phantom labels; none of the 2 assigned forms
        # folded. All are standalone other symbols and none
        # expands through NFKC to letters or numbers, so they
        # fold; the negative circled letter other symbols, the
        # remaining other symbols, commercial minus sign, Coptic
        # fraction one half, rupee and rial signs, enclosed
        # alphanumeric and ideographic forms and the CJK and
        # Kangxi radicals stay.
        seps = ["\U0001f16f", "\U0001f1ad"]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 2, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\U0001f16f" "customer" "\U0001f1ad"
                      "support" "\U0001f16f"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001f16f" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001f1ad" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001f1ad" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\U0001f16f" "\U0001f1ad",
                      "\U0001f1ad" "\U0001f16f",
                      "\U0001f16f" "\U0001f16f" "\U0001f1ad"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_fullwidth_halfwidth_symbol_separators_merge(self):
        # Regression pin: the fullwidth broken bar U+FFE4 and the
        # halfwidth forms light vertical U+FFE8, black square
        # U+FFED and white circle U+FFEE folded only incidentally,
        # through NFKC to the broken bar U+00A6, box drawing light
        # vertical U+2502, black square U+25A0 and white circle
        # U+25CB separators, with no test pinning any of the 4;
        # removing a target would silently split one class across
        # phantom labels. The fullwidth macron U+FFE3, which
        # expands through NFKC to a space and a combining macron,
        # the fullwidth not sign U+FFE2, which expands to the not
        # sign U+00AC, the negative circled letter other symbols,
        # commercial minus sign, Coptic fraction one half, rupee
        # and rial signs, enclosed alphanumeric and ideographic
        # forms and the CJK and Kangxi radicals stay.
        seps = ["\uffe4", "\uffe8", "\uffed", "\uffee"]
        self.assertEqual(len(seps), 4)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 4, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\uffe4" "customer" "\uffe8"
                      "support" "\uffed"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\uffee" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\uffe4" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\uffe4" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu guard7",
             "label": "customer \uffe3 support"},
            {"text": "cafe menu guard8",
             "label": "customer \uffe2 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u0304 support": 1,
                          "customer \u00ac support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\uffe4" "\uffe8",
                      "\uffed" "\uffee",
                      "\uffe4" "\uffe4" "\uffee"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_spacing_modifier_symbol_separators_merge(self):
        # Regression: the standalone spacing modifier symbols
        # U+02C2-U+02C5, U+02D2-U+02D7, U+02DE-U+02DF,
        # U+02E5-U+02EB, U+02ED and U+02EF-U+02FF loaded as
        # labels distinct from "customer support", splitting one
        # class across phantom labels; none of the 37 assigned
        # forms folded, although the modifier tone letters
        # U+A700-U+A716 already fold. All are standalone modifier
        # symbols and none expands through NFKC to letters or
        # numbers, so they fold; the modifier letters around
        # them, the breve, dot above, ring above, ogonek, small
        # tilde and double acute accent U+02D8-U+02DD, which
        # expand through NFKC to a space and a combining accent,
        # the Greek lower numeral sign U+0375, the negative
        # circled letter other symbols, commercial minus sign,
        # Coptic fraction one half, rupee and rial signs,
        # enclosed alphanumeric and ideographic forms and the
        # CJK and Kangxi radicals stay.
        seps = [
                "\u02c2", "\u02c3", "\u02c4", "\u02c5", "\u02d2", "\u02d3",
                "\u02d4", "\u02d5", "\u02d6", "\u02d7", "\u02de", "\u02df",
                "\u02e5", "\u02e6", "\u02e7", "\u02e8", "\u02e9", "\u02ea",
                "\u02eb", "\u02ed", "\u02ef", "\u02f0", "\u02f1", "\u02f2",
                "\u02f3", "\u02f4", "\u02f5", "\u02f6", "\u02f7", "\u02f8",
                "\u02f9", "\u02fa", "\u02fb", "\u02fc", "\u02fd", "\u02fe",
                "\u02ff",
        ]
        self.assertEqual(len(seps), 37)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 37, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\u02c2" "customer" "\u02e5"
                      "support" "\u02ff"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u02d6" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u02f8" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u02f8" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard1",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard4",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard5",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu guard7",
             "label": "customer \u02c6 support"},
            {"text": "cafe menu guard8",
             "label": "customer \u02c8 support"},
            {"text": "cafe menu guard9",
             "label": "customer \u02d0 support"},
            {"text": "cafe menu guard10",
             "label": "customer \u02d8 support"},
            {"text": "cafe menu guard11",
             "label": "customer \u02dc support"},
            {"text": "cafe menu guard12",
             "label": "customer \u02e0 support"},
            {"text": "cafe menu guard13",
             "label": "customer \u02ec support"},
            {"text": "cafe menu guard14",
             "label": "customer \u02ee support"},
            {"text": "cafe menu guard15",
             "label": "customer \u0375 support"},
            {"text": "cafe menu saturday noon",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer z support": 1,
                          "customer \u6bcd support": 1,
                          "customer \u02c6 support": 1,
                          "customer \u02c8 support": 1,
                          "customer \u02d0 support": 1,
                          "customer \u0306 support": 1,
                          "customer \u0303 support": 1,
                          "customer \u0263 support": 1,
                          "customer \u02ec support": 1,
                          "customer \u02ee support": 1,
                          "customer \u0375 support": 1,
                          "customer \u4e00 support": 1})
        for label in ("\u02c2" "\u02e5",
                      "\u02ff" "\u02c2",
                      "\u02c2" "\u02c2" "\u02ff"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_latin_modifier_symbol_separators_merge(self):
        # Regression: the Latin modifier symbols U+A720, U+A721,
        # U+A789, U+A78A, U+AB5B, U+AB6A and U+AB6B loaded as
        # labels distinct from "customer support", splitting one
        # class across phantom labels; none of the 7 assigned
        # forms folded, although the spacing modifier symbols
        # already fold. All are standalone modifier symbols and
        # none expands through NFKC to letters or numbers, so
        # they fold; the modifier and Latin letters around them,
        # the Greek lower numeral sign U+0375, the Arabic raised
        # round dot U+0888, the negative circled letter other
        # symbols, commercial minus sign, Coptic fraction one
        # half, rupee and rial signs, enclosed alphanumeric and
        # ideographic forms and the CJK and Kangxi radicals stay.
        seps = [
                "\ua720", "\ua721", "\ua789", "\ua78a", "\uab5b", "\uab6a",
                "\uab6b",
        ]
        self.assertEqual(len(seps), 7)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 7, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ua720" "customer" "\ua789" "support" "\uab6b"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ua721" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ua789" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ua789" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard0",
             "label": "customer \ua717 support"},
            {"text": "cafe menu guard1",
             "label": "customer \ua722 support"},
            {"text": "cafe menu guard2",
             "label": "customer \ua788 support"},
            {"text": "cafe menu guard3",
             "label": "customer \ua78b support"},
            {"text": "cafe menu guard4",
             "label": "customer \uab5a support"},
            {"text": "cafe menu guard5",
             "label": "customer \uab5c support"},
            {"text": "cafe menu guard6",
             "label": "customer \uab69 support"},
            {"text": "cafe menu guard7",
             "label": "customer \u0375 support"},
            {"text": "cafe menu guard8",
             "label": "customer \u0888 support"},
            {"text": "cafe menu guard9",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard10",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard11",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard12",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard13",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard14",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu guard15",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1,
                          "customer \ua717 support": 1, "customer \ua723 support": 1, "customer \ua788 support": 1, "customer \ua78c support": 1, "customer \uab5a support": 1, "customer \ua727 support": 1, "customer \u028d support": 1, "customer \u0375 support": 1, "customer \u0888 support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1, "customer a support": 1, "customer z support": 1, "customer \u6bcd support": 1, "customer \u4e00 support": 1})
        for label in ("\ua720\ua789", "\uab6b\ua720", "\ua720\ua720\uab6b"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_arabic_presentation_symbol_separators_merge(self):
        # Regression: the Arabic presentation-form symbols
        # U+FBB2-U+FBC2 loaded as labels distinct from
        # "customer support", splitting one class across phantom
        # labels; none of the 17 assigned forms folded, although
        # the Arabic ligature other symbols already fold. All
        # are standalone dot, bar, ring, small tah and wasla
        # symbols and none expands through NFKC to letters or
        # numbers, so they fold; the Arabic letters around them,
        # the Arabic raised round dot U+0888, a meaning-bearing
        # orthographic dot, the Greek lower numeral sign
        # U+0375, the negative circled letter other symbols,
        # commercial minus sign, Coptic fraction one half,
        # rupee and rial signs, enclosed alphanumeric and
        # ideographic forms and the CJK and Kangxi radicals stay.
        seps = [
                "\ufbb2", "\ufbb3", "\ufbb4", "\ufbb5", "\ufbb6", "\ufbb7",
                "\ufbb8", "\ufbb9", "\ufbba", "\ufbbb", "\ufbbc", "\ufbbd",
                "\ufbbe", "\ufbbf", "\ufbc0", "\ufbc1", "\ufbc2",
        ]
        self.assertEqual(len(seps), 17)
        docs = [
            {"text": f"refund invoice payment {i}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        self.assertEqual({doc["label"] for doc in loaded},
                         {"customer support", "account"})
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {"customer support": 17, "account": 2})
        self.assertEqual(model.predict("refund invoice"),
                         "customer support")
        mixed = PrivateClassifier().fit([
            {"text": "refund invoice payment",
             "label": "\ufbb2" "customer" "\ufbb9" "support" "\ufbc2"},
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\ufbb3" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\ufbb4" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ufbb4" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f100support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f201support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu guard0",
             "label": "customer \ufbb1 support"},
            {"text": "cafe menu guard1",
             "label": "customer \u0887 support"},
            {"text": "cafe menu guard2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu guard3",
             "label": "customer \u0375 support"},
            {"text": "cafe menu guard4",
             "label": "customer \U0001f150 support"},
            {"text": "cafe menu guard5",
             "label": "customer \u2052 support"},
            {"text": "cafe menu guard6",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu guard7",
             "label": "customer \u249c support"},
            {"text": "cafe menu guard8",
             "label": "customer \u24e9 support"},
            {"text": "cafe menu guard9",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu guard10",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"customer support": 1, "coop": 1,
                          "co op": 1, "café bar": 1,
                          "cafe bar": 1,
                          "customer0 support": 1,
                          "customer\u30b3\u30b3support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1,
                          "customer \u06d3 support": 1, "customer \u0887 support": 1, "customer \u0888 support": 1, "customer \u0375 support": 1, "customer \U0001f150 support": 1, "customer \u2052 support": 1, "customer \u2cfd support": 1, "customer a support": 1, "customer z support": 1, "customer \u6bcd support": 1, "customer \u4e00 support": 1})
        for label in ("\ufbb2\ufbb9", "\ufbc2\ufbb2", "\ufbb2\ufbb2\ufbc2"):
            with self.assertRaisesRegex(PrivateDataError, "label"):
                PrivateClassifier().fit(
                    [{"text": "refund invoice", "label": label}]
                )

    def test_label_negative_circled_letter_other_symbols_stay(self):
        # Classification pin (So intentional-standalone revisit):
        # the negative circled Latin capital letters
        # U+1F150-U+1F169 do not fold. All 26 assigned forms are
        # standalone other symbols that do not expand through
        # NFKC, but each encodes the letter it encloses, so
        # folding would erase label text and merge distinct
        # classes (for example a circled-A class with a
        # circled-B class). They stay part of the label, like
        # the Greek lower numeral sign U+0375, the Arabic
        # raised round dot U+0888, the commercial minus sign
        # U+2052 and the Coptic fraction one half U+2CFD; the
        # neighbouring circled human figure U+1F16F, which
        # encodes no letter or word, still folds, and the
        # parenthesized letter, rupee and rial forms still
        # expand through NFKC to the text they abbreviate.
        seps = [
                "\U0001f150", "\U0001f151", "\U0001f152", "\U0001f153", "\U0001f154", "\U0001f155",
                "\U0001f156", "\U0001f157", "\U0001f158", "\U0001f159", "\U0001f15a", "\U0001f15b",
                "\U0001f15c", "\U0001f15d", "\U0001f15e", "\U0001f15f", "\U0001f160", "\U0001f161",
                "\U0001f162", "\U0001f163", "\U0001f164", "\U0001f165", "\U0001f166", "\U0001f167",
                "\U0001f168", "\U0001f169",
        ]
        self.assertEqual(len(seps), 26)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {f"customer{sep}support" for sep in seps}
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001f150" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001f151" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001f151" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f16fsupport"},
            {"text": "cafe menu monday",
             "label": "customer \u0375 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u0888 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u2052 support"},
            {"text": "cafe menu thursday",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu friday2",
             "label": "customer \u249c support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \ufdfc support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1,
                          "co\U0001f150op": 1,
                          "café\U0001f151bar": 1,
                          "cafe\U0001f151bar": 1,
                          "customer support": 1,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1,
                          "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1})
        # A lone negative circled letter encodes a letter, so it is a
        # meaningful label on its own, not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\U0001f150"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\U0001f150": 1, "account": 1})


    def test_label_regional_indicator_letter_other_symbols_stay(self):
        # Classification pin (So intentional-standalone revisit):
        # the regional indicator symbol letters
        # U+1F1E6-U+1F1FF do not fold. All 26 assigned forms are
        # standalone other symbols that do not expand through
        # NFKC, but each encodes a letter and pairs of them
        # encode country flags, so folding would erase label
        # text and merge distinct classes. They stay part of
        # the label, like the Greek lower numeral sign
        # U+0375, the Arabic raised round dot U+0888, the
        # commercial minus sign U+2052 and the Coptic fraction
        # one half U+2CFD; the neighbouring mask work symbol
        # U+1F1AD, which encodes no letter or word, still
        # folds, and the parenthesized letter, rupee and rial
        # forms still expand through NFKC to the text they
        # abbreviate.
        seps = [
                "\U0001f1e6", "\U0001f1e7", "\U0001f1e8", "\U0001f1e9", "\U0001f1ea", "\U0001f1eb",
                "\U0001f1ec", "\U0001f1ed", "\U0001f1ee", "\U0001f1ef", "\U0001f1f0", "\U0001f1f1",
                "\U0001f1f2", "\U0001f1f3", "\U0001f1f4", "\U0001f1f5", "\U0001f1f6", "\U0001f1f7",
                "\U0001f1f8", "\U0001f1f9", "\U0001f1fa", "\U0001f1fb", "\U0001f1fc", "\U0001f1fd",
                "\U0001f1fe", "\U0001f1ff",
        ]
        self.assertEqual(len(seps), 26)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {f"customer{sep}support" for sep in seps}
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001f1e6" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001f1e7" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001f1e7" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f1adsupport"},
            {"text": "cafe menu monday",
             "label": "customer \u0375 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u0888 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u2052 support"},
            {"text": "cafe menu thursday",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu friday2",
             "label": "customer \u249c support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \ufdfc support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1,
                          "co\U0001f1e6op": 1,
                          "café\U0001f1e7bar": 1,
                          "cafe\U0001f1e7bar": 1,
                          "customer support": 1,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1,
                          "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1})
        # A lone regional indicator letter encodes a letter, so it is a
        # meaningful label on its own, not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\U0001f1e6"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\U0001f1e6": 1, "account": 1})

    def test_label_circled_and_negative_squared_other_symbols_stay(self):
        # Classification pin (So intentional-standalone revisit):
        # the circled CC U+1F16D, the circled C with overlaid
        # backslash U+1F16E and the negative squared forms
        # U+1F170-U+1F18F do not fold. All 34 assigned forms
        # are standalone other symbols that do not expand
        # through NFKC, but each encodes the letter, letters
        # or abbreviation it encloses (the negative squared
        # Latin capital letters U+1F170-U+1F189, then crossed P,
        # IC, PA, SA, AB and WC), so folding would erase label
        # text and merge distinct classes. They stay part of
        # the label, like the Greek lower numeral sign U+0375,
        # the Arabic raised round dot U+0888, the commercial
        # minus sign U+2052 and the Coptic fraction one half
        # U+2CFD; the neighbouring circled human figure
        # U+1F16F, which encodes no letter or word, still
        # folds, and the parenthesized letter, rupee and rial
        # forms still expand through NFKC to the text they
        # abbreviate.
        seps = [
                "\U0001f16d", "\U0001f16e", "\U0001f170", "\U0001f171", "\U0001f172", "\U0001f173",
                "\U0001f174", "\U0001f175", "\U0001f176", "\U0001f177", "\U0001f178", "\U0001f179",
                "\U0001f17a", "\U0001f17b", "\U0001f17c", "\U0001f17d", "\U0001f17e", "\U0001f17f",
                "\U0001f180", "\U0001f181", "\U0001f182", "\U0001f183", "\U0001f184", "\U0001f185",
                "\U0001f186", "\U0001f187", "\U0001f188", "\U0001f189", "\U0001f18a", "\U0001f18b",
                "\U0001f18c", "\U0001f18d", "\U0001f18e", "\U0001f18f",
        ]
        self.assertEqual(len(seps), 34)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {f"customer{sep}support" for sep in seps}
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001f16d" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001f170" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001f170" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f16fsupport"},
            {"text": "cafe menu monday",
             "label": "customer \u0375 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u0888 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u2052 support"},
            {"text": "cafe menu thursday",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu friday2",
             "label": "customer \u249c support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \ufdfc support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1,
                          "co\U0001f16dop": 1,
                          "café\U0001f170bar": 1,
                          "cafe\U0001f170bar": 1,
                          "customer support": 1,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1,
                          "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1})
        # A lone circled CC encodes label text, so it is a
        # meaningful label on its own, not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\U0001f16d"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\U0001f16d": 1, "account": 1})


    def test_label_squared_word_other_symbols_stay(self):
        # Classification pin (So intentional-standalone revisit):
        # the squared word and abbreviation forms
        # U+1F191-U+1F1AC do not fold. All 28 assigned forms
        # are standalone other symbols that do not expand
        # through NFKC, but each encodes the word, letters,
        # number or abbreviation it encloses (CL, COOL, FREE,
        # ID, NEW, NG, OK, SOS, UP, VS, the resolution and
        # audio forms, and the squared Latin small letter D),
        # so folding would erase label text and merge distinct
        # classes. They stay part of the label, like the Greek
        # lower numeral sign U+0375, the Arabic raised round
        # dot U+0888, the commercial minus sign U+2052 and
        # the Coptic fraction one half U+2CFD; the neighbouring
        # mask work symbol U+1F1AD, which encodes no letter
        # or word, still folds, the square DJ U+1F190 still
        # expands through NFKC to the letters it abbreviates,
        # and the parenthesized letter, rupee and rial forms
        # still expand through NFKC to the text they
        # abbreviate.
        seps = [
                "\U0001f191", "\U0001f192", "\U0001f193", "\U0001f194", "\U0001f195", "\U0001f196",
                "\U0001f197", "\U0001f198", "\U0001f199", "\U0001f19a", "\U0001f19b", "\U0001f19c",
                "\U0001f19d", "\U0001f19e", "\U0001f19f", "\U0001f1a0", "\U0001f1a1", "\U0001f1a2",
                "\U0001f1a3", "\U0001f1a4", "\U0001f1a5", "\U0001f1a6", "\U0001f1a7", "\U0001f1a8",
                "\U0001f1a9", "\U0001f1aa", "\U0001f1ab", "\U0001f1ac",
        ]
        self.assertEqual(len(seps), 28)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {f"customer{sep}support" for sep in seps}
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001f191" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001f192" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001f192" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f1adsupport"},
            {"text": "cafe menu monday",
             "label": "customer \u0375 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u0888 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u2052 support"},
            {"text": "cafe menu thursday",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu friday2",
             "label": "customer \u249c support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu monday2",
             "label": "customer \U0001f190 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1,
                          "co\U0001f191op": 1,
                          "café\U0001f192bar": 1,
                          "cafe\U0001f192bar": 1,
                          "customer support": 1,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1,
                          "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1,
                          "customer dj support": 1})
        # A lone squared CL encodes label text, so it is a
        # meaningful label on its own, not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\U0001f191"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\U0001f191": 1, "account": 1})

    def test_label_rounded_symbol_other_symbols_stay(self):
        # Classification pin (So intentional-standalone revisit,
        # final batch): the rounded symbols for fu, lu, shou,
        # xi, shuangxi and cai U+1F260-U+1F265 do not fold.
        # All 6 assigned forms are standalone other symbols
        # that do not expand through NFKC, but each encodes
        # the word it names, so folding would erase label
        # text and merge distinct classes. They stay part of
        # the label, like the Greek lower numeral sign U+0375,
        # the Arabic raised round dot U+0888, the commercial
        # minus sign U+2052 and the Coptic fraction one half
        # U+2CFD; the neighbouring circled human figure
        # U+1F16F, which encodes no letter or word, still
        # folds, the circled ideograph accept U+1F251 still
        # expands through NFKC to the ideograph it encloses,
        # and the parenthesized letter, rupee and rial forms
        # still expand through NFKC to the text they
        # abbreviate. This pins the last 6 of the 120
        # standalone other symbols with no NFKC expansion
        # that stay part of the label.
        seps = [
                "\U0001f260", "\U0001f261", "\U0001f262", "\U0001f263", "\U0001f264", "\U0001f265",
        ]
        self.assertEqual(len(seps), 6)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {f"customer{sep}support" for sep in seps}
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\U0001f260" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\U0001f261" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\U0001f261" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f16fsupport"},
            {"text": "cafe menu monday",
             "label": "customer \u0375 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u0888 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u2052 support"},
            {"text": "cafe menu thursday",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu friday2",
             "label": "customer \u249c support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu monday2",
             "label": "customer \U0001f251 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1,
                          "co\U0001f260op": 1,
                          "café\U0001f261bar": 1,
                          "cafe\U0001f261bar": 1,
                          "customer support": 1,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1,
                          "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1,
                          "customer 可 support": 1})
        # A lone rounded symbol for fu encodes label text, so
        # it is a meaningful label on its own, not a
        # separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\U0001f260"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\U0001f260": 1, "account": 1})

    def test_label_accent_modifier_symbols_stay(self):
        # Classification pin (Sk revisit): the 31 modifier
        # symbols that do not fold as label separators stay
        # part of the label. Of the 31, 29 expand through
        # NFKC to a space and one or two combining accents
        # (the diaeresis, macron, acute, cedilla, breve, dot
        # above, ring above, ogonek, small tilde and double
        # acute U+00A8-U+02DD forms, the Greek tonos and
        # breathing forms U+0384-U+1FFE, the katakana-hiragana
        # sound marks U+309B and U+309C, and the fullwidth
        # macron U+FFE3), so the accent each carries stays
        # distinct the same way accents in words stay
        # distinct; spellings that expand to the same accent
        # sequence are one label, so the 31 forms load as 26
        # distinct labels. The remaining 2, the Greek lower
        # numeral sign U+0375 and the Arabic raised round
        # dot U+0888, do not expand through NFKC and are
        # meaning-bearing marks that likewise stay. The
        # standalone spacing modifier symbols around them,
        # such as the modifier letter left arrowhead U+02C2,
        # encode no accent and still fold, and the
        # parenthesized letter, rupee and rial forms still
        # expand through NFKC to the text they abbreviate.
        seps = [
                "\u00a8", "\u00af", "\u00b4", "\u00b8", "\u02d8", "\u02d9",
                "\u02da", "\u02db", "\u02dc", "\u02dd", "\u0375", "\u0384",
                "\u0385", "\u0888", "\u1fbd", "\u1fbf", "\u1fc0", "\u1fc1",
                "\u1fcd", "\u1fce", "\u1fcf", "\u1fdd", "\u1fde", "\u1fdf",
                "\u1fed", "\u1fee", "\u1ffd", "\u1ffe", "\u309b", "\u309c",
                "\uffe3",
        ]
        self.assertEqual(len(seps), 31)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
            "customer \u0308support",
            "customer \u0304support",
            "customer \u0301support",
            "customer \u0327support",
            "customer \u0306support",
            "customer \u0307support",
            "customer \u030asupport",
            "customer \u0328support",
            "customer \u0303support",
            "customer \u030bsupport",
            "customer\u0375support",
            "customer \u0308\u0301support",
            "customer\u0888support",
            "customer \u0313support",
            "customer \u0342support",
            "customer \u0308\u0342support",
            "customer \u0313\u0300support",
            "customer \u0313\u0301support",
            "customer \u0313\u0342support",
            "customer \u0314\u0300support",
            "customer \u0314\u0301support",
            "customer \u0314\u0342support",
            "customer \u0308\u0300support",
            "customer \u0314support",
            "customer \u3099support",
            "customer \u309asupport",
        }
        self.assertEqual(len(expected), 26)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {
                         "customer \u0308support": 2,
                         "customer \u0304support": 4,
                         "customer \u0301support": 6,
                         "customer \u0327support": 2,
                         "customer \u0306support": 2,
                         "customer \u0307support": 2,
                         "customer \u030asupport": 2,
                         "customer \u0328support": 2,
                         "customer \u0303support": 2,
                         "customer \u030bsupport": 2,
                         "customer\u0375support": 2,
                         "customer \u0308\u0301support": 4,
                         "customer\u0888support": 2,
                         "customer \u0313support": 4,
                         "customer \u0342support": 2,
                         "customer \u0308\u0342support": 2,
                         "customer \u0313\u0300support": 2,
                         "customer \u0313\u0301support": 2,
                         "customer \u0313\u0342support": 2,
                         "customer \u0314\u0300support": 2,
                         "customer \u0314\u0301support": 2,
                         "customer \u0314\u0342support": 2,
                         "customer \u0308\u0300support": 2,
                         "customer \u0314support": 2,
                         "customer \u3099support": 2,
                         "customer \u309asupport": 2,
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u00a8" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u00b4" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u00b4" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\u02c2support"},
            {"text": "cafe menu monday",
             "label": "customer \u0375 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u0888 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u2052 support"},
            {"text": "cafe menu thursday",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu friday2",
             "label": "customer \u249c support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \ufdfc support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1,
                          "co \u0308op": 1,
                          "café \u0301bar": 1,
                          "cafe \u0301bar": 1,
                          "customer support": 1,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1,
                          "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer a support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1})
        # A lone diaeresis expands to its combining accent,
        # so it is a meaningful label on its own, not a
        # separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\u00a8"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\u0308": 1, "account": 1})

    def test_label_parenthesized_circled_latin_other_symbols_stay(self):
        # Classification pin (So NFKC-expanding revisit, first
        # batch): the parenthesized and circled Latin letter
        # other symbols U+249C-U+24E9 do not fold as label
        # separators. All 78 assigned forms expand through
        # NFKC to the letter they enclose: the parenthesized
        # forms U+249C-U+24B5 expand to a parenthesized letter
        # whose parentheses fold, leaving the letter as its
        # own word, and the circled capital and small forms
        # U+24B6-U+24E9 expand to the bare letter joined to
        # its neighbours, so the 78 forms load as 52 distinct
        # labels and folding them would erase the letter each
        # label carries and merge distinct classes. They stay
        # part of the label, like the Greek lower numeral
        # sign U+0375, the Arabic raised round dot U+0888,
        # the commercial minus sign U+2052 and the Coptic
        # fraction one half U+2CFD; the neighbouring circled
        # human figure U+1F16F, which encodes no letter or
        # word, still folds, the circled ideograph accept
        # U+1F251 still expands through NFKC to the ideograph
        # it encloses, and the rupee and rial forms still
        # expand through NFKC to the text they abbreviate.
        # This pins the first 78 of the 892 other symbols
        # that expand through NFKC and stay part of the label.
        seps = [
                "\u249c", "\u249d", "\u249e", "\u249f", "\u24a0", "\u24a1",
                "\u24a2", "\u24a3", "\u24a4", "\u24a5", "\u24a6", "\u24a7",
                "\u24a8", "\u24a9", "\u24aa", "\u24ab", "\u24ac", "\u24ad",
                "\u24ae", "\u24af", "\u24b0", "\u24b1", "\u24b2", "\u24b3",
                "\u24b4", "\u24b5", "\u24b6", "\u24b7", "\u24b8", "\u24b9",
                "\u24ba", "\u24bb", "\u24bc", "\u24bd", "\u24be", "\u24bf",
                "\u24c0", "\u24c1", "\u24c2", "\u24c3", "\u24c4", "\u24c5",
                "\u24c6", "\u24c7", "\u24c8", "\u24c9", "\u24ca", "\u24cb",
                "\u24cc", "\u24cd", "\u24ce", "\u24cf", "\u24d0", "\u24d1",
                "\u24d2", "\u24d3", "\u24d4", "\u24d5", "\u24d6", "\u24d7",
                "\u24d8", "\u24d9", "\u24da", "\u24db", "\u24dc", "\u24dd",
                "\u24de", "\u24df", "\u24e0", "\u24e1", "\u24e2", "\u24e3",
                "\u24e4", "\u24e5", "\u24e6", "\u24e7", "\u24e8", "\u24e9",
        ]
        self.assertEqual(len(seps), 78)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
            "customer a support", "customer b support", "customer c support",
            "customer d support", "customer e support", "customer f support",
            "customer g support", "customer h support", "customer i support",
            "customer j support", "customer k support", "customer l support",
            "customer m support", "customer n support", "customer o support",
            "customer p support", "customer q support", "customer r support",
            "customer s support", "customer t support", "customer u support",
            "customer v support", "customer w support", "customer x support",
            "customer y support", "customer z support", "customerasupport",
            "customerbsupport", "customercsupport", "customerdsupport",
            "customeresupport", "customerfsupport", "customergsupport",
            "customerhsupport", "customerisupport", "customerjsupport",
            "customerksupport", "customerlsupport", "customermsupport",
            "customernsupport", "customerosupport", "customerpsupport",
            "customerqsupport", "customerrsupport", "customerssupport",
            "customertsupport", "customerusupport", "customervsupport",
            "customerwsupport", "customerxsupport", "customerysupport",
            "customerzsupport",
        }
        self.assertEqual(len(expected), 52)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        # Each parenthesized form is its own spaced label;
        # each circled capital and small pair is one joined
        # label, so those counts double.
        self.assertEqual(dict(model.label_counts),
                         {**{label: (4 if " " not in label[8:-7]
                                     else 2)
                             for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u24b6" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u24d1" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u24d1" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\U0001f16fsupport"},
            {"text": "cafe menu monday",
             "label": "customer \u0375 support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u0888 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u2052 support"},
            {"text": "cafe menu thursday",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu friday2",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu saturday2",
             "label": "customer \ufdfc support"},
            {"text": "cafe menu sunday2",
             "label": "customer \U0001f251 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1,
                          "coaop": 1,
                          "cafébbar": 1,
                          "cafebbar": 1,
                          "customer support": 1,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1,
                          "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1,
                          "customer 可 support": 1})
        # A lone circled capital A expands to the letter it
        # encloses, so it is a meaningful label on its own,
        # not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\u24b6"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"a": 1, "account": 1})

    def test_label_meaning_bearing_math_symbols_stay(self):
        # Classification pin (Sm revisit): the 15 math symbols
        # that do not fold as label separators stay part of
        # the label. Of the 948 assigned math symbols, 933
        # fold, but these 15 are meaning-bearing: the not
        # sign U+00AC and its fullwidth form U+FFE2, which
        # expands through NFKC to the same not sign, carry
        # negation; the Greek reversed lunate epsilon symbol
        # U+03F6, the script capital P U+2118, the turned
        # sans-serif capital letters U+2141-U+2144 and the
        # turned ampersand U+214B encode letters; the
        # Arabic-Indic cube root, fourth root and ray
        # U+0606-U+0608, the commercial minus sign U+2052 and
        # the Arabic mathematical operators U+1EEF0 and
        # U+1EEF1 encode operators. The 15 forms load as 14
        # distinct labels, the two not signs being one label.
        # The operator symbols around them, such as the
        # plus-minus sign U+00B1, the not equal to U+2260,
        # the minus sign U+2212, the multiplication sign
        # U+00D7 and the fullwidth plus sign U+FF0B, encode
        # no letter or word and still fold, and the rupee
        # and rial forms still expand through NFKC to the
        # text they abbreviate. This pins all 15 math symbols
        # that stay part of the label.
        seps = [
                "\u00ac", "\u03f6", "\u0606", "\u0607", "\u0608", "\u2052",
                "\u2118", "\u2141", "\u2142", "\u2143", "\u2144", "\u214b",
                "\uffe2", "\U0001eef0", "\U0001eef1",
        ]
        self.assertEqual(len(seps), 15)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
            "customer\u00acsupport", "customer\u03f6support", "customer\u0606support",
            "customer\u0607support", "customer\u0608support", "customer\u2052support",
            "customer\u2118support", "customer\u2141support", "customer\u2142support",
            "customer\u2143support", "customer\u2144support", "customer\u214bsupport",
            "customer\U0001eef0support", "customer\U0001eef1support",
        }
        self.assertEqual(len(expected), 14)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        # The not sign and its fullwidth form are one label,
        # so that count doubles.
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "customer\u00acsupport": 4,
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u00ac" "op"},
            {"text": "cafe menu friday",
             "label": "café" "\u2118" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u2118" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\u00b1support"},
            {"text": "cafe menu monday",
             "label": "customer\u2260support"},
            {"text": "cafe menu tuesday",
             "label": "customer\u2212support"},
            {"text": "cafe menu wednesday",
             "label": "customer\u00d7support"},
            {"text": "cafe menu thursday",
             "label": "customer\uff0bsupport"},
            {"text": "cafe menu friday2",
             "label": "customer \u0375 support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu monday2",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu tuesday2",
             "label": "customer \ufdfc support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1,
                          "co\u00acop": 1,
                          "café\u2118bar": 1,
                          "cafe\u2118bar": 1,
                          "customer support": 5,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1,
                          "customer \u2cfd support": 1,
                          "customer rs support": 1,
                          "customer ریال support": 1})
        # A lone not sign carries negation, so it is a
        # meaningful label on its own, not a separator-only
        # one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\u00ac"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\u00ac": 1, "account": 1})

    def test_label_rupee_rial_currency_symbols_stay(self):
        # Classification pin (Sc revisit): the rupee sign
        # U+20A8 and the rial sign U+FDFC do not fold as
        # label separators. Of the 63 assigned currency
        # symbols, 61 fold, but these two expand through
        # NFKC to the text they abbreviate -- the rupee
        # sign to the letters "Rs" and the rial sign to
        # the rial word -- so folding them would erase
        # label text, while the Indian rupee sign U+20B9,
        # the euro sign U+20AC, the cent, pound and yen
        # signs and the dollar sign encode no letters and
        # still fold. They stay part of the label, like
        # the Greek lower numeral sign U+0375, the Arabic
        # raised round dot U+0888, the commercial minus
        # sign U+2052 and the Coptic fraction one half
        # U+2CFD. This pins the only 2 currency symbols
        # that stay part of the label, completing the
        # currency-symbol classification.
        seps = [
                "\u20a8", "\ufdfc",
        ]
        self.assertEqual(len(seps), 2)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
            "customerrssupport", "customer\u0631\u06cc\u0627\u0644support",
        }
        self.assertEqual(len(expected), 2)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u20a8" "op"},
            {"text": "cafe menu friday",
             "label": "caf\u00e9" "\ufdfc" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\ufdfc" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\u20b9support"},
            {"text": "cafe menu monday",
             "label": "customer\u20acsupport"},
            {"text": "cafe menu tuesday",
             "label": "customer\u00a2support"},
            {"text": "cafe menu wednesday",
             "label": "customer\u00a3support"},
            {"text": "cafe menu thursday",
             "label": "customer\u00a5support"},
            {"text": "cafe menu friday2",
             "label": "customer$support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u0375 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu monday2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu tuesday2",
             "label": "customer \u2cfd support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1,
                          "corsop": 1,
                          "caf\u00e9\u0631\u06cc\u0627\u0644bar": 1,
                          "cafe\u0631\u06cc\u0627\u0644bar": 1,
                          "customer support": 6,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1,
                          "customer \u2052 support": 1,
                          "customer \u2cfd support": 1})
        # A lone rupee sign expands to the letters it
        # abbreviates, so it is a meaningful label on its
        # own, not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\u20a8"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"rs": 1, "account": 1})

    def test_label_kangxi_radical_other_symbols_stay(self):
        # Classification pin (So NFKC-expanding revisit,
        # second batch): the Kangxi radical other symbols
        # U+2F00-U+2FD5 do not fold as label separators.
        # All 214 assigned forms expand through NFKC to
        # the ideograph each radical stands for, joined
        # to its neighbours, so the 214 forms load as 214
        # distinct labels and folding them would erase
        # the ideograph each label carries and merge
        # distinct classes. They stay part of the label,
        # like the neighbouring mother radical U+2E9F and
        # simplified turtle radical U+2EF3, which expand
        # the same way, and like the Greek lower numeral
        # sign U+0375, the Arabic raised round dot U+0888,
        # the commercial minus sign U+2052 and the Coptic
        # fraction one half U+2CFD; the ideographic
        # description character U+2FF0 and the circled
        # human figure U+1F16F, which encode no letter or
        # word, still fold, and the rupee and rial forms
        # still expand through NFKC to the text they
        # abbreviate. This pins 214 of the 814 other
        # symbols that expand through NFKC and stay part
        # of the label, leaving 600 unpinned.
        seps = [
                "\u2f00", "\u2f01", "\u2f02", "\u2f03", "\u2f04", "\u2f05",
                "\u2f06", "\u2f07", "\u2f08", "\u2f09", "\u2f0a", "\u2f0b",
                "\u2f0c", "\u2f0d", "\u2f0e", "\u2f0f", "\u2f10", "\u2f11",
                "\u2f12", "\u2f13", "\u2f14", "\u2f15", "\u2f16", "\u2f17",
                "\u2f18", "\u2f19", "\u2f1a", "\u2f1b", "\u2f1c", "\u2f1d",
                "\u2f1e", "\u2f1f", "\u2f20", "\u2f21", "\u2f22", "\u2f23",
                "\u2f24", "\u2f25", "\u2f26", "\u2f27", "\u2f28", "\u2f29",
                "\u2f2a", "\u2f2b", "\u2f2c", "\u2f2d", "\u2f2e", "\u2f2f",
                "\u2f30", "\u2f31", "\u2f32", "\u2f33", "\u2f34", "\u2f35",
                "\u2f36", "\u2f37", "\u2f38", "\u2f39", "\u2f3a", "\u2f3b",
                "\u2f3c", "\u2f3d", "\u2f3e", "\u2f3f", "\u2f40", "\u2f41",
                "\u2f42", "\u2f43", "\u2f44", "\u2f45", "\u2f46", "\u2f47",
                "\u2f48", "\u2f49", "\u2f4a", "\u2f4b", "\u2f4c", "\u2f4d",
                "\u2f4e", "\u2f4f", "\u2f50", "\u2f51", "\u2f52", "\u2f53",
                "\u2f54", "\u2f55", "\u2f56", "\u2f57", "\u2f58", "\u2f59",
                "\u2f5a", "\u2f5b", "\u2f5c", "\u2f5d", "\u2f5e", "\u2f5f",
                "\u2f60", "\u2f61", "\u2f62", "\u2f63", "\u2f64", "\u2f65",
                "\u2f66", "\u2f67", "\u2f68", "\u2f69", "\u2f6a", "\u2f6b",
                "\u2f6c", "\u2f6d", "\u2f6e", "\u2f6f", "\u2f70", "\u2f71",
                "\u2f72", "\u2f73", "\u2f74", "\u2f75", "\u2f76", "\u2f77",
                "\u2f78", "\u2f79", "\u2f7a", "\u2f7b", "\u2f7c", "\u2f7d",
                "\u2f7e", "\u2f7f", "\u2f80", "\u2f81", "\u2f82", "\u2f83",
                "\u2f84", "\u2f85", "\u2f86", "\u2f87", "\u2f88", "\u2f89",
                "\u2f8a", "\u2f8b", "\u2f8c", "\u2f8d", "\u2f8e", "\u2f8f",
                "\u2f90", "\u2f91", "\u2f92", "\u2f93", "\u2f94", "\u2f95",
                "\u2f96", "\u2f97", "\u2f98", "\u2f99", "\u2f9a", "\u2f9b",
                "\u2f9c", "\u2f9d", "\u2f9e", "\u2f9f", "\u2fa0", "\u2fa1",
                "\u2fa2", "\u2fa3", "\u2fa4", "\u2fa5", "\u2fa6", "\u2fa7",
                "\u2fa8", "\u2fa9", "\u2faa", "\u2fab", "\u2fac", "\u2fad",
                "\u2fae", "\u2faf", "\u2fb0", "\u2fb1", "\u2fb2", "\u2fb3",
                "\u2fb4", "\u2fb5", "\u2fb6", "\u2fb7", "\u2fb8", "\u2fb9",
                "\u2fba", "\u2fbb", "\u2fbc", "\u2fbd", "\u2fbe", "\u2fbf",
                "\u2fc0", "\u2fc1", "\u2fc2", "\u2fc3", "\u2fc4", "\u2fc5",
                "\u2fc6", "\u2fc7", "\u2fc8", "\u2fc9", "\u2fca", "\u2fcb",
                "\u2fcc", "\u2fcd", "\u2fce", "\u2fcf", "\u2fd0", "\u2fd1",
                "\u2fd2", "\u2fd3", "\u2fd4", "\u2fd5",
        ]
        self.assertEqual(len(seps), 214)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
                "customer\u4e00support", "customer\u4e28support", "customer\u4e36support",
                "customer\u4e3fsupport", "customer\u4e59support", "customer\u4e85support",
                "customer\u4e8csupport", "customer\u4ea0support", "customer\u4ebasupport",
                "customer\u513fsupport", "customer\u5165support", "customer\u516bsupport",
                "customer\u5182support", "customer\u5196support", "customer\u51absupport",
                "customer\u51e0support", "customer\u51f5support", "customer\u5200support",
                "customer\u529bsupport", "customer\u52f9support", "customer\u5315support",
                "customer\u531asupport", "customer\u5338support", "customer\u5341support",
                "customer\u535csupport", "customer\u5369support", "customer\u5382support",
                "customer\u53b6support", "customer\u53c8support", "customer\u53e3support",
                "customer\u56d7support", "customer\u571fsupport", "customer\u58ebsupport",
                "customer\u5902support", "customer\u590asupport", "customer\u5915support",
                "customer\u5927support", "customer\u5973support", "customer\u5b50support",
                "customer\u5b80support", "customer\u5bf8support", "customer\u5c0fsupport",
                "customer\u5c22support", "customer\u5c38support", "customer\u5c6esupport",
                "customer\u5c71support", "customer\u5ddbsupport", "customer\u5de5support",
                "customer\u5df1support", "customer\u5dfesupport", "customer\u5e72support",
                "customer\u5e7asupport", "customer\u5e7fsupport", "customer\u5ef4support",
                "customer\u5efesupport", "customer\u5f0bsupport", "customer\u5f13support",
                "customer\u5f50support", "customer\u5f61support", "customer\u5f73support",
                "customer\u5fc3support", "customer\u6208support", "customer\u6236support",
                "customer\u624bsupport", "customer\u652fsupport", "customer\u6534support",
                "customer\u6587support", "customer\u6597support", "customer\u65a4support",
                "customer\u65b9support", "customer\u65e0support", "customer\u65e5support",
                "customer\u66f0support", "customer\u6708support", "customer\u6728support",
                "customer\u6b20support", "customer\u6b62support", "customer\u6b79support",
                "customer\u6bb3support", "customer\u6bcbsupport", "customer\u6bd4support",
                "customer\u6bdbsupport", "customer\u6c0fsupport", "customer\u6c14support",
                "customer\u6c34support", "customer\u706bsupport", "customer\u722asupport",
                "customer\u7236support", "customer\u723bsupport", "customer\u723fsupport",
                "customer\u7247support", "customer\u7259support", "customer\u725bsupport",
                "customer\u72acsupport", "customer\u7384support", "customer\u7389support",
                "customer\u74dcsupport", "customer\u74e6support", "customer\u7518support",
                "customer\u751fsupport", "customer\u7528support", "customer\u7530support",
                "customer\u758bsupport", "customer\u7592support", "customer\u7676support",
                "customer\u767dsupport", "customer\u76aesupport", "customer\u76bfsupport",
                "customer\u76eesupport", "customer\u77dbsupport", "customer\u77e2support",
                "customer\u77f3support", "customer\u793asupport", "customer\u79b8support",
                "customer\u79besupport", "customer\u7a74support", "customer\u7acbsupport",
                "customer\u7af9support", "customer\u7c73support", "customer\u7cf8support",
                "customer\u7f36support", "customer\u7f51support", "customer\u7f8asupport",
                "customer\u7fbdsupport", "customer\u8001support", "customer\u800csupport",
                "customer\u8012support", "customer\u8033support", "customer\u807fsupport",
                "customer\u8089support", "customer\u81e3support", "customer\u81easupport",
                "customer\u81f3support", "customer\u81fcsupport", "customer\u820csupport",
                "customer\u821bsupport", "customer\u821fsupport", "customer\u826esupport",
                "customer\u8272support", "customer\u8278support", "customer\u864dsupport",
                "customer\u866bsupport", "customer\u8840support", "customer\u884csupport",
                "customer\u8863support", "customer\u897esupport", "customer\u898bsupport",
                "customer\u89d2support", "customer\u8a00support", "customer\u8c37support",
                "customer\u8c46support", "customer\u8c55support", "customer\u8c78support",
                "customer\u8c9dsupport", "customer\u8d64support", "customer\u8d70support",
                "customer\u8db3support", "customer\u8eabsupport", "customer\u8ecasupport",
                "customer\u8f9bsupport", "customer\u8fb0support", "customer\u8fb5support",
                "customer\u9091support", "customer\u9149support", "customer\u91c6support",
                "customer\u91ccsupport", "customer\u91d1support", "customer\u9577support",
                "customer\u9580support", "customer\u961csupport", "customer\u96b6support",
                "customer\u96b9support", "customer\u96e8support", "customer\u9751support",
                "customer\u975esupport", "customer\u9762support", "customer\u9769support",
                "customer\u97cbsupport", "customer\u97edsupport", "customer\u97f3support",
                "customer\u9801support", "customer\u98a8support", "customer\u98dbsupport",
                "customer\u98dfsupport", "customer\u9996support", "customer\u9999support",
                "customer\u99acsupport", "customer\u9aa8support", "customer\u9ad8support",
                "customer\u9adfsupport", "customer\u9b25support", "customer\u9b2fsupport",
                "customer\u9b32support", "customer\u9b3csupport", "customer\u9b5asupport",
                "customer\u9ce5support", "customer\u9e75support", "customer\u9e7fsupport",
                "customer\u9ea5support", "customer\u9ebbsupport", "customer\u9ec3support",
                "customer\u9ecdsupport", "customer\u9ed1support", "customer\u9ef9support",
                "customer\u9efdsupport", "customer\u9f0esupport", "customer\u9f13support",
                "customer\u9f20support", "customer\u9f3bsupport", "customer\u9f4asupport",
                "customer\u9f52support", "customer\u9f8dsupport", "customer\u9f9csupport",
                "customer\u9fa0support",
        }
        self.assertEqual(len(expected), 214)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today", "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co" "\u2f00" "op"},
            {"text": "cafe menu friday",
             "label": "caf\u00e9" "\u2f08" "bar"},
            {"text": "cafe menu saturday",
             "label": "cafe" "\u2f08" "bar"},
            {"text": "cafe menu sunday",
             "label": "customer\u2ff0support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f16fsupport"},
            {"text": "cafe menu tuesday",
             "label": "customer \u2e9f support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u2ef3 support"},
            {"text": "cafe menu thursday",
             "label": "customer \u0375 support"},
            {"text": "cafe menu friday2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu monday2",
             "label": "customer \u20a8 support"},
            {"text": "cafe menu tuesday2",
             "label": "customer \ufdfc support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1,
                          "co\u4e00op": 1,
                          "caf\u00e9\u4eba" "bar": 1,
                          "cafe\u4eba" "bar": 1,
                          "customer support": 2,
                          "customer \u6bcd support": 1,
                          "customer \u9f9f support": 1,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1,
                          "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer rs support": 1,
                          "customer \u0631\u06cc\u0627\u0644 support": 1})
        # A lone Kangxi radical one expands to the
        # ideograph it stands for, so it is a meaningful
        # label on its own, not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\u2f00"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\u4e00": 1, "account": 1})

    def test_label_telegraph_circled_katakana_other_symbols_stay(self):
        # Classification pin (So NFKC-expanding revisit,
        # third batch): the telegraph month, square unit,
        # limited liability, circled katakana and square
        # era-name other symbols U+32C0-U+32FF do not fold
        # as label separators. All 64 assigned forms expand
        # through NFKC to the month, unit, katakana or era
        # text each abbreviates, joined to its neighbours,
        # so the 64 forms load as 64 distinct labels and
        # folding them would erase the text each label
        # carries and merge distinct classes. They stay
        # part of the label, like the Kangxi radical forms
        # pinned before them and like the Greek lower
        # numeral sign U+0375, the Arabic raised round dot
        # U+0888, the commercial minus sign U+2052 and the
        # Coptic fraction one half U+2CFD; the Korean
        # standard symbol U+327F and the circled postal
        # mark U+3036, which encode no letter or word,
        # still fold. This pins 64 of the 600 other symbols
        # that expand through NFKC and stay part of the
        # label, leaving 536 unpinned.
        seps = [
                "\u32c0", "\u32c1", "\u32c2", "\u32c3", "\u32c4", "\u32c5",
                "\u32c6", "\u32c7", "\u32c8", "\u32c9", "\u32ca", "\u32cb",
                "\u32cc", "\u32cd", "\u32ce", "\u32cf", "\u32d0", "\u32d1",
                "\u32d2", "\u32d3", "\u32d4", "\u32d5", "\u32d6", "\u32d7",
                "\u32d8", "\u32d9", "\u32da", "\u32db", "\u32dc", "\u32dd",
                "\u32de", "\u32df", "\u32e0", "\u32e1", "\u32e2", "\u32e3",
                "\u32e4", "\u32e5", "\u32e6", "\u32e7", "\u32e8", "\u32e9",
                "\u32ea", "\u32eb", "\u32ec", "\u32ed", "\u32ee", "\u32ef",
                "\u32f0", "\u32f1", "\u32f2", "\u32f3", "\u32f4", "\u32f5",
                "\u32f6", "\u32f7", "\u32f8", "\u32f9", "\u32fa", "\u32fb",
                "\u32fc", "\u32fd", "\u32fe", "\u32ff",
        ]
        self.assertEqual(len(seps), 64)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
                "customer1\u6708support", "customer2\u6708support", "customer3\u6708support",
                "customer4\u6708support", "customer5\u6708support", "customer6\u6708support",
                "customer7\u6708support", "customer8\u6708support", "customer9\u6708support",
                "customer10\u6708support", "customer11\u6708support", "customer12\u6708support",
                "customerhgsupport", "customerergsupport", "customerevsupport",
                "customerltdsupport", "customer\u30a2support", "customer\u30a4support",
                "customer\u30a6support", "customer\u30a8support", "customer\u30aasupport",
                "customer\u30absupport", "customer\u30adsupport", "customer\u30afsupport",
                "customer\u30b1support", "customer\u30b3support", "customer\u30b5support",
                "customer\u30b7support", "customer\u30b9support", "customer\u30bbsupport",
                "customer\u30bdsupport", "customer\u30bfsupport", "customer\u30c1support",
                "customer\u30c4support", "customer\u30c6support", "customer\u30c8support",
                "customer\u30casupport", "customer\u30cbsupport", "customer\u30ccsupport",
                "customer\u30cdsupport", "customer\u30cesupport", "customer\u30cfsupport",
                "customer\u30d2support", "customer\u30d5support", "customer\u30d8support",
                "customer\u30dbsupport", "customer\u30desupport", "customer\u30dfsupport",
                "customer\u30e0support", "customer\u30e1support", "customer\u30e2support",
                "customer\u30e4support", "customer\u30e6support", "customer\u30e8support",
                "customer\u30e9support", "customer\u30easupport", "customer\u30ebsupport",
                "customer\u30ecsupport", "customer\u30edsupport", "customer\u30efsupport",
                "customer\u30f0support", "customer\u30f1support", "customer\u30f2support",
                "customer\u4ee4\u548csupport",
        }
        self.assertEqual(len(expected), 64)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today",
             "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u32d0op"},
            {"text": "cafe menu friday",
             "label": "caf\u00e9\u32d0bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u32d0bar"},
            {"text": "cafe menu sunday",
             "label": "customer\u327fsupport"},
            {"text": "cafe menu monday",
             "label": "customer\u3036support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u32c0 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u32ff support"},
            {"text": "cafe menu thursday",
             "label": "customer \u0375 support"},
            {"text": "cafe menu friday2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu monday2",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1, "co\u30a2op": 1,
                          "caf\u00e9\u30a2bar": 1, "cafe\u30a2bar": 1,
                          "customer support": 2, "customer 1\u6708 support": 1,
                          "customer \u4ee4\u548c support": 1, "customer \u0375 support": 1,
                          "customer \u0888 support": 1, "customer \u2052 support": 1,
                          "customer \u2cfd support": 1, "customer \u4e00 support": 1})
        # A lone telegraph January symbol expands to the text it
        # abbreviates, so it is a meaningful label on
        # its own, not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\u32c0"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"1\u6708": 1, "account": 1})


    def test_label_square_word_unit_telegraph_other_symbols_stay(self):
        # Classification pin (So NFKC-expanding revisit,
        # fourth batch): the square katakana word, square
        # unit and telegraph hour/day other symbols
        # U+3300-U+33FF do not fold as label separators.
        # All 256 assigned forms expand through NFKC to
        # the word, unit or date text each abbreviates,
        # joined to its neighbours; ten expansions carry
        # an internal division slash or period that folds
        # to a space, but their letters stay, and five
        # pairs expand to spellings differing only in
        # letter case (pA/Pa, MB/mb, km/KM, mV/MV, mW/MW),
        # so casefolding merges each pair and the 256
        # forms load as 251 distinct labels. Folding them
        # would erase the text each label carries. They
        # stay part of the label, like the telegraph and
        # circled katakana forms pinned before them and
        # like the Greek lower numeral sign U+0375, the
        # Arabic raised round dot U+0888, the commercial
        # minus sign U+2052 and the Coptic fraction one
        # half U+2CFD; the ideographic annotation linking
        # mark U+3190 and the circled human figure
        # U+1F16F, which encode no letter or word, still
        # fold. This pins 256 of the 536 other symbols
        # that expand through NFKC and stay part of the
        # label, leaving 280 unpinned, and completes the
        # U+32C0-U+33FF range at 320 forms.
        seps = [
                "\u3300", "\u3301", "\u3302", "\u3303", "\u3304", "\u3305",
                "\u3306", "\u3307", "\u3308", "\u3309", "\u330a", "\u330b",
                "\u330c", "\u330d", "\u330e", "\u330f", "\u3310", "\u3311",
                "\u3312", "\u3313", "\u3314", "\u3315", "\u3316", "\u3317",
                "\u3318", "\u3319", "\u331a", "\u331b", "\u331c", "\u331d",
                "\u331e", "\u331f", "\u3320", "\u3321", "\u3322", "\u3323",
                "\u3324", "\u3325", "\u3326", "\u3327", "\u3328", "\u3329",
                "\u332a", "\u332b", "\u332c", "\u332d", "\u332e", "\u332f",
                "\u3330", "\u3331", "\u3332", "\u3333", "\u3334", "\u3335",
                "\u3336", "\u3337", "\u3338", "\u3339", "\u333a", "\u333b",
                "\u333c", "\u333d", "\u333e", "\u333f", "\u3340", "\u3341",
                "\u3342", "\u3343", "\u3344", "\u3345", "\u3346", "\u3347",
                "\u3348", "\u3349", "\u334a", "\u334b", "\u334c", "\u334d",
                "\u334e", "\u334f", "\u3350", "\u3351", "\u3352", "\u3353",
                "\u3354", "\u3355", "\u3356", "\u3357", "\u3358", "\u3359",
                "\u335a", "\u335b", "\u335c", "\u335d", "\u335e", "\u335f",
                "\u3360", "\u3361", "\u3362", "\u3363", "\u3364", "\u3365",
                "\u3366", "\u3367", "\u3368", "\u3369", "\u336a", "\u336b",
                "\u336c", "\u336d", "\u336e", "\u336f", "\u3370", "\u3371",
                "\u3372", "\u3373", "\u3374", "\u3375", "\u3376", "\u3377",
                "\u3378", "\u3379", "\u337a", "\u337b", "\u337c", "\u337d",
                "\u337e", "\u337f", "\u3380", "\u3381", "\u3382", "\u3383",
                "\u3384", "\u3385", "\u3386", "\u3387", "\u3388", "\u3389",
                "\u338a", "\u338b", "\u338c", "\u338d", "\u338e", "\u338f",
                "\u3390", "\u3391", "\u3392", "\u3393", "\u3394", "\u3395",
                "\u3396", "\u3397", "\u3398", "\u3399", "\u339a", "\u339b",
                "\u339c", "\u339d", "\u339e", "\u339f", "\u33a0", "\u33a1",
                "\u33a2", "\u33a3", "\u33a4", "\u33a5", "\u33a6", "\u33a7",
                "\u33a8", "\u33a9", "\u33aa", "\u33ab", "\u33ac", "\u33ad",
                "\u33ae", "\u33af", "\u33b0", "\u33b1", "\u33b2", "\u33b3",
                "\u33b4", "\u33b5", "\u33b6", "\u33b7", "\u33b8", "\u33b9",
                "\u33ba", "\u33bb", "\u33bc", "\u33bd", "\u33be", "\u33bf",
                "\u33c0", "\u33c1", "\u33c2", "\u33c3", "\u33c4", "\u33c5",
                "\u33c6", "\u33c7", "\u33c8", "\u33c9", "\u33ca", "\u33cb",
                "\u33cc", "\u33cd", "\u33ce", "\u33cf", "\u33d0", "\u33d1",
                "\u33d2", "\u33d3", "\u33d4", "\u33d5", "\u33d6", "\u33d7",
                "\u33d8", "\u33d9", "\u33da", "\u33db", "\u33dc", "\u33dd",
                "\u33de", "\u33df", "\u33e0", "\u33e1", "\u33e2", "\u33e3",
                "\u33e4", "\u33e5", "\u33e6", "\u33e7", "\u33e8", "\u33e9",
                "\u33ea", "\u33eb", "\u33ec", "\u33ed", "\u33ee", "\u33ef",
                "\u33f0", "\u33f1", "\u33f2", "\u33f3", "\u33f4", "\u33f5",
                "\u33f6", "\u33f7", "\u33f8", "\u33f9", "\u33fa", "\u33fb",
                "\u33fc", "\u33fd", "\u33fe", "\u33ff",
        ]
        self.assertEqual(len(seps), 256)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
                "customer\u30a2\u30d1\u30fc\u30c8support", "customer\u30a2\u30eb\u30d5\u30a1support", "customer\u30a2\u30f3\u30da\u30a2support",
                "customer\u30a2\u30fc\u30ebsupport", "customer\u30a4\u30cb\u30f3\u30b0support", "customer\u30a4\u30f3\u30c1support",
                "customer\u30a6\u30a9\u30f3support", "customer\u30a8\u30b9\u30af\u30fc\u30c9support", "customer\u30a8\u30fc\u30ab\u30fcsupport",
                "customer\u30aa\u30f3\u30b9support", "customer\u30aa\u30fc\u30e0support", "customer\u30ab\u30a4\u30easupport",
                "customer\u30ab\u30e9\u30c3\u30c8support", "customer\u30ab\u30ed\u30ea\u30fcsupport", "customer\u30ac\u30ed\u30f3support",
                "customer\u30ac\u30f3\u30desupport", "customer\u30ae\u30acsupport", "customer\u30ae\u30cb\u30fcsupport",
                "customer\u30ad\u30e5\u30ea\u30fcsupport", "customer\u30ae\u30eb\u30c0\u30fcsupport", "customer\u30ad\u30edsupport",
                "customer\u30ad\u30ed\u30b0\u30e9\u30e0support", "customer\u30ad\u30ed\u30e1\u30fc\u30c8\u30ebsupport", "customer\u30ad\u30ed\u30ef\u30c3\u30c8support",
                "customer\u30b0\u30e9\u30e0support", "customer\u30b0\u30e9\u30e0\u30c8\u30f3support", "customer\u30af\u30eb\u30bc\u30a4\u30edsupport",
                "customer\u30af\u30ed\u30fc\u30cdsupport", "customer\u30b1\u30fc\u30b9support", "customer\u30b3\u30eb\u30casupport",
                "customer\u30b3\u30fc\u30ddsupport", "customer\u30b5\u30a4\u30af\u30ebsupport", "customer\u30b5\u30f3\u30c1\u30fc\u30e0support",
                "customer\u30b7\u30ea\u30f3\u30b0support", "customer\u30bb\u30f3\u30c1support", "customer\u30bb\u30f3\u30c8support",
                "customer\u30c0\u30fc\u30b9support", "customer\u30c7\u30b7support", "customer\u30c9\u30ebsupport",
                "customer\u30c8\u30f3support", "customer\u30ca\u30cesupport", "customer\u30ce\u30c3\u30c8support",
                "customer\u30cf\u30a4\u30c4support", "customer\u30d1\u30fc\u30bb\u30f3\u30c8support", "customer\u30d1\u30fc\u30c4support",
                "customer\u30d0\u30fc\u30ec\u30ebsupport", "customer\u30d4\u30a2\u30b9\u30c8\u30ebsupport", "customer\u30d4\u30af\u30ebsupport",
                "customer\u30d4\u30b3support", "customer\u30d3\u30ebsupport", "customer\u30d5\u30a1\u30e9\u30c3\u30c9support",
                "customer\u30d5\u30a3\u30fc\u30c8support", "customer\u30d6\u30c3\u30b7\u30a7\u30ebsupport", "customer\u30d5\u30e9\u30f3support",
                "customer\u30d8\u30af\u30bf\u30fc\u30ebsupport", "customer\u30da\u30bdsupport", "customer\u30da\u30cb\u30d2support",
                "customer\u30d8\u30eb\u30c4support", "customer\u30da\u30f3\u30b9support", "customer\u30da\u30fc\u30b8support",
                "customer\u30d9\u30fc\u30bfsupport", "customer\u30dd\u30a4\u30f3\u30c8support", "customer\u30dc\u30eb\u30c8support",
                "customer\u30db\u30f3support", "customer\u30dd\u30f3\u30c9support", "customer\u30db\u30fc\u30ebsupport",
                "customer\u30db\u30fc\u30f3support", "customer\u30de\u30a4\u30af\u30edsupport", "customer\u30de\u30a4\u30ebsupport",
                "customer\u30de\u30c3\u30cfsupport", "customer\u30de\u30eb\u30afsupport", "customer\u30de\u30f3\u30b7\u30e7\u30f3support",
                "customer\u30df\u30af\u30ed\u30f3support", "customer\u30df\u30easupport", "customer\u30df\u30ea\u30d0\u30fc\u30ebsupport",
                "customer\u30e1\u30acsupport", "customer\u30e1\u30ac\u30c8\u30f3support", "customer\u30e1\u30fc\u30c8\u30ebsupport",
                "customer\u30e4\u30fc\u30c9support", "customer\u30e4\u30fc\u30ebsupport", "customer\u30e6\u30a2\u30f3support",
                "customer\u30ea\u30c3\u30c8\u30ebsupport", "customer\u30ea\u30e9support", "customer\u30eb\u30d4\u30fcsupport",
                "customer\u30eb\u30fc\u30d6\u30ebsupport", "customer\u30ec\u30e0support", "customer\u30ec\u30f3\u30c8\u30b2\u30f3support",
                "customer\u30ef\u30c3\u30c8support", "customer0\u70b9support", "customer1\u70b9support",
                "customer2\u70b9support", "customer3\u70b9support", "customer4\u70b9support",
                "customer5\u70b9support", "customer6\u70b9support", "customer7\u70b9support",
                "customer8\u70b9support", "customer9\u70b9support", "customer10\u70b9support",
                "customer11\u70b9support", "customer12\u70b9support", "customer13\u70b9support",
                "customer14\u70b9support", "customer15\u70b9support", "customer16\u70b9support",
                "customer17\u70b9support", "customer18\u70b9support", "customer19\u70b9support",
                "customer20\u70b9support", "customer21\u70b9support", "customer22\u70b9support",
                "customer23\u70b9support", "customer24\u70b9support", "customerhpasupport",
                "customerdasupport", "customerausupport", "customerbarsupport",
                "customerovsupport", "customerpcsupport", "customerdmsupport",
                "customerdm2support", "customerdm3support", "customeriusupport",
                "customer\u5e73\u6210support", "customer\u662d\u548csupport", "customer\u5927\u6b63support",
                "customer\u660e\u6cbbsupport", "customer\u682a\u5f0f\u4f1a\u793esupport", "customerpasupport",
                "customernasupport", "customer\u03bcasupport", "customermasupport",
                "customerkasupport", "customerkbsupport", "customermbsupport",
                "customergbsupport", "customercalsupport", "customerkcalsupport",
                "customerpfsupport", "customernfsupport", "customer\u03bcfsupport",
                "customer\u03bcgsupport", "customermgsupport", "customerkgsupport",
                "customerhzsupport", "customerkhzsupport", "customermhzsupport",
                "customerghzsupport", "customerthzsupport", "customer\u03bclsupport",
                "customermlsupport", "customerdlsupport", "customerklsupport",
                "customerfmsupport", "customernmsupport", "customer\u03bcmsupport",
                "customermmsupport", "customercmsupport", "customerkmsupport",
                "customermm2support", "customercm2support", "customerm2support",
                "customerkm2support", "customermm3support", "customercm3support",
                "customerm3support", "customerkm3support", "customerm ssupport",
                "customerm s2support", "customerkpasupport", "customermpasupport",
                "customergpasupport", "customerradsupport", "customerrad ssupport",
                "customerrad s2support", "customerpssupport", "customernssupport",
                "customer\u03bcssupport", "customermssupport", "customerpvsupport",
                "customernvsupport", "customer\u03bcvsupport", "customermvsupport",
                "customerkvsupport", "customerpwsupport", "customernwsupport",
                "customer\u03bcwsupport", "customermwsupport", "customerkwsupport",
                "customerk\u03c9support", "customerm\u03c9support", "customera m support",
                "customerbqsupport", "customerccsupport", "customercdsupport",
                "customerc kgsupport", "customerco support", "customerdbsupport",
                "customergysupport", "customerhasupport", "customerhpsupport",
                "customerinsupport", "customerkksupport", "customerktsupport",
                "customerlmsupport", "customerlnsupport", "customerlogsupport",
                "customerlxsupport", "customermilsupport", "customermolsupport",
                "customerphsupport", "customerp m support", "customerppmsupport",
                "customerprsupport", "customersrsupport", "customersvsupport",
                "customerwbsupport", "customerv msupport", "customera msupport",
                "customer1\u65e5support", "customer2\u65e5support", "customer3\u65e5support",
                "customer4\u65e5support", "customer5\u65e5support", "customer6\u65e5support",
                "customer7\u65e5support", "customer8\u65e5support", "customer9\u65e5support",
                "customer10\u65e5support", "customer11\u65e5support", "customer12\u65e5support",
                "customer13\u65e5support", "customer14\u65e5support", "customer15\u65e5support",
                "customer16\u65e5support", "customer17\u65e5support", "customer18\u65e5support",
                "customer19\u65e5support", "customer20\u65e5support", "customer21\u65e5support",
                "customer22\u65e5support", "customer23\u65e5support", "customer24\u65e5support",
                "customer25\u65e5support", "customer26\u65e5support", "customer27\u65e5support",
                "customer28\u65e5support", "customer29\u65e5support", "customer30\u65e5support",
                "customer31\u65e5support", "customergalsupport",
        }
        self.assertEqual(len(expected), 251)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        # Five pairs expand to spellings differing
        # only in letter case, so casefolding merges
        # each pair into one label with four documents;
        # every other form keeps its own two.
        merged = {
                "customerpasupport", "customermbsupport",
                "customerkmsupport", "customermvsupport",
                "customermwsupport",
        }
        self.assertEqual(dict(model.label_counts),
                         {**{label: (4 if label in merged else 2)
                             for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today",
             "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u3300op"},
            {"text": "cafe menu friday",
             "label": "caf\u00e9\u3300bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u3300bar"},
            {"text": "cafe menu sunday",
             "label": "customer\u3190support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f16fsupport"},
            {"text": "cafe menu tuesday",
             "label": "customer \u3300 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u33ff support"},
            {"text": "cafe menu thursday2",
             "label": "customer \u33a7 support"},
            {"text": "cafe menu thursday",
             "label": "customer \u0375 support"},
            {"text": "cafe menu friday2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu monday2",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1, "co\u30a2\u30d1\u30fc\u30c8op": 1,
                          "caf\u00e9\u30a2\u30d1\u30fc\u30c8bar": 1, "cafe\u30a2\u30d1\u30fc\u30c8bar": 1,
                          "customer support": 2, "customer \u30a2\u30d1\u30fc\u30c8 support": 1,
                          "customer gal support": 1, "customer m s support": 1,
                          "customer \u0375 support": 1, "customer \u0888 support": 1,
                          "customer \u2052 support": 1, "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        # A lone square apaato symbol expands to the text it
        # abbreviates, so it is a meaningful label on
        # its own, not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\u3300"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\u30a2\u30d1\u30fc\u30c8": 1, "account": 1})



    def test_label_circled_ideograph_other_symbols_stay(self):
        # Classification pin (So NFKC-expanding revisit,
        # fifth batch): the circled ideograph other symbols
        # U+328A-U+32B0 do not fold as label separators. All
        # 39 assigned forms expand through NFKC to the
        # single ideograph each encloses, joined to its
        # neighbours, with no case-only pairs and no
        # internal separator in any expansion, so the 39
        # forms load as 39 distinct labels and folding them
        # would erase the ideograph each label carries and
        # merge distinct classes. They stay part of the
        # label, like the square word and unit forms pinned
        # before them and like the Greek lower numeral sign
        # U+0375, the Arabic raised round dot U+0888, the
        # commercial minus sign U+2052 and the Coptic
        # fraction one half U+2CFD; the Korean standard
        # symbol U+327F and the circled postal mark U+3036,
        # which encode no letter or word, still fold. This
        # pins 39 of the 280 other symbols that expand
        # through NFKC and stay part of the label, leaving
        # 241 unpinned.
        seps = [
                "\u328a", "\u328b", "\u328c", "\u328d", "\u328e", "\u328f",
                "\u3290", "\u3291", "\u3292", "\u3293", "\u3294", "\u3295",
                "\u3296", "\u3297", "\u3298", "\u3299", "\u329a", "\u329b",
                "\u329c", "\u329d", "\u329e", "\u329f", "\u32a0", "\u32a1",
                "\u32a2", "\u32a3", "\u32a4", "\u32a5", "\u32a6", "\u32a7",
                "\u32a8", "\u32a9", "\u32aa", "\u32ab", "\u32ac", "\u32ad",
                "\u32ae", "\u32af", "\u32b0",
        ]
        self.assertEqual(len(seps), 39)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
                "customer\u6708support", "customer\u706bsupport", "customer\u6c34support",
                "customer\u6728support", "customer\u91d1support", "customer\u571fsupport",
                "customer\u65e5support", "customer\u682asupport", "customer\u6709support",
                "customer\u793esupport", "customer\u540dsupport", "customer\u7279support",
                "customer\u8ca1support", "customer\u795dsupport", "customer\u52b4support",
                "customer\u79d8support", "customer\u7537support", "customer\u5973support",
                "customer\u9069support", "customer\u512asupport", "customer\u5370support",
                "customer\u6ce8support", "customer\u9805support", "customer\u4f11support",
                "customer\u5199support", "customer\u6b63support", "customer\u4e0asupport",
                "customer\u4e2dsupport", "customer\u4e0bsupport", "customer\u5de6support",
                "customer\u53f3support", "customer\u533bsupport", "customer\u5b97support",
                "customer\u5b66support", "customer\u76e3support", "customer\u4f01support",
                "customer\u8cc7support", "customer\u5354support", "customer\u591csupport",
        }
        self.assertEqual(len(expected), 39)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today",
             "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u328aop"},
            {"text": "cafe menu friday",
             "label": "caf\u00e9\u328abar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u328abar"},
            {"text": "cafe menu sunday",
             "label": "customer\u327fsupport"},
            {"text": "cafe menu monday",
             "label": "customer\u3036support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u328a support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u32b0 support"},
            {"text": "cafe menu thursday",
             "label": "customer \u0375 support"},
            {"text": "cafe menu friday2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu monday2",
             "label": "customer \u2f00 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1, "co\u6708op": 1,
                          "caf\u00e9\u6708bar": 1, "cafe\u6708bar": 1,
                          "customer support": 2, "customer \u6708 support": 1,
                          "customer \u591c support": 1, "customer \u0375 support": 1,
                          "customer \u0888 support": 1, "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer \u4e00 support": 1})
        # A lone circled ideograph moon expands to the ideograph it
        # encloses, so it is a meaningful label on
        # its own, not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\u328a"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\u6708": 1, "account": 1})


    def test_label_squared_cjk_ideograph_other_symbols_stay(self):
        # Classification pin (So NFKC-expanding revisit,
        # sixth batch): the squared CJK ideograph other
        # symbols U+1F210-U+1F23B do not fold as label
        # separators. All 44 assigned forms expand through
        # NFKC to the single character each encloses -- 43
        # ideographs and the squared katakana de U+1F213 --
        # joined to its neighbours, with no case-only pairs
        # and no internal separator in any expansion, so the
        # 44 forms load as 44 distinct labels and folding
        # them would erase the character each label carries
        # and merge distinct classes. They stay part of the
        # label, like the circled ideograph forms pinned
        # before them and like the Greek lower numeral sign
        # U+0375, the Arabic raised round dot U+0888, the
        # commercial minus sign U+2052 and the Coptic
        # fraction one half U+2CFD; the ideographic
        # annotation linking mark U+3190 and the circled
        # human figure U+1F16F, which encode no letter or
        # word, still fold. This pins 44 of the 241 other
        # symbols that expand through NFKC and stay part of
        # the label, leaving 197 unpinned.
        seps = [
                "\U0001f210", "\U0001f211", "\U0001f212", "\U0001f213", "\U0001f214", "\U0001f215",
                "\U0001f216", "\U0001f217", "\U0001f218", "\U0001f219", "\U0001f21a", "\U0001f21b",
                "\U0001f21c", "\U0001f21d", "\U0001f21e", "\U0001f21f", "\U0001f220", "\U0001f221",
                "\U0001f222", "\U0001f223", "\U0001f224", "\U0001f225", "\U0001f226", "\U0001f227",
                "\U0001f228", "\U0001f229", "\U0001f22a", "\U0001f22b", "\U0001f22c", "\U0001f22d",
                "\U0001f22e", "\U0001f22f", "\U0001f230", "\U0001f231", "\U0001f232", "\U0001f233",
                "\U0001f234", "\U0001f235", "\U0001f236", "\U0001f237", "\U0001f238", "\U0001f239",
                "\U0001f23a", "\U0001f23b",
        ]
        self.assertEqual(len(seps), 44)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
                "customer\u624bsupport", "customer\u5b57support", "customer\u53ccsupport",
                "customer\u30c7support", "customer\u4e8csupport", "customer\u591asupport",
                "customer\u89e3support", "customer\u5929support", "customer\u4ea4support",
                "customer\u6620support", "customer\u7121support", "customer\u6599support",
                "customer\u524dsupport", "customer\u5f8csupport", "customer\u518dsupport",
                "customer\u65b0support", "customer\u521dsupport", "customer\u7d42support",
                "customer\u751fsupport", "customer\u8ca9support", "customer\u58f0support",
                "customer\u5439support", "customer\u6f14support", "customer\u6295support",
                "customer\u6355support", "customer\u4e00support", "customer\u4e09support",
                "customer\u904asupport", "customer\u5de6support", "customer\u4e2dsupport",
                "customer\u53f3support", "customer\u6307support", "customer\u8d70support",
                "customer\u6253support", "customer\u7981support", "customer\u7a7asupport",
                "customer\u5408support", "customer\u6e80support", "customer\u6709support",
                "customer\u6708support", "customer\u7533support", "customer\u5272support",
                "customer\u55b6support", "customer\u914dsupport",
        }
        self.assertEqual(len(expected), 44)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today",
             "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001f210op"},
            {"text": "cafe menu friday",
             "label": "caf\u00e9\U0001f210bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001f210bar"},
            {"text": "cafe menu sunday",
             "label": "customer\u3190support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f16fsupport"},
            {"text": "cafe menu tuesday",
             "label": "customer \U0001f210 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \U0001f23b support"},
            {"text": "cafe menu thursday",
             "label": "customer \u0375 support"},
            {"text": "cafe menu friday2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu monday2",
             "label": "customer \u328a support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1, "co\u624bop": 1,
                          "caf\u00e9\u624bbar": 1, "cafe\u624bbar": 1,
                          "customer support": 2, "customer \u624b support": 1,
                          "customer \u914d support": 1, "customer \u0375 support": 1,
                          "customer \u0888 support": 1, "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer \u6708 support": 1})
        # A lone squared CJK ideograph hand expands to the ideograph it
        # encloses, so it is a meaningful label on
        # its own, not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\U0001f210"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\u624b": 1, "account": 1})

    def test_label_squared_latin_other_symbols_stay(self):
        # Classification pin (So NFKC-expanding revisit,
        # seventh batch): the squared Latin other symbols
        # U+1F130-U+1F14F do not fold as label separators.
        # All 32 assigned forms expand through NFKC to the
        # capital letter or letters each encloses -- the
        # 26 single letters A-Z plus HV, MV, SD, SS, PPV
        # and WC -- joined to their neighbours and
        # casefolded with the rest of the label, with no
        # case-only pairs and no internal separator in any
        # expansion, so the 32 forms load as 32 distinct
        # labels and folding them would erase the letter
        # text each label carries and merge distinct
        # classes. They stay part of the label, like the
        # squared CJK ideograph forms pinned before them
        # and like the Greek lower numeral sign U+0375,
        # the Arabic raised round dot U+0888, the
        # commercial minus sign U+2052 and the Coptic
        # fraction one half U+2CFD; the ideographic
        # annotation linking mark U+3190 and the circled
        # human figure U+1F16F, which encode no letter or
        # word, still fold. This pins 32 of the 197 other
        # symbols that expand through NFKC and stay part of
        # the label, leaving 165 unpinned.
        seps = [
                "\U0001f130", "\U0001f131", "\U0001f132", "\U0001f133", "\U0001f134", "\U0001f135",
                "\U0001f136", "\U0001f137", "\U0001f138", "\U0001f139", "\U0001f13a", "\U0001f13b",
                "\U0001f13c", "\U0001f13d", "\U0001f13e", "\U0001f13f", "\U0001f140", "\U0001f141",
                "\U0001f142", "\U0001f143", "\U0001f144", "\U0001f145", "\U0001f146", "\U0001f147",
                "\U0001f148", "\U0001f149", "\U0001f14a", "\U0001f14b", "\U0001f14c", "\U0001f14d",
                "\U0001f14e", "\U0001f14f",
        ]
        self.assertEqual(len(seps), 32)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
                "customerasupport", "customerbsupport", "customercsupport",
                "customerdsupport", "customeresupport", "customerfsupport",
                "customergsupport", "customerhsupport", "customerisupport",
                "customerjsupport", "customerksupport", "customerlsupport",
                "customermsupport", "customernsupport", "customerosupport",
                "customerpsupport", "customerqsupport", "customerrsupport",
                "customerssupport", "customertsupport", "customerusupport",
                "customervsupport", "customerwsupport", "customerxsupport",
                "customerysupport", "customerzsupport", "customerhvsupport",
                "customermvsupport", "customersdsupport", "customersssupport",
                "customerppvsupport", "customerwcsupport",
        }
        self.assertEqual(len(expected), 32)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today",
             "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001f130op"},
            {"text": "cafe menu friday",
             "label": "caf\u00e9\U0001f130bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001f130bar"},
            {"text": "cafe menu sunday",
             "label": "customer\u3190support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f16fsupport"},
            {"text": "cafe menu tuesday",
             "label": "customer \U0001f130 support"},
            {"text": "cafe menu wednesday",
             "label": "customer \U0001f14f support"},
            {"text": "cafe menu thursday",
             "label": "customer \u0375 support"},
            {"text": "cafe menu friday2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu monday2",
             "label": "customer \U0001f210 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1, "coaop": 1,
                          "caf\u00e9abar": 1, "cafeabar": 1,
                          "customer support": 2, "customer a support": 1,
                          "customer wc support": 1, "customer \u0375 support": 1,
                          "customer \u0888 support": 1, "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer \u624b support": 1})
        # A lone squared Latin capital letter A expands to
        # the letter it encloses, so it is a meaningful
        # label on its own, not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\U0001f130"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"a": 1, "account": 1})

    def test_label_parenthesized_hangul_other_symbols_stay(self):
        # Classification pin (So NFKC-expanding revisit,
        # eighth batch): the parenthesized Hangul other
        # symbols U+3200-U+321E do not fold as label
        # separators. All 31 assigned forms expand through
        # NFKC to a parenthesized Hangul jamo, syllable or
        # Korean word -- 14 jamo, 14 syllables in -a, the
        # syllable ju, and the words for morning and
        # afternoon. The parentheses in each expansion are
        # separators and fold to spaces, so the Hangul
        # text stays as its own word between its
        # neighbours (the spaced and unspaced spellings
        # load as the same label), with no case-only pairs,
        # and the 31 forms load as 31 distinct labels;
        # folding the symbols themselves would erase the
        # Hangul text each label carries and merge distinct
        # classes. They stay part of the label, like the
        # squared Latin forms pinned before them and like
        # the Greek lower numeral sign U+0375, the Arabic
        # raised round dot U+0888, the commercial minus
        # sign U+2052 and the Coptic fraction one half
        # U+2CFD; the Korean standard symbol U+327F and
        # the circled postal mark U+3036, which encode no
        # letter or word, still fold. This pins 31 of the
        # 165 other symbols that expand through NFKC and
        # stay part of the label, leaving 134 unpinned.
        seps = [
                "\u3200", "\u3201", "\u3202", "\u3203", "\u3204", "\u3205",
                "\u3206", "\u3207", "\u3208", "\u3209", "\u320a", "\u320b",
                "\u320c", "\u320d", "\u320e", "\u320f", "\u3210", "\u3211",
                "\u3212", "\u3213", "\u3214", "\u3215", "\u3216", "\u3217",
                "\u3218", "\u3219", "\u321a", "\u321b", "\u321c", "\u321d",
                "\u321e",
        ]
        self.assertEqual(len(seps), 31)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
                "customer \u1100 support", "customer \u1102 support", "customer \u1103 support",
                "customer \u1105 support", "customer \u1106 support", "customer \u1107 support",
                "customer \u1109 support", "customer \u110b support", "customer \u110c support",
                "customer \u110e support", "customer \u110f support", "customer \u1110 support",
                "customer \u1111 support", "customer \u1112 support", "customer \uac00 support",
                "customer \ub098 support", "customer \ub2e4 support", "customer \ub77c support",
                "customer \ub9c8 support", "customer \ubc14 support", "customer \uc0ac support",
                "customer \uc544 support", "customer \uc790 support", "customer \ucc28 support",
                "customer \uce74 support", "customer \ud0c0 support", "customer \ud30c support",
                "customer \ud558 support", "customer \uc8fc support", "customer \uc624\uc804 support",
                "customer \uc624\ud6c4 support",
        }
        self.assertEqual(len(expected), 31)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today",
             "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u3200op"},
            {"text": "cafe menu friday",
             "label": "caf\u00e9\u3200bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u3200bar"},
            {"text": "cafe menu sunday",
             "label": "customer\u327fsupport"},
            {"text": "cafe menu monday",
             "label": "customer\u3036support"},
            {"text": "cafe menu tuesday",
             "label": "customer\u3200support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u3200 support"},
            {"text": "cafe menu thursday",
             "label": "customer \u321e support"},
            {"text": "cafe menu friday2",
             "label": "customer \u0375 support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu monday2",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu tuesday2",
             "label": "customer \U0001f130 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1, "co \u1100 op": 1,
                          "caf\u00e9 \u1100 bar": 1, "cafe \u1100 bar": 1,
                          "customer support": 2,
                          "customer \u1100 support": 2,
                          "customer \uc624\ud6c4 support": 1,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1, "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer a support": 1})
        # A lone parenthesized Hangul kiyeok expands to the
        # jamo it encloses once the parentheses fold away,
        # so it is a meaningful label on its own, not a
        # separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\u3200"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\u1100": 1, "account": 1})

    def test_label_circled_hangul_other_symbols_stay(self):
        # Classification pin (So NFKC-expanding revisit, ninth
        # batch): the circled Hangul other symbols
        # U+3260-U+327E do not fold as label separators. All
        # 31 assigned forms expand through NFKC to the Hangul
        # text each encloses -- 14 jamo, 14 syllables in -a,
        # the Korean words chamko and jueui, and the syllable
        # ieung u -- joined to their neighbours, with no case-
        # only pairs and no internal separator in any
        # expansion, so the 31 forms load as 31 distinct
        # labels and folding them would erase the Hangul text
        # each label carries and merge distinct classes. The
        # spaced spelling stays distinct from the joined one,
        # and the spaced circled form loads the same as the
        # parenthesized form pinned before it, whose
        # parentheses fold to spaces. They stay part of the
        # label, like the parenthesized Hangul forms pinned
        # before them and like the Greek lower numeral sign
        # U+0375, the Arabic raised round dot U+0888, the
        # commercial minus sign U+2052 and the Coptic fraction
        # one half U+2CFD; the Korean standard symbol U+327F
        # and the circled postal mark U+3036, which encode no
        # letter or word, still fold. This pins 31 of the 134
        # other symbols that expand through NFKC and stay part
        # of the label, leaving 103 unpinned.
        seps = [
                "\u3260", "\u3261", "\u3262", "\u3263", "\u3264", "\u3265",
                "\u3266", "\u3267", "\u3268", "\u3269", "\u326a", "\u326b",
                "\u326c", "\u326d", "\u326e", "\u326f", "\u3270", "\u3271",
                "\u3272", "\u3273", "\u3274", "\u3275", "\u3276", "\u3277",
                "\u3278", "\u3279", "\u327a", "\u327b", "\u327c", "\u327d",
                "\u327e",
        ]
        self.assertEqual(len(seps), 31)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
                "customer\u1100support", "customer\u1102support",
                "customer\u1103support", "customer\u1105support",
                "customer\u1106support", "customer\u1107support",
                "customer\u1109support", "customer\u110bsupport",
                "customer\u110csupport", "customer\u110esupport",
                "customer\u110fsupport", "customer\u1110support",
                "customer\u1111support", "customer\u1112support",
                "customer\uac00support", "customer\ub098support",
                "customer\ub2e4support", "customer\ub77csupport",
                "customer\ub9c8support", "customer\ubc14support",
                "customer\uc0acsupport", "customer\uc544support",
                "customer\uc790support", "customer\ucc28support",
                "customer\uce74support", "customer\ud0c0support",
                "customer\ud30csupport", "customer\ud558support",
                "customer\ucc38\uace0support",
                "customer\uc8fc\uc758support", "customer\uc6b0support",
        }
        self.assertEqual(len(expected), 31)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today",
             "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u3260op"},
            {"text": "cafe menu friday",
             "label": "caf\u00e9\u3260bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u3260bar"},
            {"text": "cafe menu sunday",
             "label": "customer\u327fsupport"},
            {"text": "cafe menu monday",
             "label": "customer\u3036support"},
            {"text": "cafe menu tuesday",
             "label": "customer \u3260 support"},
            {"text": "cafe menu wednesday",
             "label": "customer\u3200support"},
            {"text": "cafe menu thursday",
             "label": "customer \u327e support"},
            {"text": "cafe menu friday2",
             "label": "customer \u0375 support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu monday2",
             "label": "customer \u2cfd support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1, "co\u1100op": 1,
                          "caf\u00e9\u1100bar": 1, "cafe\u1100bar": 1,
                          "customer support": 2,
                          "customer \u1100 support": 2,
                          "customer \uc6b0 support": 1,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1, "customer \u2052 support": 1,
                          "customer \u2cfd support": 1})
        # A lone circled Hangul kiyeok expands to the jamo
        # it encloses, so it is a meaningful label on its
        # own, not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\u3260"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\u1100": 1, "account": 1})

    def test_label_parenthesized_latin_other_symbols_stay(self):
        # Classification pin (So NFKC-expanding revisit, tenth
        # batch): the parenthesized Latin other symbols
        # U+1F110-U+1F12E do not fold as label separators. The
        # 31 assigned forms are the 26 parenthesized capital
        # letters A-Z, the tortoise shell bracketed S U+1F12A,
        # the circled italic C and R, and the circled CD and
        # WZ. The parentheses and tortoise shell brackets in
        # the expansions are separators and fold to spaces, so
        # those letters stay as their own word between their
        # neighbours and the spaced and unspaced spellings
        # load as the same label, while the circled italic and
        # circled pair forms expand to letters joined to their
        # neighbours and casefolded with the rest of the
        # label. There are no case-only pairs, but the
        # bracketed S and the parenthesized S both load as the
        # same spaced s label, so the 31 forms load as 30
        # distinct labels; folding the symbols themselves
        # would erase the letter text each label carries and
        # merge distinct classes. They stay part of the label,
        # like the circled Hangul forms pinned before them and
        # like the Greek lower numeral sign U+0375, the Arabic
        # raised round dot U+0888, the commercial minus sign
        # U+2052 and the Coptic fraction one half U+2CFD; the
        # ideographic annotation linking mark U+3190 and the
        # circled human figure U+1F16F, which encode no letter
        # or word, still fold. This pins 31 of the 103 other
        # symbols that expand through NFKC and stay part of
        # the label, leaving 72 unpinned.
        seps = [
                "\U0001f110", "\U0001f111", "\U0001f112", "\U0001f113", "\U0001f114", "\U0001f115",
                "\U0001f116", "\U0001f117", "\U0001f118", "\U0001f119", "\U0001f11a", "\U0001f11b",
                "\U0001f11c", "\U0001f11d", "\U0001f11e", "\U0001f11f", "\U0001f120", "\U0001f121",
                "\U0001f122", "\U0001f123", "\U0001f124", "\U0001f125", "\U0001f126", "\U0001f127",
                "\U0001f128", "\U0001f129", "\U0001f12a", "\U0001f12b", "\U0001f12c", "\U0001f12d",
                "\U0001f12e",
        ]
        self.assertEqual(len(seps), 31)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
                "customer a support", "customer b support",
                "customer c support", "customer d support",
                "customer e support", "customer f support",
                "customer g support", "customer h support",
                "customer i support", "customer j support",
                "customer k support", "customer l support",
                "customer m support", "customer n support",
                "customer o support", "customer p support",
                "customer q support", "customer r support",
                "customer s support", "customer t support",
                "customer u support", "customer v support",
                "customer w support", "customer x support",
                "customer y support", "customer z support",
                "customercsupport", "customerrsupport",
                "customercdsupport", "customerwzsupport",
        }
        # 31 forms, 30 distinct labels: the tortoise shell
        # bracketed S U+1F12A and the parenthesized S
        # U+1F122 both load as "customer s support".
        self.assertEqual(len(expected), 30)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "customer s support": 4,
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today",
             "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001f110op"},
            {"text": "cafe menu friday",
             "label": "caf\u00e9\U0001f110bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001f110bar"},
            {"text": "cafe menu sunday",
             "label": "customer\u3190support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f16fsupport"},
            {"text": "cafe menu tuesday",
             "label": "customer\U0001f110support"},
            {"text": "cafe menu wednesday",
             "label": "customer \U0001f110 support"},
            {"text": "cafe menu thursday",
             "label": "customer\U0001f122support"},
            {"text": "cafe menu friday2",
             "label": "customer\U0001f12asupport"},
            {"text": "cafe menu saturday2",
             "label": "customer \U0001f12e support"},
            {"text": "cafe menu sunday2",
             "label": "customer \u0375 support"},
            {"text": "cafe menu monday2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu tuesday2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu wednesday2",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu thursday2",
             "label": "customer \u3260 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1, "co a op": 1,
                          "caf\u00e9 a bar": 1, "cafe a bar": 1,
                          "customer support": 2,
                          "customer a support": 2,
                          "customer s support": 2,
                          "customer wz support": 1,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1, "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer \u1100 support": 1})
        # A lone parenthesized Latin capital letter A
        # expands to the letter it encloses once the
        # parentheses fold away, so it is a meaningful
        # label on its own, not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\U0001f110"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"a": 1, "account": 1})

    def test_label_parenthesized_ideograph_other_symbols_stay(self):
        # Classification pin (So NFKC-expanding revisit,
        # eleventh batch): the parenthesized ideograph other
        # symbols U+322A-U+3247 do not fold as label
        # separators. The 30 assigned forms are the 26
        # parenthesized ideographs U+322A-U+3243 (moon, fire,
        # water, wood, metal, earth, sun, stock, have,
        # society, name, special, financial, congratulation,
        # labor, represent, call, study, supervise,
        # enterprise, resource, alliance, festival, rest,
        # self and reach) and the four circled ideographs
        # U+3244-U+3247 (question, kindergarten, school and
        # koto). The parentheses in the parenthesized
        # expansions are separators and fold to spaces, so
        # each ideograph stays as its own word between its
        # neighbours and the spaced and unspaced spellings
        # load as the same label, while the circled forms
        # expand to the bare ideograph joined to its
        # neighbours. There are no case-only pairs and no
        # internal separator beyond those parentheses, so
        # the 30 forms load as 30 distinct labels; folding
        # the symbols themselves would erase the ideograph
        # each label carries and merge distinct classes.
        # They stay part of the label, like the
        # parenthesized Latin forms pinned before them and
        # like the Greek lower numeral sign U+0375, the
        # Arabic raised round dot U+0888, the commercial
        # minus sign U+2052 and the Coptic fraction one
        # half U+2CFD; the ideographic annotation linking
        # mark U+3190 and the circled human figure U+1F16F,
        # which encode no letter or word, still fold. This
        # pins 30 of the 72 other symbols that expand
        # through NFKC and stay part of the label, leaving
        # 42 unpinned.
        seps = [
                "\u322a", "\u322b", "\u322c", "\u322d", "\u322e", "\u322f",
                "\u3230", "\u3231", "\u3232", "\u3233", "\u3234", "\u3235",
                "\u3236", "\u3237", "\u3238", "\u3239", "\u323a", "\u323b",
                "\u323c", "\u323d", "\u323e", "\u323f", "\u3240", "\u3241",
                "\u3242", "\u3243", "\u3244", "\u3245", "\u3246", "\u3247",
        ]
        self.assertEqual(len(seps), 30)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
                "customer \u6708 support", "customer \u706b support",
                "customer \u6c34 support", "customer \u6728 support",
                "customer \u91d1 support", "customer \u571f support",
                "customer \u65e5 support", "customer \u682a support",
                "customer \u6709 support", "customer \u793e support",
                "customer \u540d support", "customer \u7279 support",
                "customer \u8ca1 support", "customer \u795d support",
                "customer \u52b4 support", "customer \u4ee3 support",
                "customer \u547c support", "customer \u5b66 support",
                "customer \u76e3 support", "customer \u4f01 support",
                "customer \u8cc7 support", "customer \u5354 support",
                "customer \u796d support", "customer \u4f11 support",
                "customer \u81ea support", "customer \u81f3 support",
                "customer\u554fsupport", "customer\u5e7csupport",
                "customer\u6587support", "customer\u7b8fsupport",
        }
        self.assertEqual(len(expected), 30)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today",
             "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u322aop"},
            {"text": "cafe menu friday",
             "label": "caf\u00e9\u322abar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u322abar"},
            {"text": "cafe menu sunday",
             "label": "customer\u3190support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f16fsupport"},
            {"text": "cafe menu tuesday",
             "label": "customer\u322asupport"},
            {"text": "cafe menu wednesday",
             "label": "customer \u322a support"},
            {"text": "cafe menu thursday",
             "label": "customer \u328a support"},
            {"text": "cafe menu friday2",
             "label": "customer\u3244support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u3244 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \u0375 support"},
            {"text": "cafe menu monday2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu tuesday2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu wednesday2",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu thursday2",
             "label": "customer \U0001f110 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1, "co \u6708 op": 1,
                          "caf\u00e9 \u6708 bar": 1,
                          "cafe \u6708 bar": 1,
                          "customer support": 2,
                          "customer \u6708 support": 3,
                          "customer\u554fsupport": 1,
                          "customer \u554f support": 1,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1,
                          "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer a support": 1})
        # A lone parenthesized ideograph moon expands to
        # the ideograph it encloses once the parentheses
        # fold away, so it is a meaningful label on its
        # own, not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\u322a"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\u6708": 1, "account": 1})

    def test_label_ideographic_annotation_other_symbols_stay(self):
        # Classification pin (So NFKC-expanding revisit,
        # twelfth batch): the ideographic annotation other
        # symbols U+3196-U+319F do not fold as label
        # separators. All 10 assigned forms expand through
        # NFKC to the single ideograph each stands for --
        # top, middle, bottom, first, second, third,
        # fourth, heaven, earth and man -- joined to their
        # neighbours, with no case-only pairs and no
        # internal separator in any expansion, so the 10
        # forms load as 10 distinct labels and folding
        # them would erase the ideograph each label
        # carries and merge distinct classes. The spaced
        # spelling stays distinct from the joined one.
        # They stay part of the label, like the
        # parenthesized ideograph forms pinned before them
        # and like the Greek lower numeral sign U+0375,
        # the Arabic raised round dot U+0888, the
        # commercial minus sign U+2052 and the Coptic
        # fraction one half U+2CFD; the neighbouring
        # ideographic annotation linking mark U+3190 and
        # reverse mark U+3191, which expand to no letter
        # or word, still fold. This pins 10 of the 42
        # other symbols that expand through NFKC and stay
        # part of the label, leaving 32 unpinned.
        seps = [
                "\u3196", "\u3197", "\u3198", "\u3199", "\u319a", "\u319b",
                "\u319c", "\u319d", "\u319e", "\u319f",
        ]
        self.assertEqual(len(seps), 10)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
                "customer\u4e0asupport", "customer\u4e2dsupport",
                "customer\u4e0bsupport", "customer\u7532support",
                "customer\u4e59support", "customer\u4e19support",
                "customer\u4e01support", "customer\u5929support",
                "customer\u5730support", "customer\u4ebasupport",
        }
        self.assertEqual(len(expected), 10)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today",
             "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u3196op"},
            {"text": "cafe menu friday",
             "label": "caf\u00e9\u3196bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u3196bar"},
            {"text": "cafe menu sunday",
             "label": "customer\u3190support"},
            {"text": "cafe menu monday",
             "label": "customer\u3191support"},
            {"text": "cafe menu tuesday",
             "label": "customer\u3196support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u3196 support"},
            {"text": "cafe menu thursday",
             "label": "customer \u319f support"},
            {"text": "cafe menu friday2",
             "label": "customer \u0375 support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu monday2",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu tuesday2",
             "label": "customer \u322a support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1, "co\u4e0aop": 1,
                          "caf\u00e9\u4e0abar": 1,
                          "cafe\u4e0abar": 1,
                          "customer support": 2,
                          "customer\u4e0asupport": 1,
                          "customer \u4e0a support": 1,
                          "customer \u4eba support": 1,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1,
                          "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer \u6708 support": 1})
        # A lone ideographic annotation top mark expands
        # to the ideograph it stands for, so it is a
        # meaningful label on its own, not a
        # separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\u3196"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\u4e0a": 1, "account": 1})

    def test_label_tortoise_shell_bracketed_cjk_other_symbols_stay(self):
        # Classification pin (So NFKC-expanding revisit,
        # thirteenth batch): the tortoise shell bracketed
        # CJK other symbols U+1F240-U+1F248 do not fold as
        # label separators. All 9 assigned forms expand
        # through NFKC to the tortoise shell brackets
        # U+3014/U+3015 around the single ideograph each
        # encloses -- origin, three, two, safety, point,
        # strike, steal, victory and defeat. The brackets
        # are separators and fold to spaces, so each
        # ideograph stays as its own word between its
        # neighbours and the spaced and unspaced spellings
        # load as the same label. There are no case-only
        # pairs, so the 9 forms load as 9 distinct labels;
        # folding the symbols themselves would erase the
        # ideograph each label carries and merge distinct
        # classes. They stay part of the label, like the
        # ideographic annotation forms pinned before them
        # and like the Greek lower numeral sign U+0375, the
        # Arabic raised round dot U+0888, the commercial
        # minus sign U+2052 and the Coptic fraction one
        # half U+2CFD; the ideographic annotation linking
        # mark U+3190 and the circled human figure U+1F16F,
        # which encode no letter or word, still fold. This
        # pins 9 of the 32 other symbols that expand
        # through NFKC and stay part of the label, leaving
        # 23 unpinned.
        seps = [
                "\U0001f240", "\U0001f241", "\U0001f242",
                "\U0001f243", "\U0001f244", "\U0001f245",
                "\U0001f246", "\U0001f247", "\U0001f248",
        ]
        self.assertEqual(len(seps), 9)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
                "customer \u672c support", "customer \u4e09 support",
                "customer \u4e8c support", "customer \u5b89 support",
                "customer \u70b9 support", "customer \u6253 support",
                "customer \u76d7 support", "customer \u52dd support",
                "customer \u6557 support",
        }
        self.assertEqual(len(expected), 9)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today",
             "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\U0001f240op"},
            {"text": "cafe menu friday",
             "label": "caf\u00e9\U0001f240bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\U0001f240bar"},
            {"text": "cafe menu sunday",
             "label": "customer\u3190support"},
            {"text": "cafe menu monday",
             "label": "customer\U0001f16fsupport"},
            {"text": "cafe menu tuesday",
             "label": "customer\U0001f240support"},
            {"text": "cafe menu wednesday",
             "label": "customer \U0001f240 support"},
            {"text": "cafe menu thursday",
             "label": "customer \U0001f248 support"},
            {"text": "cafe menu friday2",
             "label": "customer \u0375 support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu monday2",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu tuesday2",
             "label": "customer \u3196 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1, "co \u672c op": 1,
                          "caf\u00e9 \u672c bar": 1,
                          "cafe \u672c bar": 1,
                          "customer support": 2,
                          "customer \u672c support": 2,
                          "customer \u6557 support": 1,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1,
                          "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer \u4e0a support": 1})
        # A lone tortoise shell bracketed origin expands
        # to the ideograph it encloses, so it is a
        # meaningful label on its own, not a
        # separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\U0001f240"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"\u672c": 1, "account": 1})

    def test_label_letterlike_other_symbols_stay(self):
        # Classification pin (So NFKC-expanding revisit,
        # fourteenth batch): the letterlike other symbols
        # do not fold as label separators. The 11 assigned
        # forms that expand through NFKC are account of
        # U+2100, addressed to the subject U+2101, degree
        # Celsius U+2103, care of U+2105, cada una U+2106,
        # degree Fahrenheit U+2109, numero sign U+2116,
        # service mark U+2120, telephone sign U+2121, trade
        # mark sign U+2122 and facsimile sign U+213B. The
        # slash in the a/c, a/s, c/o and c/u expansions and
        # the degree sign in the Celsius and Fahrenheit
        # expansions fold to spaces, while the numero,
        # service, telephone, trade and facsimile
        # expansions join their neighbours casefolded, so
        # the spaced spelling stays distinct from the
        # joined one. There are no case-only pairs, so the
        # 11 forms load as 11 distinct labels; folding the
        # symbols themselves would erase the word each
        # label carries and merge distinct classes. They
        # stay part of the label, like the tortoise shell
        # bracketed CJK forms pinned before them and like
        # the Greek lower numeral sign U+0375, the Arabic
        # raised round dot U+0888, the commercial minus
        # sign U+2052 and the Coptic fraction one half
        # U+2CFD; the centre line symbol U+2104 and the
        # sound recording copyright U+2117, which encode
        # no letter or word, still fold. This pins 11 of
        # the 23 other symbols that expand through NFKC and
        # stay part of the label, leaving 12 unpinned.
        seps = [
                "\u2100", "\u2101", "\u2103", "\u2105", "\u2106",
                "\u2109", "\u2116", "\u2120", "\u2121", "\u2122",
                "\u213b",
        ]
        self.assertEqual(len(seps), 11)
        docs = [
            {"text": f"refund invoice payment {i} {j}",
             "label": f"customer{sep}support"}
            for i, sep in enumerate(seps) for j in range(2)
        ] + [
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                "\n".join(json.dumps(doc) for doc in docs),
                encoding="utf-8",
            )
            loaded = load_private_documents(source)
        expected = {
                "customera csupport", "customera ssupport",
                "customer csupport", "customerc osupport",
                "customerc usupport", "customer fsupport",
                "customernosupport", "customersmsupport",
                "customertelsupport", "customertmsupport",
                "customerfaxsupport",
        }
        self.assertEqual(len(expected), 11)
        self.assertEqual({doc["label"] for doc in loaded},
                         expected | {"account"})
        self.assertNotIn("customer support", expected)
        model = PrivateClassifier().fit(docs)
        self.assertEqual(dict(model.label_counts),
                         {**{label: 2 for label in expected},
                          "account": 2})
        mixed = PrivateClassifier().fit([
            {"text": "cafe menu today",
             "label": "coop"},
            {"text": "cafe menu tomorrow",
             "label": "co\u2100op"},
            {"text": "cafe menu friday",
             "label": "caf\u00e9\u2100bar"},
            {"text": "cafe menu saturday",
             "label": "cafe\u2100bar"},
            {"text": "cafe menu sunday",
             "label": "customer\u2104support"},
            {"text": "cafe menu monday",
             "label": "customer\u2117support"},
            {"text": "cafe menu tuesday",
             "label": "customer\u2100support"},
            {"text": "cafe menu wednesday",
             "label": "customer \u2100 support"},
            {"text": "cafe menu thursday",
             "label": "customer \u213b support"},
            {"text": "cafe menu friday2",
             "label": "customer \u0375 support"},
            {"text": "cafe menu saturday2",
             "label": "customer \u0888 support"},
            {"text": "cafe menu sunday2",
             "label": "customer \u2052 support"},
            {"text": "cafe menu monday2",
             "label": "customer \u2cfd support"},
            {"text": "cafe menu tuesday2",
             "label": "customer \U0001f240 support"},
        ])
        self.assertEqual(dict(mixed.label_counts),
                         {"coop": 1, "coa cop": 1,
                          "caf\u00e9a cbar": 1,
                          "cafea cbar": 1,
                          "customer support": 2,
                          "customera csupport": 1,
                          "customer a c support": 1,
                          "customer fax support": 1,
                          "customer \u0375 support": 1,
                          "customer \u0888 support": 1,
                          "customer \u2052 support": 1,
                          "customer \u2cfd support": 1,
                          "customer \u672c support": 1})
        # A lone account of sign expands to the a/c text
        # it stands for, so it is a meaningful label on
        # its own, not a separator-only one.
        lone = PrivateClassifier().fit([
            {"text": "refund invoice", "label": "\u2100"},
            {"text": "login help", "label": "account"},
        ])
        self.assertEqual(dict(lone.label_counts),
                         {"a c": 1, "account": 1})

    def test_modifier_letter_apostrophe_matches_ascii(self):
        # Regression: "donʼt" with U+02BC (a Unicode letter, so
        # one token) matched nothing trained on "don't" (don + t),
        # while the curly-apostrophe spelling routed fine.
        model = PrivateClassifier().fit([
            {"text": "don't refund this payment", "label": "billing"},
            {"text": "can't pay this invoice", "label": "billing"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ])
        for spelling in ("don\u02bct", "can\u02b9t", "don\u02bbt",
                         "don\u02bdt"):
            self.assertEqual(model.predict(spelling), "billing",
                             repr(spelling))
        pasted = PrivateClassifier().fit([
            {"text": "don\u02bct refund payment", "label": "billing"},
            {"text": "can\u02bct pay invoice", "label": "billing"},
            {"text": "password login reset", "label": "account"},
            {"text": "login password help", "label": "account"},
        ])
        self.assertEqual(pasted.predict("don't"), "billing")
        # Half-rings mark distinct consonants and must not fold.
        with self.assertRaisesRegex(PrivateDataError, "no words"):
            model.predict("don\u02bft")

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


    def test_unknown_words_predict_raises_instead_of_prior_label(self):
        # Regression: text made only of words never trained on
        # silently returned whichever label priors/smoothing
        # favoured, indistinguishable from a real routing decision.
        model = PrivateClassifier().fit([
            {"text": "refund bill payment", "label": "billing"},
            {"text": "refund invoice payment", "label": "billing"},
            {"text": "refund charge payment", "label": "billing"},
            {"text": "password login reset", "label": "account"},
        ])
        with self.assertRaisesRegex(PrivateDataError, "no words"):
            model.predict("zzz qqq unknown")
        # One known word among unknowns is still real evidence.
        self.assertEqual(model.predict("refund zzz"), "billing")

    def test_punctuation_only_training_document_rejected(self):
        # Regression: a punctuation-only document loaded fine,
        # inflated its label prior with no features, and crashed
        # the demo mid-report if it landed in the holdout.
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            rows = [
                {"text": "!!! ???", "label": "billing"},
                {"text": "refund invoice charge", "label": "billing"},
                {"text": "password login reset", "label": "account"},
                {"text": "login help account", "label": "account"},
            ]
            source.write_text(
                "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
            )
            with self.assertRaisesRegex(PrivateDataError, "line 1"):
                load_private_documents(source)
        with self.assertRaisesRegex(PrivateDataError, "no usable words"):
            PrivateClassifier().fit(
                [{"text": "!!!", "label": "billing"}]
            )

    def test_malformed_fit_records_raise_named_error(self):
        # Regression: fit() leaked KeyError/TypeError on malformed
        # records and accepted blank/non-string labels, which then
        # came back out of predict() as routing decisions.
        for records in (
            [{"label": "billing"}],
            [{"text": 123, "label": "billing"}],
            [{"text": "refund bill", "label": "  "}],
            [{"text": "refund bill", "label": 5}],
            ["not a record"],
            "not a list",
        ):
            with self.assertRaises(PrivateDataError):
                PrivateClassifier().fit(records)

    def test_unclassifiable_holdout_counts_incorrect_not_crash(self):
        # Every document uses words no other document shares, so
        # each holdout case is honestly unclassifiable: the report
        # must score it incorrect, not crash or guess from priors.
        groups = {
            "billing": ["alpha bravo", "charlie delta",
                        "echo foxtrot", "golf hotel"],
            "account": ["india juliet", "kilo lima",
                        "mike november", "oscar papa"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            _write_jsonl(source, groups)
            report = train_private_demo(source)
            self.assertEqual(report["after"]["accuracy"], 0.0)
            self.assertEqual(
                report["after"]["unclassifiable_holdout"],
                report["holdout_documents"],
            )

    def test_csv_repeated_column_and_ragged_row_rejected(self):
        # Regression: "text,Text,label" silently trained on the
        # second text column; extra fields were silently dropped.
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.csv"
            source.write_text(
                "text,Text,label\n"
                "refund bill,IGNORED,billing\n"
                "invoice charge,x,billing\n"
                "password login,x,account\n"
                "reset password,x,account\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(PrivateDataError, "repeats"):
                load_private_documents(source)
            source.write_text(
                "text,label\n"
                "refund bill,billing,extra\n"
                "invoice charge,billing\n"
                "password login,account\n"
                "reset password,account\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(PrivateDataError, "line 2"):
                load_private_documents(source)

    def test_jsonl_repeated_key_rejected(self):
        # Regression: a record repeating "text" silently kept only
        # the last value, training on a document nobody supplied.
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            source.write_text(
                '{"text": "refund bill", "text": "password login",'
                ' "label": "billing"}\n'
                '{"text": "invoice charge", "label": "billing"}\n'
                '{"text": "password login", "label": "account"}\n'
                '{"text": "reset password", "label": "account"}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(PrivateDataError, "repeats key"):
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
