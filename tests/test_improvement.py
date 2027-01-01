import contextlib
import io
import json
import os
import struct
import tempfile
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import gravion_trainner
from gravion_trainner import cli
from gravion_trainner.evaluator import EvalCase, dedupe_cases, score_output
from gravion_trainner.improvement import (
    build_preference_pairs,
    check_mistake_regressions,
    dedupe_mistakes,
    dialogue_cross_check,
    experiment_gate,
    load_mistakes,
    mistake_fingerprint,
    mistake_regression_cases,
    propose_methods,
    summarize_mistakes,
)
from gravion_trainner.parameters import (
    MAX_NPY_HEADER_BYTES,
    capacity_plan,
    count_catalog_parameters,
    count_numeric_leaves,
    count_parameters_in_json_file,
    count_parameters_in_npz_file,
    count_parameters_in_paths,
)


def _npy_bytes(descr, shape):
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape!r}, }}".encode("latin1")
    padding = 64 - ((10 + len(header) + 1) % 64)
    header = header + b" " * padding + b"\n"
    body = descr[1:] if descr[:1] in ("<", ">", "|", "=") else descr
    count = 1
    for dim in shape:
        count *= dim
    payload = b"\x00" * (count * int(body[1:]))
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + payload
from gravion_trainner.projects import project_registry


MISTAKES = [
    {
        "prompt": "Explain TLS",
        "rejected": "TLS is a file format",
        "corrected": "TLS provides encryption and authentication",
        "route": "chat",
        "score_before": 0.0,
        "score_after": 1.0,
    },
    {
        "prompt": "Reset my password",
        "rejected": "Your order is cancelled",
        "corrected": "Use the password reset link",
        "route": "support",
        "score_before": 0.25,
        "score_after": 0.75,
    },
    {
        "prompt": "What is TLS used for?",
        "rejected": "TLS stores passwords",
        "corrected": "TLS secures connections with encryption",
        "route": "chat",
        "score_before": 0.0,
        "score_after": 0.5,
    },
]


class ProjectRegistryTests(unittest.TestCase):
    def test_registry_includes_all_gravion_projects(self):
        names = [project["name"] for project in project_registry()]
        self.assertEqual(
            names,
            ["gravion-ai", "rasgulla-ai", "gravion-hacker", "gravion-trainner"],
        )


class ParameterTests(unittest.TestCase):
    def test_count_numeric_leaves_counts_complex_as_two(self):
        self.assertEqual(count_numeric_leaves([1 + 2j, 3.5]), 3)
        with self.assertRaises(ValueError):
            count_numeric_leaves([complex(float("inf"), 1.0)])

    def test_count_numeric_leaves_excludes_booleans(self):
        self.assertEqual(count_numeric_leaves({"a": [1, 2.5, True], "b": {"c": 3}}), 3)

    def test_count_numeric_leaves_rejects_non_finite_values(self):
        # A NaN or Infinity leaf is not a stored parameter;
        # counting it would inflate a verified total.
        with self.assertRaises(ValueError):
            count_numeric_leaves({"a": [1.0, float("nan")]})
        with self.assertRaises(ValueError):
            count_numeric_leaves([float("inf")])

    def test_count_numeric_leaves_handles_deep_nesting(self):
        nested: object = 1
        for _ in range(5000):
            nested = [nested]
        self.assertEqual(count_numeric_leaves(nested), 1)

    def test_count_numeric_leaves_counts_tuple_leaves(self):
        # Tuple leaves are stored values too: skipping
        # them would undercount a direct caller's data
        # silently.
        self.assertEqual(count_numeric_leaves({"a": (1, (2, 3)), "b": [4]}), 4)

    def test_count_numeric_leaves_counts_set_leaves(self):
        # Sets from a direct caller hold stored values
        # too; skipping them would undercount silently.
        self.assertEqual(count_numeric_leaves({"a": {1, 2}, "b": frozenset({3})}), 3)

    def test_count_numeric_leaves_counts_decimal_and_fraction_leaves(self):
        # Decimal and Fraction leaves from a direct
        # caller are stored numeric values: skipping
        # them would undercount silently, and a
        # non-finite Decimal is not a stored parameter.
        from decimal import Decimal
        from fractions import Fraction

        self.assertEqual(
            count_numeric_leaves({"a": [Decimal("1.5"), Fraction(1, 3)], "b": 2}),
            3,
        )
        with self.assertRaises(ValueError):
            count_numeric_leaves([Decimal("NaN")])
        with self.assertRaises(ValueError):
            count_numeric_leaves([Decimal("Infinity")])

    def test_count_parameters_in_json_file_rejects_zero_leaves(self):
        # A JSON weights file with no numeric leaves
        # stores no weights: it must fail by name
        # instead of reporting a plausible-looking zero.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.json"
            weights.write_text(json.dumps({"note": "empty"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no numeric parameters"):
                count_parameters_in_json_file(weights)

    def test_count_parameters_in_paths_reports_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.json"
            weights.write_text(json.dumps({"w": [[1, 2], [3]]}), encoding="utf-8")
            result = count_parameters_in_paths([weights, Path(tmp) / "missing.json"])
        self.assertEqual(result["current_parameters"], 3)
        self.assertEqual(len(result["missing"]), 1)

    def test_count_parameters_in_npz_file_counts_numeric_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2, 3)))
                archive.writestr("b.npy", _npy_bytes("<f4", (4,)))
                archive.writestr("flags.npy", _npy_bytes("|b1", (5,)))
                archive.writestr("scalar.npy", _npy_bytes("<i8", ()))
            self.assertEqual(count_parameters_in_npz_file(weights), 11)
            result = count_parameters_in_paths([weights])
        self.assertEqual(result["current_parameters"], 11)

    def test_count_parameters_in_npz_rejects_invisible_entry_name(self):
        # An invisible character makes one entry
        # name read as another while folding to a
        # different key, so one stored array could
        # be counted twice behind a clean-looking
        # listing: reject it instead of folding it
        # away silently.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("w\u200b.npy", _npy_bytes("<f8", (2,)))
            with self.assertRaisesRegex(ValueError, "invisible"):
                count_parameters_in_npz_file(weights)

    def test_count_parameters_in_npz_rejects_blank_rendering_entry_name(self):
        # A blank-rendering character shows as
        # nothing in listings yet folds to a
        # different key, so it impersonates the
        # clean entry name and one stored array
        # could be counted twice behind a
        # clean-looking listing, as an invisible
        # character does.
        for bad_name in ("w\ufe0f.npy", "w\u3164.npy", "w\u180f.npy"):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(bad_name, _npy_bytes("<f8", (2,)))
                with self.assertRaisesRegex(ValueError, "blank-rendering"):
                    count_parameters_in_npz_file(weights)

    def test_unassigned_private_use_and_orphan_mark_catalog_and_entry_names_rejected(self):
        # Regression: a catalog model id or weights
        # archive entry name carrying an unassigned,
        # private-use or orphan-mark character was
        # refused for case identities yet counted
        # cleanly here, keying a model or stored
        # array that shows as a box, blank or
        # placeholder in listings and could be
        # counted twice behind a clean-looking
        # name. Both counters name it now, while
        # real unicode ids and entry names still
        # count.
        for bad, pattern in (
            ("model\u0378x", "unassigned or private-use"),
            ("model\ue000x", "unassigned or private-use"),
            ("model-\u0301", "orphan combining marks"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                catalog = Path(tmp) / "models.json"
                catalog.write_text(
                    json.dumps(
                        {"models": [{"id": bad, "parameter_count": 10}]}
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, pattern):
                    count_catalog_parameters(catalog)
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(bad + ".npy", _npy_bytes("<f8", (2,)))
                with self.assertRaisesRegex(ValueError, pattern):
                    count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "हिंदी", "parameter_count": 10},
                            {"id": "caf\u00e9", "parameter_count": 5},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                count_catalog_parameters(catalog)["catalog_parameters"], 15
            )
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("हिंदी.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("caf\u00e9.npy", _npy_bytes("<f8", (3,)))
            self.assertEqual(count_parameters_in_npz_file(weights), 5)

    def test_count_parameters_in_npz_rejects_cyrillic_lookalike_entry_name(self):
        # A Cyrillic lookalike letter reads as the
        # Latin letter it resembles in listings yet
        # compares as a different entry name, so it
        # impersonates the clean entry and one stored
        # array could be counted twice behind a
        # clean-looking listing, as an invisible
        # character does.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("w\u0430.npy", _npy_bytes("<f8", (2,)))
            with self.assertRaisesRegex(ValueError, "Cyrillic lookalike"):
                count_parameters_in_npz_file(weights)

    def test_count_parameters_in_npz_rejects_greek_lookalike_entry_name(self):
        # A Greek lookalike letter reads as the
        # Latin letter it resembles in listings yet
        # compares as a different entry name, so it
        # impersonates the clean entry the same way.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("w\u03bf.npy", _npy_bytes("<f8", (2,)))
            with self.assertRaisesRegex(ValueError, "Greek lookalike"):
                count_parameters_in_npz_file(weights)

    def test_count_parameters_in_npz_rejects_fullwidth_entry_name(self):
        # A fullwidth letter reads as the ASCII
        # letter in listings yet compares as a
        # different entry name, so it impersonates
        # the clean entry and one stored array could
        # be counted twice behind a clean-looking
        # listing, as a lookalike letter does.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("w\uff57.npy", _npy_bytes("<f8", (2,)))
            with self.assertRaisesRegex(ValueError, "fullwidth"):
                count_parameters_in_npz_file(weights)

    def test_count_parameters_in_npz_rejects_dot_slash_whitespace_and_decomposed_entry_names(self):
        # A dot-shaped or slash-shaped character reads
        # as the separator in listings yet compares as
        # a different entry name, a non-plain-space
        # whitespace character renders as a plain
        # space, and a decomposed spelling renders as
        # the composed spelling, so each impersonates
        # the clean entry and one stored array could
        # be counted twice behind a clean-looking
        # listing, as a fullwidth letter does. A plain
        # dot, a plain slash and a plain space in an
        # entry name stay valid.
        for bad_name, pattern in (
            ("chat\u2024support.npy", "dot impersonator"),
            ("chat\ufe52support.npy", "dot impersonator"),
            ("chat\uff0fsupport.npy", "slash impersonator"),
            ("chat\u00a0support.npy", "whitespace impersonator"),
            ("cafe\u0301.npy", "decomposed"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(bad_name, _npy_bytes("<f8", (2,)))
                with self.assertRaisesRegex(ValueError, pattern):
                    count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("chat.support.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("dir/chat support.npy", _npy_bytes("<f8", (2,)))
            self.assertEqual(count_parameters_in_npz_file(weights), 4)

    def test_count_parameters_in_npz_rejects_colon_and_semicolon_impostor_entry_names(self):
        # A colon-shaped or semicolon-shaped character reads
        # as the separator in listings yet compares as a
        # different entry name, so it impersonates the clean
        # entry and one stored array could be counted twice
        # behind a clean-looking listing, as a dot impostor
        # does. The endpoint hostname and path validators
        # already reject both families; the archive entry
        # names carried no colon or semicolon check at all.
        # A plain colon and a plain semicolon in an entry
        # name stay valid.
        for bad_name, pattern in (
            ("chat\uff1asupport.npy", "colon impersonator"),
            ("chat\u2236support.npy", "colon impersonator"),
            ("chat\u0589support.npy", "colon impersonator"),
            ("chat\ufe13support.npy", "colon impersonator"),
            ("chat\uff1bsupport.npy", "semicolon impersonator"),
            ("chat\u061bsupport.npy", "semicolon impersonator"),
            ("chat\u1364support.npy", "semicolon impersonator"),
            ("chat\u204fsupport.npy", "semicolon impersonator"),
            ("chat\u236esupport.npy", "semicolon impersonator"),
            ("chat\u2e35support.npy", "semicolon impersonator"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(bad_name, _npy_bytes("<f8", (2,)))
                with self.assertRaisesRegex(ValueError, pattern):
                    count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("chat:support.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("chat;support.npy", _npy_bytes("<f8", (2,)))
            self.assertEqual(count_parameters_in_npz_file(weights), 4)

    def test_count_parameters_in_npz_rejects_dollar_percent_equals_at_and_backslash_impostor_entry_names(self):
        # A dollar-, percent-, equals-, at-sign- or
        # backslash-shaped character reads as the marker
        # or separator in listings yet compares as a
        # different entry name, so it impersonates the clean
        # entry and one stored array could be counted twice
        # behind a clean-looking listing, as a colon impostor
        # does. The project identities already rejected the
        # percent and equals families; the archive entry
        # names carried no dollar, percent, equals, at-sign
        # or backslash check at all. A plain dollar sign,
        # percent sign, equals sign, commercial at or
        # backslash in an entry name stays valid.
        for bad_name, pattern in (
            ("chat\uff04support.npy", "dollar impersonator"),
            ("chat\uff05support.npy", "percent impersonator"),
            ("chat\u066asupport.npy", "percent impersonator"),
            ("chat\u2030support.npy", "percent impersonator"),
            ("chat\u2031support.npy", "percent impersonator"),
            ("chat\uff1dsupport.npy", "equals impersonator"),
            ("chat\u2248support.npy", "equals impersonator"),
            ("chat\u2261support.npy", "equals impersonator"),
            ("chat\u2550support.npy", "equals impersonator"),
            ("chat\uff20support.npy", "at-sign impersonator"),
            ("chat\uff3csupport.npy", "backslash impersonator"),
            ("chat\u2216support.npy", "backslash impersonator"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(bad_name, _npy_bytes("<f8", (2,)))
                with self.assertRaisesRegex(ValueError, pattern):
                    count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("chat$support.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("chat%support.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("chat=support.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("chat@support.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("chat\\support.npy", _npy_bytes("<f8", (2,)))
            self.assertEqual(count_parameters_in_npz_file(weights), 10)

    def test_count_parameters_in_npz_rejects_comma_impostor_entry_names(self):
        # A comma-shaped character reads as the list
        # separator in listings yet compares as a
        # different entry name, so it impersonates the clean
        # entry and one stored array could be counted twice
        # behind a clean-looking listing, as a semicolon
        # impostor does. The archive entry names carried
        # no comma check at all, while the small-form
        # commas and the single low-9 quote were already
        # named by the compatibility and quote checks. A
        # plain comma in an entry name stays valid.
        for bad_name, pattern in (
            ("chat\uff0csupport.npy", "comma impersonator"),
            ("chat\u3001support.npy", "comma impersonator"),
            ("chat\u060csupport.npy", "comma impersonator"),
            ("chat\uff64support.npy", "comma impersonator"),
            ("chat\u2e32support.npy", "comma impersonator"),
            ("chat\u2e34support.npy", "comma impersonator"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(bad_name, _npy_bytes("<f8", (2,)))
                with self.assertRaisesRegex(ValueError, pattern):
                    count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("chat,support.npy", _npy_bytes("<f8", (2,)))
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_dash_impostor_entry_names(self):
        # A dash-shaped character reads as the hyphen
        # separator in listings yet compares as a
        # different entry name, so it impersonates the
        # clean entry and one stored array could be
        # counted twice behind a clean-looking listing,
        # as a dot impostor does. A plain hyphen-minus
        # in an entry name stays valid.
        for bad_name in (
            "chat\u2010support.npy",
            "chat\u2013support.npy",
            "chat\u2212support.npy",
            "chat\uff0dsupport.npy",
            "chat\u2043support.npy",
            "chat\u2e3asupport.npy",
            "chat\u2e3bsupport.npy",
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(bad_name, _npy_bytes("<f8", (2,)))
                with self.assertRaisesRegex(ValueError, "dash impersonator"):
                    count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("chat-support.npy", _npy_bytes("<f8", (2,)))
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_underscore_quote_and_asterisk_entry_names(self):
        # A non-ASCII underscore, typographic quote
        # or asterisk-shaped symbol reads as the
        # separator, quote or wildcard character in
        # listings yet compares as a different entry
        # name, so it impersonates the clean entry and
        # one stored array could be counted twice behind
        # a clean-looking listing, as a dash impostor
        # does. The modifier-letter apostrophes fail
        # with the quote reason, not the spacing-modifier
        # one. A plain ASCII underscore or apostrophe
        # in an entry name stays valid.
        for bad_name, pattern in (
            ("chat\uff3fsupport.npy", "underscore impersonator"),
            ("chat\u203fsupport.npy", "underscore impersonator"),
            ("chat\u2040support.npy", "underscore impersonator"),
            ("chat\ufe4fsupport.npy", "underscore impersonator"),
            ("chat\u2017support.npy", "underscore impersonator"),
            ("chat\u2019support.npy", "quote impersonator"),
            ("chat\u201csupport.npy", "quote impersonator"),
            ("chat\u02b9support.npy", "quote impersonator"),
            ("chat\u02basupport.npy", "quote impersonator"),
            ("chat\u02bbsupport.npy", "quote impersonator"),
            ("chat\u02bcsupport.npy", "quote impersonator"),
            ("chat\u201asupport.npy", "quote impersonator"),
            ("chat\u201esupport.npy", "quote impersonator"),
            ("chat\uff02support.npy", "quote impersonator"),
            ("chat\uff07support.npy", "quote impersonator"),
            ("chat\u2032support.npy", "quote impersonator"),
            ("chat\u00absupport.npy", "quote impersonator"),
            ("chat\u00bbsupport.npy", "quote impersonator"),
            ("chat\u05f3support.npy", "quote impersonator"),
            ("chat\u05f4support.npy", "quote impersonator"),
            ("chat\u201bsupport.npy", "quote impersonator"),
            ("chat\u201fsupport.npy", "quote impersonator"),
            ("chat\u275bsupport.npy", "quote impersonator"),
            ("chat\u275csupport.npy", "quote impersonator"),
            ("chat\u275dsupport.npy", "quote impersonator"),
            ("chat\u275esupport.npy", "quote impersonator"),
            ("chat\u275fsupport.npy", "quote impersonator"),
            ("chat\u2760support.npy", "quote impersonator"),
            ("chat\u2e42support.npy", "quote impersonator"),
            ("chat\u301dsupport.npy", "quote impersonator"),
            ("chat\u301esupport.npy", "quote impersonator"),
            ("chat\u301fsupport.npy", "quote impersonator"),
            ("chat\u204esupport.npy", "asterisk impersonator"),
            ("chat\u2217support.npy", "asterisk impersonator"),
            ("chat\u2731support.npy", "asterisk impersonator"),
            ("chat\uff0asupport.npy", "asterisk impersonator"),
            ("chat\uff08support.npy", "parenthesis impersonator"),
            ("chat\uff09support.npy", "parenthesis impersonator"),
            ("chat\uff5fsupport.npy", "parenthesis impersonator"),
            ("chat\uff60support.npy", "parenthesis impersonator"),
            ("chat\u2768support.npy", "parenthesis impersonator"),
            ("chat\u2769support.npy", "parenthesis impersonator"),
            ("chat\u27eesupport.npy", "parenthesis impersonator"),
            ("chat\u27efsupport.npy", "parenthesis impersonator"),
            ("chat\u2985support.npy", "parenthesis impersonator"),
            ("chat\u2986support.npy", "parenthesis impersonator"),
            ("chat\u2e28support.npy", "parenthesis impersonator"),
            ("chat\u2e29support.npy", "parenthesis impersonator"),
            ("chat\uff3bsupport.npy", "bracket impersonator"),
            ("chat\uff3dsupport.npy", "bracket impersonator"),
            ("chat\u3010support.npy", "bracket impersonator"),
            ("chat\u3011support.npy", "bracket impersonator"),
            ("chat\u3014support.npy", "bracket impersonator"),
            ("chat\u3015support.npy", "bracket impersonator"),
            ("chat\u3016support.npy", "bracket impersonator"),
            ("chat\u3017support.npy", "bracket impersonator"),
            ("chat\u301asupport.npy", "bracket impersonator"),
            ("chat\u301bsupport.npy", "bracket impersonator"),
            ("chat\u27e6support.npy", "bracket impersonator"),
            ("chat\u27e7support.npy", "bracket impersonator"),
            ("chat\u298bsupport.npy", "bracket impersonator"),
            ("chat\u298csupport.npy", "bracket impersonator"),
            ("chat\u2772support.npy", "bracket impersonator"),
            ("chat\u2773support.npy", "bracket impersonator"),
            ("chat\u2e26support.npy", "bracket impersonator"),
            ("chat\u2e27support.npy", "bracket impersonator"),
            ("chat\uff5bsupport.npy", "brace impersonator"),
            ("chat\uff5dsupport.npy", "brace impersonator"),
            ("chat\u2983support.npy", "brace impersonator"),
            ("chat\u2984support.npy", "brace impersonator"),
            ("chat\u2774support.npy", "brace impersonator"),
            ("chat\u2775support.npy", "brace impersonator"),
            ("chat\u3008support.npy", "angle impersonator"),
            ("chat\u3009support.npy", "angle impersonator"),
            ("chat\u300asupport.npy", "angle impersonator"),
            ("chat\u300bsupport.npy", "angle impersonator"),
            ("chat\u27e8support.npy", "angle impersonator"),
            ("chat\u27e9support.npy", "angle impersonator"),
            ("chat\u29fcsupport.npy", "angle impersonator"),
            ("chat\u29fdsupport.npy", "angle impersonator"),
            ("chat\u2039support.npy", "angle impersonator"),
            ("chat\u203asupport.npy", "angle impersonator"),
            ("chat\u02c2support.npy", "angle impersonator"),
            ("chat\u02c3support.npy", "angle impersonator"),
            ("chat\u276esupport.npy", "angle impersonator"),
            ("chat\u276fsupport.npy", "angle impersonator"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(bad_name, _npy_bytes("<f8", (2,)))
                with self.assertRaisesRegex(ValueError, pattern):
                    count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("chat_support.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("don't.npy", _npy_bytes("<f8", (2,)))
            self.assertEqual(count_parameters_in_npz_file(weights), 4)

    def test_count_parameters_in_npz_rejects_pipe_tilde_caret_hash_ampersand_question_exclamation_plus_cross_division_grave_entry_names(self):
        # A pipe-, tilde-, caret-, hash-, ampersand-,
        # question-, exclamation-, plus-, cross-,
        # division- or grave-shaped character reads as
        # the separator or marker in listings yet
        # compares as a different entry name, so it
        # impersonates the clean entry and one stored
        # array could be counted twice behind a
        # clean-looking listing, as a dash impostor
        # does. The dental click and modifier-letter
        # vertical lines fail with the pipe reason, not
        # the Latin Extended-B or spacing-modifier one,
        # and the turned ampersand with the ampersand
        # reason, not the letterlike-symbol one. A plain
        # ASCII pipe in an entry name stays valid.
        for bad_name, pattern in (
            ("chat\uff5csupport.npy", "pipe impersonator"),
            ("chat\u2223support.npy", "pipe impersonator"),
            ("chat\u2016support.npy", "pipe impersonator"),
            ("chat\u2758support.npy", "pipe impersonator"),
            ("chat\u23b8support.npy", "pipe impersonator"),
            ("chat\u01c0support.npy", "pipe impersonator"),
            ("chat\u02c8support.npy", "pipe impersonator"),
            ("chat\u02ccsupport.npy", "pipe impersonator"),
            ("chat\uff5esupport.npy", "tilde impersonator"),
            ("chat\u223csupport.npy", "tilde impersonator"),
            ("chat\u223dsupport.npy", "tilde impersonator"),
            ("chat\ufe4bsupport.npy", "tilde impersonator"),
            ("chat\u0303support.npy", "tilde impersonator"),
            ("chat\uff3esupport.npy", "caret impersonator"),
            ("chat\u2038support.npy", "caret impersonator"),
            ("chat\u2303support.npy", "caret impersonator"),
            ("chat\uff03support.npy", "hash impersonator"),
            ("chat\u266fsupport.npy", "hash impersonator"),
            ("chat\u2317support.npy", "hash impersonator"),
            ("chat\uff06support.npy", "ampersand impersonator"),
            ("chat\u204asupport.npy", "ampersand impersonator"),
            ("chat\u214bsupport.npy", "ampersand impersonator"),
            ("chat\uff1fsupport.npy", "question impersonator"),
            ("chat\u00bfsupport.npy", "question impersonator"),
            ("chat\u2047support.npy", "question impersonator"),
            ("chat\u2048support.npy", "question impersonator"),
            ("chat\u203dsupport.npy", "question impersonator"),
            ("chat\uff01support.npy", "exclamation impersonator"),
            ("chat\u00a1support.npy", "exclamation impersonator"),
            ("chat\u203csupport.npy", "exclamation impersonator"),
            ("chat\u2049support.npy", "exclamation impersonator"),
            ("chat\uff0bsupport.npy", "plus impersonator"),
            ("chat\u229esupport.npy", "plus impersonator"),
            ("chat\u2795support.npy", "plus impersonator"),
            ("chat\u271asupport.npy", "plus impersonator"),
            ("chat\u271bsupport.npy", "plus impersonator"),
            ("chat\u00d7support.npy", "cross impersonator"),
            ("chat\u2715support.npy", "cross impersonator"),
            ("chat\u2716support.npy", "cross impersonator"),
            ("chat\u2717support.npy", "cross impersonator"),
            ("chat\u2718support.npy", "cross impersonator"),
            ("chat\u2a2fsupport.npy", "cross impersonator"),
            ("chat\u271csupport.npy", "cross impersonator"),
            ("chat\u2629support.npy", "cross impersonator"),
            ("chat\u00f7support.npy", "division impersonator"),
            ("chat\u27ccsupport.npy", "division impersonator"),
            ("chat\uff40support.npy", "grave impersonator"),
            ("chat\u2035support.npy", "grave impersonator"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(bad_name, _npy_bytes("<f8", (2,)))
                with self.assertRaisesRegex(ValueError, pattern):
                    count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("chat|support.npy", _npy_bytes("<f8", (2,)))
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_compatibility_folding_entry_name(self):
        # A halfwidth Katakana form, small form
        # variant, CJK radical, Kangxi radical,
        # enclosed letter or mathematical alphanumeric
        # reads as the plain spelling in listings yet
        # compares as a different entry name, so each
        # impersonates the clean entry and one stored
        # array could be counted twice behind a
        # clean-looking listing, as a fullwidth letter
        # does.
        for bad_char, family in (
            ("\uff71", "halfwidth Katakana"),
            ("\ufe50", "small form variant"),
            ("\u2e80", "CJK radical supplement"),
            ("\u2f00", "Kangxi radical"),
            ("\u2460", "enclosed"),
            ("\U0001d400", "mathematical"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(f"w{bad_char}.npy", _npy_bytes("<f8", (2,)))
                with self.assertRaisesRegex(ValueError, family):
                    count_parameters_in_npz_file(weights)

    def test_count_parameters_in_npz_rejects_new_compatibility_and_lookalike_entry_names(self):
        # A Roman numeral, superscript or subscript,
        # ordinal indicator, ligature, letterlike symbol,
        # squared letter, small capital, IPA extension,
        # spacing modifier or Latin Extended letter reads
        # as the plain spelling in listings yet compares
        # as a different entry name, so each impersonates
        # the clean entry and one stored array could be
        # counted twice behind a clean-looking listing,
        # as a fullwidth letter does.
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
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(f"w{bad_char}.npy", _npy_bytes("<f8", (2,)))
                with self.assertRaisesRegex(ValueError, family):
                    count_parameters_in_npz_file(weights)

    def test_invisible_characters_in_mistake_routes_rejected(self):
        # A route is matched across the fingerprint,
        # the dedupe and the summary, so a zero-width
        # character splits one route into two groups
        # nobody can tell apart: the loader and the
        # direct-caller paths all reject it, while a
        # clean route fingerprints as before.
        record = {
            "prompt": "hi",
            "rejected": "bad",
            "corrected": "good",
            "route": "ch\u200bat",
        }
        with self.assertRaisesRegex(ValueError, "invisible"):
            mistake_fingerprint(record)
        with self.assertRaisesRegex(ValueError, "invisible"):
            summarize_mistakes([record])
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "mistakes.jsonl"
            log.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invisible"):
                load_mistakes(log)
        clean = {**record, "route": "chat"}
        self.assertEqual(len(mistake_fingerprint(clean)), 64)

    def test_fullwidth_characters_in_mistake_routes_rejected(self):
        # A route is matched across the fingerprint,
        # the dedupe and the summary, so a fullwidth
        # letter splits one route into two groups
        # nobody can tell apart: the loader and the
        # direct-caller paths all reject it, while a
        # clean route fingerprints as before.
        record = {
            "prompt": "hi",
            "rejected": "bad",
            "corrected": "good",
            "route": "ch\uff41t",
        }
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            mistake_fingerprint(record)
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            summarize_mistakes([record])
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "mistakes.jsonl"
            log.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fullwidth"):
                load_mistakes(log)
        clean = {**record, "route": "chat"}
        self.assertEqual(len(mistake_fingerprint(clean)), 64)

    def test_compatibility_folding_characters_in_mistake_routes_rejected(self):
        # A route is matched across the fingerprint,
        # the dedupe and the summary, so a
        # compatibility-folding form splits one route
        # into two groups nobody can tell apart: the
        # loader and the direct-caller paths all
        # reject it, while a clean route fingerprints
        # as before.
        for bad_char, family in (
            ("\uff71", "halfwidth Katakana"),
            ("\ufe50", "small form variant"),
            ("\u2e80", "CJK radical supplement"),
            ("\u2f00", "Kangxi radical"),
            ("\u2460", "enclosed"),
            ("\U0001d400", "mathematical"),
        ):
            record = {
                "prompt": "hi",
                "rejected": "bad",
                "corrected": "good",
                "route": "ch" + bad_char + "t",
            }
            with self.assertRaisesRegex(ValueError, family):
                mistake_fingerprint(record)
            with self.assertRaisesRegex(ValueError, family):
                summarize_mistakes([record])
            with tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / "mistakes.jsonl"
                log.write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_mistakes(log)
        clean = {"prompt": "hi", "rejected": "bad", "corrected": "good", "route": "chat"}
        self.assertEqual(len(mistake_fingerprint(clean)), 64)

    def test_dot_slash_whitespace_and_decomposed_mistake_routes_rejected(self):
        # A route is matched across the fingerprint,
        # the dedupe and the summary, so a dot or slash
        # impostor, a non-plain-space whitespace
        # character or a decomposed spelling splits one
        # route into two groups nobody can tell apart
        # in listings: the loader and the direct-caller
        # paths all reject it, while a clean route with
        # an ASCII dot, an ASCII slash or a plain space
        # fingerprints as before.
        for bad_route, pattern in (
            ("chat\u2024support", "dot impersonator"),
            ("chat\u3002support", "dot impersonator"),
            ("chat\ufe52support", "dot impersonator"),
            ("chat\uff0fsupport", "slash impersonator"),
            ("chat\u2044support", "slash impersonator"),
            ("chat\u00a0support", "whitespace impersonator"),
            ("chat\u2003support", "whitespace impersonator"),
            ("cafe\u0301", "decomposed"),
        ):
            record = {
                "prompt": "hi",
                "rejected": "bad",
                "corrected": "good",
                "route": bad_route,
            }
            with self.assertRaisesRegex(ValueError, pattern):
                mistake_fingerprint(record)
            with self.assertRaisesRegex(ValueError, pattern):
                summarize_mistakes([record])
            with tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / "mistakes.jsonl"
                log.write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    load_mistakes(log)
        for clean_route in ("chat.support", "chat/support", "chat support"):
            clean = {
                "prompt": "hi",
                "rejected": "bad",
                "corrected": "good",
                "route": clean_route,
            }
            self.assertEqual(len(mistake_fingerprint(clean)), 64)

    def test_dash_impostor_mistake_routes_rejected(self):
        # A dash-shaped character reads as the hyphen
        # separator in listings yet compares as a
        # different route, so it splits one route into
        # two groups nobody can tell apart in listings:
        # the loader and the direct-caller paths all
        # reject it, while a clean route with a plain
        # hyphen-minus fingerprints as before. The
        # hyphen bullet, two-em and three-em dashes
        # are dash-shaped too, even though the first
        # is other punctuation and the last two are
        # newer dash punctuation.
        for bad_char, pattern in (
            ("\u2010", "dash impersonator"),            ("\u2011", "dash impersonator"),            ("\u2012", "dash impersonator"),            ("\u2013", "dash impersonator"),            ("\u2014", "dash impersonator"),            ("\u2015", "dash impersonator"),            ("\u2212", "dash impersonator"),            ("\ufe58", "dash impersonator"),            ("\ufe63", "dash impersonator"),            ("\uff0d", "dash impersonator"),            ("\u2043", "dash impersonator"),            ("\u2e3a", "dash impersonator"),            ("\u2e3b", "dash impersonator"),        ):
            record = {
                "prompt": "hi",
                "rejected": "bad",
                "corrected": "good",
                "route": "chat" + bad_char + "support",
            }
            with self.assertRaisesRegex(ValueError, pattern):
                mistake_fingerprint(record)
            with self.assertRaisesRegex(ValueError, pattern):
                summarize_mistakes([record])
            with tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / "mistakes.jsonl"
                log.write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    load_mistakes(log)
        clean = {
            "prompt": "hi",
            "rejected": "bad",
            "corrected": "good",
            "route": "chat-support",
        }
        self.assertEqual(len(mistake_fingerprint(clean)), 64)

    def test_underscore_quote_and_asterisk_impostor_mistake_routes_rejected(self):
        # A non-ASCII underscore, typographic quote
        # or asterisk-shaped symbol reads as the
        # separator, quote or wildcard character in
        # listings yet compares as a different route, so
        # it splits one route into two groups nobody can
        # tell apart in listings: the loader and the
        # direct-caller paths all reject it, while a
        # clean route with a plain ASCII underscore or
        # apostrophe fingerprints as before. The
        # modifier-letter apostrophes fail with the
        # quote reason, not the spacing-modifier one.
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
            record = {
                "prompt": "hi",
                "rejected": "bad",
                "corrected": "good",
                "route": "chat" + bad_char + "support",
            }
            with self.assertRaisesRegex(ValueError, pattern):
                mistake_fingerprint(record)
            with self.assertRaisesRegex(ValueError, pattern):
                summarize_mistakes([record])
            with tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / "mistakes.jsonl"
                log.write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    load_mistakes(log)
        clean = {
            "prompt": "hi",
            "rejected": "bad",
            "corrected": "good",
            "route": "chat_support",
        }
        self.assertEqual(len(mistake_fingerprint(clean)), 64)

    def test_pipe_tilde_caret_hash_ampersand_question_exclamation_plus_cross_division_grave_impostor_mistake_routes_rejected(self):
        # A pipe-, tilde-, caret-, hash-, ampersand-,
        # question-, exclamation-, plus-, cross-,
        # division- or grave-shaped character reads as
        # the separator or marker in listings yet
        # compares as a different route, so it splits
        # one route into two groups nobody can tell
        # apart in listings: the loader and the
        # direct-caller paths all reject it, while a
        # clean route fingerprints as before. The dental
        # click and modifier-letter vertical lines fail
        # with the pipe reason, not the Latin Extended-B
        # or spacing-modifier one, and the turned
        # ampersand with the ampersand reason, not the
        # letterlike-symbol one.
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
        ):
            record = {
                "prompt": "hi",
                "rejected": "bad",
                "corrected": "good",
                "route": "chat" + bad_char + "support",
            }
            with self.assertRaisesRegex(ValueError, pattern):
                mistake_fingerprint(record)
            with self.assertRaisesRegex(ValueError, pattern):
                summarize_mistakes([record])
            with tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / "mistakes.jsonl"
                log.write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    load_mistakes(log)
        clean = {
            "prompt": "hi",
            "rejected": "bad",
            "corrected": "good",
            "route": "chat_support",
        }
        self.assertEqual(len(mistake_fingerprint(clean)), 64)

    def test_colon_semicolon_and_comma_impostor_mistake_routes_rejected(self):
        # A colon-, semicolon- or comma-shaped character
        # reads as the separator in listings yet compares
        # as a different route, so it splits one route
        # into two groups nobody can tell apart in
        # listings: the loader and the direct-caller paths
        # all reject it, while a route carrying a plain
        # colon, semicolon or comma fingerprints as before.
        # The endpoint validators already rejected all
        # three families, but the mistake routes carried
        # no colon, semicolon or comma check at all.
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
            ("\uff0c", "comma impersonator"),
            ("\u3001", "comma impersonator"),
            ("\u060c", "comma impersonator"),
            ("\uff64", "comma impersonator"),
            ("\u2e32", "comma impersonator"),
            ("\u2e34", "comma impersonator"),
        ):
            record = {
                "prompt": "hi",
                "rejected": "bad",
                "corrected": "good",
                "route": "chat" + bad_char + "support",
            }
            with self.assertRaisesRegex(ValueError, pattern):
                mistake_fingerprint(record)
            with self.assertRaisesRegex(ValueError, pattern):
                summarize_mistakes([record])
            with tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / "mistakes.jsonl"
                log.write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    load_mistakes(log)
        for plain_route in ("chat:support", "chat;support", "chat,support"):
            clean = {
                "prompt": "hi",
                "rejected": "bad",
                "corrected": "good",
                "route": plain_route,
            }
            self.assertEqual(len(mistake_fingerprint(clean)), 64)

    def test_dollar_percent_equals_at_and_backslash_impostor_mistake_routes_rejected(self):
        # A dollar-, percent-, equals-, at-sign- or
        # backslash-shaped character reads as the marker
        # or separator in listings yet compares as a
        # different route, so it splits one route into
        # two groups nobody can tell apart in listings:
        # the loader and the direct-caller paths all
        # reject it, while a route carrying a plain
        # dollar sign, percent sign, equals sign,
        # commercial at or backslash fingerprints as
        # before. The project identities already rejected
        # the percent and equals families, but the mistake
        # routes carried no dollar, percent, equals,
        # at-sign or backslash check at all.
        for bad_char, pattern in (
            ("\uff04", "dollar impersonator"),
            ("\uff05", "percent impersonator"),
            ("\u066a", "percent impersonator"),
            ("\u2030", "percent impersonator"),
            ("\u2031", "percent impersonator"),
            ("\uff1d", "equals impersonator"),
            ("\u2248", "equals impersonator"),
            ("\u2261", "equals impersonator"),
            ("\u2550", "equals impersonator"),
            ("\uff20", "at-sign impersonator"),
            ("\uff3c", "backslash impersonator"),
            ("\u2216", "backslash impersonator"),
        ):
            record = {
                "prompt": "hi",
                "rejected": "bad",
                "corrected": "good",
                "route": "chat" + bad_char + "support",
            }
            with self.assertRaisesRegex(ValueError, pattern):
                mistake_fingerprint(record)
            with self.assertRaisesRegex(ValueError, pattern):
                summarize_mistakes([record])
            with tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / "mistakes.jsonl"
                log.write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    load_mistakes(log)
        for plain_route in (
            "chat$support",
            "chat%support",
            "chat=support",
            "chat@support",
            "chat\\support",
        ):
            clean = {
                "prompt": "hi",
                "rejected": "bad",
                "corrected": "good",
                "route": plain_route,
            }
            self.assertEqual(len(mistake_fingerprint(clean)), 64)

    def test_new_compatibility_and_lookalike_characters_in_mistake_routes_rejected(self):
        # A Roman numeral, superscript or subscript,
        # ordinal indicator, ligature, letterlike symbol,
        # squared letter, small capital, IPA extension,
        # spacing modifier or Latin Extended letter in a
        # route reads as the plain spelling in listings
        # yet compares as a different route, so each
        # splits one route into two groups nobody can
        # tell apart: the loader and the direct-caller
        # paths all reject it, while a clean route
        # fingerprints as before.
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
            record = {
                "prompt": "hi",
                "rejected": "bad",
                "corrected": "good",
                "route": "ch" + bad_char + "t",
            }
            with self.assertRaisesRegex(ValueError, family):
                mistake_fingerprint(record)
            with self.assertRaisesRegex(ValueError, family):
                summarize_mistakes([record])
            with tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / "mistakes.jsonl"
                log.write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_mistakes(log)
        clean = {"prompt": "hi", "rejected": "bad", "corrected": "good", "route": "chat"}
        self.assertEqual(len(mistake_fingerprint(clean)), 64)

    def test_cyrillic_and_greek_lookalikes_in_mistake_routes_rejected(self):
        # A route is matched across the fingerprint,
        # the dedupe and the summary, so a Cyrillic
        # or Greek lookalike letter splits one route
        # into two groups nobody can tell apart: the
        # loader and the direct-caller paths all
        # reject it, while a clean route fingerprints
        # as before.
        for bad_char, family in (
            ("\u0430", "Cyrillic"),
            ("\u0440", "Cyrillic"),
            ("\u03b1", "Greek"),
            ("\u03bf", "Greek"),
        ):
            record = {
                "prompt": "hi",
                "rejected": "bad",
                "corrected": "good",
                "route": "ch" + bad_char + "t",
            }
            with self.assertRaisesRegex(ValueError, family):
                mistake_fingerprint(record)
            with self.assertRaisesRegex(ValueError, family):
                summarize_mistakes([record])
            with tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / "mistakes.jsonl"
                log.write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, family):
                    load_mistakes(log)
        clean = {"prompt": "hi", "rejected": "bad", "corrected": "good", "route": "chat"}
        self.assertEqual(len(mistake_fingerprint(clean)), 64)

    def test_blank_rendering_characters_in_mistake_routes_rejected(self):
        # A route is matched across the fingerprint,
        # the dedupe and the summary, so a character
        # that renders as nothing splits one route
        # into two groups nobody can tell apart, and
        # the invisible-category check never sees it:
        # the loader and the direct-caller paths all
        # reject it, while a clean route fingerprints
        # as before.
        for bad_char in ("\ufe0f", "\u034f", "\u3164", "\u2800", "\u180b"):
            record = {
                "prompt": "hi",
                "rejected": "bad",
                "corrected": "good",
                "route": "ch" + bad_char + "t",
            }
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                mistake_fingerprint(record)
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                summarize_mistakes([record])
            with tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / "mistakes.jsonl"
                log.write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "blank-rendering"):
                    load_mistakes(log)
        clean = {"prompt": "hi", "rejected": "bad", "corrected": "good", "route": "chat"}
        self.assertEqual(len(mistake_fingerprint(clean)), 64)

    def test_count_parameters_in_npz_rejects_truncated_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,))[:-1])
            with self.assertRaisesRegex(ValueError, "truncated payload"):
                count_parameters_in_npz_file(weights)

    def test_count_parameters_in_npz_rejects_truncated_non_numeric_payload(self):
        # A boolean, text or datetime entry contributes
        # zero parameters, but its payload must still
        # hold the elements its shape claims: a
        # truncated payload is a corrupt entry a
        # numeric entry would fail, not an array to
        # wave through as zero beside the numeric one.
        def entry_bytes(descr, shape, payload_bytes):
            header = (
                f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape!r}, }}"
            ).encode("latin1")
            padding = 64 - ((10 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x01\x00"
                + struct.pack("<H", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        for descr, shape, payload_bytes in (
            ("|b1", (100,), 3),
            ("<U3", (50,), 4),
            ("<M8[ns]", (10,), 8),
            ("|S4", (10,), 39),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(
                        "extra.npy", entry_bytes(descr, shape, payload_bytes)
                    )
                with self.assertRaisesRegex(ValueError, "truncated payload"):
                    count_parameters_in_npz_file(weights)
        # Full non-numeric payloads still contribute
        # zero beside the numeric array.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("flags.npy", entry_bytes("|b1", (100,), 100))
                archive.writestr("names.npy", entry_bytes("<U3", (50,), 600))
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_oversized_payload(self):
        # A plain array stores exactly the bytes its
        # shape and element size state: bytes past
        # them are stored data the shape does not
        # claim, so counting the shape alone would
        # wave a corrupt entry through a verified
        # count, as a truncated payload fails.
        for bad_entry in (
            ("bad.npy", _npy_bytes("<f8", (2,)) + b"\x00"),
            ("flags.npy", _npy_bytes("|b1", (5,)) + b"\x00"),
            ("empty.npy", _npy_bytes("<f4", (0,)) + b"\x00"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(*bad_entry)
                with self.assertRaisesRegex(ValueError, "oversized payload"):
                    count_parameters_in_npz_file(weights)
        # A standalone .npy weights file states the
        # same exact payload length.
        with tempfile.TemporaryDirectory() as tmp:
            standalone = Path(tmp) / "weights.npy"
            standalone.write_bytes(_npy_bytes("<f4", (2,)) + b"X")
            with self.assertRaisesRegex(ValueError, "oversized payload"):
                count_parameters_in_paths([standalone])
        # Exact payloads still count, a structured
        # record grown by alignment padding still
        # contributes zero, and an object array's
        # pickled stream states no exact length.
        def entry_bytes(descr_repr, shape, payload_bytes):
            header = (
                f"{{'descr': {descr_repr}, 'fortran_order': False, 'shape': {shape!r}, }}"
            ).encode("latin1")
            padding = 64 - ((10 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x01\x00"
                + struct.pack("<H", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr(
                    "records.npy",
                    entry_bytes("[('x', '|b1'), ('y', '<f8')]", (1,), 16),
                )
                archive.writestr(
                    "objects.npy", entry_bytes("'|O'", (3,), 7)
                )
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_invalid_element_sizes(self):
        # A descr such as "<f3" or "<c4" names no stored
        # array: counting its shape at the stated size
        # would report parameters no file holds.
        for descr in ("<f3", "<i3", "<u5", "<c4"):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes(descr, (2,)))
                with self.assertRaisesRegex(ValueError, "invalid .npy header"):
                    count_parameters_in_npz_file(weights)

    def test_count_parameters_in_npz_rejects_unknown_descr_kinds(self):
        # A descr kind outside the stored array kinds
        # names no stored array, as an invalid element
        # size does: counting it as zero would silently
        # drop its claimed elements from the verified
        # total, while known non-numeric kinds such as
        # boolean arrays still contribute zero.
        for descr in ("<z9", "<F4"):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f4", (2,)))
                    archive.writestr("bad.npy", _npy_bytes(descr, (100,)))
                with self.assertRaisesRegex(ValueError, "invalid .npy header"):
                    count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f4", (2,)))
                archive.writestr("flags.npy", _npy_bytes("|b1", (5,)))
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_unknown_npy_versions(self):
        # The header layouts the counter reads are
        # versions 1.0, 2.0 and 3.0: a header stating
        # 1.7 or 2.1 names a layout nobody verified, so
        # counting its shape would report parameters
        # from a corrupt header, while the defined
        # versions still count their stored elements.
        def versioned_npy(major, minor):
            header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }"
            if major == 1:
                padding = 64 - ((10 + len(header) + 1) % 64)
                header = header + b" " * padding + b"\n"
                return (
                    b"\x93NUMPY"
                    + bytes([major, minor])
                    + struct.pack("<H", len(header))
                    + header
                    + b"\x00" * 8
                )
            padding = 64 - ((12 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY"
                + bytes([major, minor])
                + struct.pack("<I", len(header))
                + header
                + b"\x00" * 8
            )

        for major, minor in ((1, 7), (2, 1), (3, 2), (4, 0)):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f4", (2,)))
                    archive.writestr("bad.npy", versioned_npy(major, minor))
                with self.assertRaisesRegex(ValueError, "unsupported .npy version"):
                    count_parameters_in_npz_file(weights)
        for major, minor in ((1, 0), (2, 0), (3, 0)):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", versioned_npy(major, minor))
                self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_malformed_header_fields(self):
        # A stored array's header states exactly its
        # descr, fortran_order and shape: a header
        # missing fortran_order, stating it as a
        # non-boolean, or carrying an extra field names
        # no stored array, so its shape must not count
        # toward a verified total, for a boolean array
        # as much as a numeric one.
        def header_npy(header):
            padding = 64 - ((10 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + b"\x00" * 8

        for header in (
            b"{'descr': '<f4', 'shape': (2,), }",
            b"{'descr': '<f4', 'fortran_order': 'yes', 'shape': (2,), }",
            b"{'descr': '<f4', 'fortran_order': 1, 'shape': (2,), }",
            b"{'descr': '<f4', 'fortran_order': False, 'shape': (2,), 'extra': 1, }",
            b"{'descr': '|b1', 'shape': (2,), }",
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f4", (2,)))
                    archive.writestr("bad.npy", header_npy(header))
                with self.assertRaisesRegex(ValueError, "invalid .npy header"):
                    count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr(
                    "w.npy",
                    header_npy(b"{'descr': '<f4', 'fortran_order': True, 'shape': (2,), }"),
                )
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_oversized_npy_header(self):
        # The header bytes are held in memory and
        # parsed: a stated header length past the
        # limit names no stored array, so it fails as
        # an invalid header instead of loading and
        # parsing an unbounded header, while a header
        # padded within the limit still counts.
        def padded_npy(header_len):
            header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }"
            header = header + b" " * (header_len - len(header) - 1) + b"\n"
            return (
                b"\x93NUMPY\x02\x00"
                + struct.pack("<I", len(header))
                + header
                + b"\x00" * 8
            )

        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f4", (2,)))
                archive.writestr("bad.npy", padded_npy(MAX_NPY_HEADER_BYTES + 64))
            with self.assertRaisesRegex(ValueError, "invalid .npy header"):
                count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", padded_npy(8192))
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_non_ascii_descr_digits(self):
        # Only ASCII digits form a descr size: a
        # superscript digit in the size or subarray
        # dims names no stored array, so it must fail
        # as an invalid header instead of reading as
        # a size.
        for descr in (b"<f\xb2", b"(\xb2,)<f4"):
            header = (
                b"{'descr': '" + descr + b"', 'fortran_order': False, 'shape': (2,), }"
            )
            padding = 64 - ((10 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            payload = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header
            payload += b"\x00" * 64
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", payload)
                with self.assertRaisesRegex(ValueError, "invalid .npy header"):
                    count_parameters_in_npz_file(weights)

    def test_count_parameters_in_npz_ignores_structured_arrays(self):
        header = b"{'descr': [('x', '<f8'), ('n', '<i4')], 'fortran_order': False, 'shape': (3,), }"
        padding = 64 - ((10 + len(header) + 1) % 64)
        header = header + b" " * padding + b"\n"
        structured = (
            b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + b"\x00" * 36
        )
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("records.npy", structured)
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_malformed_structured_descrs(self):
        # A structured entry contributes zero parameters,
        # but a malformed field list names no stored
        # array: returning zero for it would wave a
        # corrupt header through a verified count, as an
        # invalid plain descr or shape would fail.
        def structured_bytes(descr_repr, payload_bytes=0):
            header = (
                f"{{'descr': {descr_repr}, 'fortran_order': False, 'shape': (3,), }}"
            ).encode("latin1")
            padding = 64 - ((10 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x01\x00"
                + struct.pack("<H", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        for descr_repr in (
            "[123]",
            "[('x',)]",
            "[('x', '<f3')]",
            "[('x', '<z9')]",
            "[('x', 5)]",
            "[('x', '<f4', (-1,))]",
            "[('x', [('a', '<f3')])]",
            "[('x', '<Uabc')]",
            "[('x', '<f4'), ('x', '<i4')]",
            "[(('title', 'x'), '<f4'), ('x', '<i4')]",
            "[('x', '<M8[foo]')]",
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr("records.npy", structured_bytes(descr_repr))
                with self.assertRaisesRegex(ValueError, "invalid .npy header"):
                    count_parameters_in_npz_file(weights)
        # Titled fields, padding, subarray fields, nested
        # records, datetime fields and an empty field list
        # are stored structured arrays: they still
        # contribute zero beside the numeric array.
        for descr_repr in (
            "[(('title', 'x'), '<f4'), ('', '|V3'), ('y', '(2,)<i4'), "
            "('z', [('a', '<f4')]), ('t', '<M8[ns]')]",
            # Unnamed fields name no field twice, and a
            # nested record reusing an outer name names
            # its own field.
            "[('x', '<f4'), ('', '<i4'), ('', '<f8'), ('y', [('x', '<f4')])]",
            "[]",
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(
                        "records.npy", structured_bytes(descr_repr, payload_bytes=256)
                    )
                self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_pipe_tilde_caret_hash_ampersand_question_exclamation_plus_cross_division_grave_impostor_structured_field_names(self):
        # A structured descr field name carrying a pipe-,
        # tilde-, caret-, hash-, ampersand-, question-,
        # exclamation-, plus-, cross-, division- or
        # grave-shaped character reads as the ASCII
        # separator or marker in listings yet names a
        # different field, so it impersonates the clean
        # field name the same way one does in an entry
        # name. A plain field name stays usable. The
        # header is version 3.0 so its UTF-8 text can
        # carry the non-latin1 field names at all.
        def structured_bytes(descr_repr, payload_bytes=8):
            header = (
                f"{{'descr': {descr_repr}, 'fortran_order': False, 'shape': (1,), }}"
            ).encode("utf-8")
            padding = 64 - ((12 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x03\x00"
                + struct.pack("<I", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        for char, family in (
            ("\uff5c", "pipe impersonator"),
            ("\uff5e", "tilde impersonator"),
            ("\uff3e", "caret impersonator"),
            ("\uff03", "hash impersonator"),
            ("\uff06", "ampersand impersonator"),
            ("\uff1f", "question impersonator"),
            ("\uff01", "exclamation impersonator"),
            ("\uff0b", "plus impersonator"),
            ("\u00d7", "cross impersonator"),
            ("\u00f7", "division impersonator"),
            ("\uff40", "grave impersonator"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(
                        "records.npy",
                        structured_bytes(
                            f"[('we{char}ight', '<f4'), ('bias', '<f4')]"
                        ),
                    )
                with self.assertRaisesRegex(ValueError, family):
                    count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr(
                    "records.npy",
                    structured_bytes("[('weight', '<f4'), ('bias', '<f4')]"),
                )
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_impostor_structured_field_titles(self):
        # A titled field carries its title beside its
        # stated name: the title names the field in
        # listings too, so a title carrying a pipe-,
        # tilde-, caret-, hash-, ampersand-, question-,
        # exclamation-, plus-, cross-, division- or
        # grave-shaped character impersonates the clean
        # title the same way the stated name does. A
        # plain titled field stays usable. The header
        # is version 3.0 so its UTF-8 text can carry
        # the non-latin1 titles at all.
        def structured_bytes(descr_repr, payload_bytes=8):
            header = (
                f"{{'descr': {descr_repr}, 'fortran_order': False, 'shape': (1,), }}"
            ).encode("utf-8")
            padding = 64 - ((12 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x03\x00"
                + struct.pack("<I", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        for char, family in (
            ("\uff5c", "pipe impersonator"),
            ("\uff5e", "tilde impersonator"),
            ("\uff3e", "caret impersonator"),
            ("\uff03", "hash impersonator"),
            ("\uff06", "ampersand impersonator"),
            ("\uff1f", "question impersonator"),
            ("\uff01", "exclamation impersonator"),
            ("\uff0b", "plus impersonator"),
            ("\u00d7", "cross impersonator"),
            ("\u00f7", "division impersonator"),
            ("\uff40", "grave impersonator"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(
                        "records.npy",
                        structured_bytes(
                            f"[(('we{char}ight', 'weight'), '<f4'), ('bias', '<f4')]"
                        ),
                    )
                with self.assertRaisesRegex(ValueError, family):
                    count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr(
                    "records.npy",
                    structured_bytes(
                        "[(('weight', 'weight'), '<f4'), ('bias', '<f4')]"
                    ),
                )
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_dot_slash_dash_underscore_quote_asterisk_impostor_structured_field_names_and_titles(self):
        # A structured descr field name or title
        # carrying a dot-, slash-, dash-,
        # underscore-, quote- or asterisk-shaped
        # character reads as the ASCII separator or
        # marker in listings yet names a different
        # field, so it impersonates the clean field
        # name the same way one does in an entry
        # name. A plain field name and a plain titled
        # field stay usable. The header is version
        # 3.0 so its UTF-8 text can carry the
        # non-latin1 field names at all.
        def structured_bytes(descr_repr, payload_bytes=8):
            header = (
                f"{{'descr': {descr_repr}, 'fortran_order': False, 'shape': (1,), }}"
            ).encode("utf-8")
            padding = 64 - ((12 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x03\x00"
                + struct.pack("<I", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        for char, family in (
            ("\u2024", "dot impersonator"),
            ("\u2044", "slash impersonator"),
            ("\u2010", "dash impersonator"),
            ("\u2017", "underscore impersonator"),
            ("\u2019", "quote impersonator"),
            ("\uff0a", "asterisk impersonator"),
        ):
            for descr_repr in (
                f"[('we{char}ight', '<f4'), ('bias', '<f4')]",
                f"[(('we{char}ight', 'weight'), '<f4'), ('bias', '<f4')]",
            ):
                with tempfile.TemporaryDirectory() as tmp:
                    weights = Path(tmp) / "weights.npz"
                    with zipfile.ZipFile(weights, "w") as archive:
                        archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                        archive.writestr(
                            "records.npy", structured_bytes(descr_repr)
                        )
                    with self.assertRaisesRegex(ValueError, family):
                        count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr(
                    "records.npy",
                    structured_bytes("[('weight', '<f4'), ('bias', '<f4')]"),
                )
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_parenthesis_bracket_brace_angle_impostor_structured_field_names_and_titles(self):
        # A structured descr field name or title
        # carrying a parenthesis-, bracket-, brace-
        # or angle-shaped character reads as the
        # ASCII grouping character in listings yet
        # names a different field, so it impersonates
        # the clean field name the same way one does
        # in an entry name. A plain field name and a
        # plain titled field stay usable. The header
        # is version 3.0 so its UTF-8 text can carry
        # the non-latin1 field names at all.
        def structured_bytes(descr_repr, payload_bytes=8):
            header = (
                f"{{'descr': {descr_repr}, 'fortran_order': False, 'shape': (1,), }}"
            ).encode("utf-8")
            padding = 64 - ((12 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x03\x00"
                + struct.pack("<I", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        for char, family in (
            ("\uff08", "parenthesis impersonator"),
            ("\u3010", "bracket impersonator"),
            ("\uff5b", "brace impersonator"),
            ("\u3008", "angle impersonator"),
        ):
            for descr_repr in (
                f"[('we{char}ight', '<f4'), ('bias', '<f4')]",
                f"[(('we{char}ight', 'weight'), '<f4'), ('bias', '<f4')]",
            ):
                with tempfile.TemporaryDirectory() as tmp:
                    weights = Path(tmp) / "weights.npz"
                    with zipfile.ZipFile(weights, "w") as archive:
                        archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                        archive.writestr(
                            "records.npy", structured_bytes(descr_repr)
                        )
                    with self.assertRaisesRegex(ValueError, family):
                        count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr(
                    "records.npy",
                    structured_bytes("[('weight', '<f4'), ('bias', '<f4')]"),
                )
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_invisible_and_blank_rendering_structured_field_names_and_titles(self):
        # A structured descr field name or title
        # carrying an invisible character or a
        # blank-rendering character shows as the
        # clean field name in listings yet names a
        # different field, so it impersonates the
        # clean field name the same way one does in
        # an entry name. A plain field name and a
        # plain titled field stay usable. The header
        # is version 3.0 so its UTF-8 text can carry
        # the non-latin1 field names at all.
        def structured_bytes(descr_repr, payload_bytes=8):
            header = (
                f"{{'descr': {descr_repr}, 'fortran_order': False, 'shape': (1,), }}"
            ).encode("utf-8")
            padding = 64 - ((12 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x03\x00"
                + struct.pack("<I", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        for char, family in (
            ("\u200b", "invisible characters"),
            ("\u2060", "invisible characters"),
            ("\u2800", "blank-rendering characters"),
            ("\ufe00", "blank-rendering characters"),
        ):
            for descr_repr in (
                f"[('we{char}ight', '<f4'), ('bias', '<f4')]",
                f"[(('we{char}ight', 'weight'), '<f4'), ('bias', '<f4')]",
            ):
                with tempfile.TemporaryDirectory() as tmp:
                    weights = Path(tmp) / "weights.npz"
                    with zipfile.ZipFile(weights, "w") as archive:
                        archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                        archive.writestr(
                            "records.npy", structured_bytes(descr_repr)
                        )
                    with self.assertRaisesRegex(ValueError, family):
                        count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr(
                    "records.npy",
                    structured_bytes("[('weight', '<f4'), ('bias', '<f4')]"),
                )
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_cyrillic_and_greek_lookalike_structured_field_names_and_titles(self):
        # A structured descr field name or title
        # carrying a Cyrillic or Greek lookalike
        # letter reads as the Latin letter it
        # resembles in listings yet names a
        # different field, so it impersonates the
        # clean field name the same way one does in
        # an entry name. A plain field name and a
        # plain titled field stay usable. The header
        # is version 3.0 so its UTF-8 text can carry
        # the non-latin1 field names at all.
        def structured_bytes(descr_repr, payload_bytes=8):
            header = (
                f"{{'descr': {descr_repr}, 'fortran_order': False, 'shape': (1,), }}"
            ).encode("utf-8")
            padding = 64 - ((12 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x03\x00"
                + struct.pack("<I", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        for char, family in (
            ("\u0430", "Cyrillic lookalike impersonator"),
            ("\u0435", "Cyrillic lookalike impersonator"),
            ("\u03b1", "Greek lookalike impersonator"),
            ("\u03bf", "Greek lookalike impersonator"),
        ):
            for descr_repr in (
                f"[('bi{char}s', '<f4'), ('weight', '<f4')]",
                f"[(('bi{char}s', 'bias'), '<f4'), ('weight', '<f4')]",
            ):
                with tempfile.TemporaryDirectory() as tmp:
                    weights = Path(tmp) / "weights.npz"
                    with zipfile.ZipFile(weights, "w") as archive:
                        archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                        archive.writestr(
                            "records.npy", structured_bytes(descr_repr)
                        )
                    with self.assertRaisesRegex(ValueError, family):
                        count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr(
                    "records.npy",
                    structured_bytes("[('weight', '<f4'), ('bias', '<f4')]"),
                )
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_decomposed_structured_field_names(self):
        # A decomposed spelling (a base letter beside
        # its combining mark) renders as the composed
        # spelling in listings yet compares as a
        # different field, so it impersonates the
        # composed field name the same way a lookalike
        # does. The check covers the stated name and
        # the title of a titled field, in nested records
        # too. A combining tilde on a composable letter
        # is named as a tilde, not as decomposed, the
        # way the endpoint validators already order the
        # two; a genuinely composed spelling stays
        # usable. The header is version 3.0 so its
        # UTF-8 text can carry the combining marks.
        def structured_bytes(descr_repr, payload_bytes=8):
            header = (
                f"{{'descr': {descr_repr}, 'fortran_order': False, 'shape': (1,), }}"
            ).encode("utf-8")
            padding = 64 - ((12 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x03\x00"
                + struct.pack("<I", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        for descr_repr in (
            "[('cafe\u0301', '<f4'), ('bias', '<f4')]",
            "[(('cafe\u0301', 'weight'), '<f4'), ('bias', '<f4')]",
            "[('weight', '<f4'), ('bias', [('cafe\u0301', '<f4')])]",
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(
                        "records.npy", structured_bytes(descr_repr)
                    )
                with self.assertRaisesRegex(
                    ValueError, "decomposed impersonator"
                ):
                    count_parameters_in_npz_file(weights)
        for descr_repr, family in (
            ("[('n\u0303ame', '<f4'), ('bias', '<f4')]", "tilde impersonator"),
            (
                "[(('n\u0303ame', 'weight'), '<f4'), ('bias', '<f4')]",
                "tilde impersonator",
            ),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(
                        "records.npy", structured_bytes(descr_repr)
                    )
                with self.assertRaisesRegex(ValueError, family):
                    count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr(
                    "records.npy",
                    structured_bytes(
                        "[('caf\u00e9', '<f4'), (('caf\u00e9', 'weight'), '<f4'), "
                        "('bias', '<f4')]",
                        payload_bytes=12,
                    ),
                )
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_fullwidth_compatibility_and_lookalike_structured_field_names_and_titles(self):
        # A structured descr field name or title
        # carrying a fullwidth letter, a
        # compatibility-folding form or a lookalike
        # letter reads as the plain spelling in
        # listings yet names a different field, so it
        # impersonates the clean field name the same
        # way one does in an entry name. A plain
        # field name and a plain titled field stay
        # usable. The header is version 3.0 so its
        # UTF-8 text can carry the non-latin1 field
        # names at all.
        def structured_bytes(descr_repr, payload_bytes=8):
            header = (
                f"{{'descr': {descr_repr}, 'fortran_order': False, 'shape': (1,), }}"
            ).encode("utf-8")
            padding = 64 - ((12 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x03\x00"
                + struct.pack("<I", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        for char, family in (
            ("\uff37", "fullwidth impersonator"),
            ("\U0001d434", "mathematical impersonator"),
            ("\u24e6", "enclosed impersonator"),
            ("\ufb01", "ligature impersonator"),
            ("\u1d00", "small capital impersonator"),
            ("\u0101", "Latin Extended-A impersonator"),
        ):
            for descr_repr in (
                f"[('we{char}ight', '<f4'), ('bias', '<f4')]",
                f"[(('we{char}ight', 'weight'), '<f4'), ('bias', '<f4')]",
            ):
                with tempfile.TemporaryDirectory() as tmp:
                    weights = Path(tmp) / "weights.npz"
                    with zipfile.ZipFile(weights, "w") as archive:
                        archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                        archive.writestr(
                            "records.npy", structured_bytes(descr_repr)
                        )
                    with self.assertRaisesRegex(ValueError, family):
                        count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr(
                    "records.npy",
                    structured_bytes("[('weight', '<f4'), ('bias', '<f4')]"),
                )
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_whitespace_impostor_structured_field_names_and_titles(self):
        # A structured descr field name or title
        # carrying a non-plain-space whitespace
        # character renders as a plain space in
        # listings yet names a different field, so it
        # impersonates the clean field name the same
        # way one does in an entry name. A field name
        # carrying plain spaces stays usable. The
        # header is version 3.0 so its UTF-8 text can
        # carry the non-latin1 field names at all.
        def structured_bytes(descr_repr, payload_bytes=8):
            header = (
                f"{{'descr': {descr_repr}, 'fortran_order': False, 'shape': (1,), }}"
            ).encode("utf-8")
            padding = 64 - ((12 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x03\x00"
                + struct.pack("<I", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        for char in ("\u00a0", "\u2003", "\u2007", "\u3000"):
            for descr_repr in (
                f"[('we{char}ight', '<f4'), ('bias', '<f4')]",
                f"[(('we{char}ight', 'weight'), '<f4'), ('bias', '<f4')]",
            ):
                with tempfile.TemporaryDirectory() as tmp:
                    weights = Path(tmp) / "weights.npz"
                    with zipfile.ZipFile(weights, "w") as archive:
                        archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                        archive.writestr(
                            "records.npy", structured_bytes(descr_repr)
                        )
                    with self.assertRaisesRegex(
                        ValueError, "whitespace impersonator"
                    ):
                        count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr(
                    "records.npy",
                    structured_bytes(
                        "[('my weight', '<f4'), ('bias', '<f4')]"
                    ),
                )
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_colon_and_semicolon_impostor_structured_field_names_and_titles(self):
        # A structured descr field name or title carrying
        # a colon-shaped or semicolon-shaped character
        # reads as the separator in listings yet names a
        # different field, so it impersonates the clean
        # field name the same way one does in an entry
        # name. The endpoint hostname and path validators
        # already reject both families; the structured
        # descr field names and titles carried no colon
        # or semicolon check at all. A field name carrying
        # a plain colon or a plain semicolon stays usable.
        # The header is version 3.0 so its UTF-8 text can
        # carry the non-latin1 field names at all.
        def structured_bytes(descr_repr, payload_bytes=8):
            header = (
                f"{{'descr': {descr_repr}, 'fortran_order': False, 'shape': (1,), }}"
            ).encode("utf-8")
            padding = 64 - ((12 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x03\x00"
                + struct.pack("<I", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        for char, family in (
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
            for descr_repr in (
                f"[('we{char}ight', '<f4'), ('bias', '<f4')]",
                f"[(('we{char}ight', 'weight'), '<f4'), ('bias', '<f4')]",
            ):
                with tempfile.TemporaryDirectory() as tmp:
                    weights = Path(tmp) / "weights.npz"
                    with zipfile.ZipFile(weights, "w") as archive:
                        archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                        archive.writestr(
                            "records.npy", structured_bytes(descr_repr)
                        )
                    with self.assertRaisesRegex(ValueError, family):
                        count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr(
                    "records.npy",
                    structured_bytes(
                        "[('we:ight', '<f4'), ('bias;v2', '<f4')]"
                    ),
                )
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_comma_dollar_percent_equals_at_and_backslash_impostor_structured_field_names_and_titles(self):
        # A structured descr field name or title carrying
        # a comma-shaped, dollar-shaped, percent-shaped,
        # equals-shaped, at-shaped or backslash-shaped
        # character reads as the separator or marker in
        # listings yet names a different field, so it
        # impersonates the clean field name the same way
        # one does in an entry name. The structured descr
        # field names and titles carried no comma, dollar,
        # percent, equals, at-sign or backslash check at
        # all; the two consecutive equals sign U+2A75 was
        # not listed in the equals family anywhere. A field
        # name carrying a plain comma, dollar sign, percent
        # sign, equals sign, commercial at or backslash
        # stays usable. The header is version 3.0 so its
        # UTF-8 text can carry the non-latin1 field names
        # at all.
        def structured_bytes(descr_repr, payload_bytes=8):
            header = (
                f"{{'descr': {descr_repr}, 'fortran_order': False, 'shape': (1,), }}"
            ).encode("utf-8")
            padding = 64 - ((12 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x03\x00"
                + struct.pack("<I", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        for char, family in (
            ("\\uff0c", "comma impersonator"),
            ("\\u3001", "comma impersonator"),
            ("\\u060c", "comma impersonator"),
            ("\\uff64", "comma impersonator"),
            ("\\u2e32", "comma impersonator"),
            ("\\u2e34", "comma impersonator"),
            ("\\uff04", "dollar impersonator"),
            ("\\uff05", "percent impersonator"),
            ("\\u066a", "percent impersonator"),
            ("\\u2030", "percent impersonator"),
            ("\\u2031", "percent impersonator"),
            ("\\uff1d", "equals impersonator"),
            ("\\u2248", "equals impersonator"),
            ("\\u2261", "equals impersonator"),
            ("\\u2550", "equals impersonator"),
            ("\\u2a75", "equals impersonator"),
            ("\\uff20", "at-sign impersonator"),
            ("\\uff3c", "backslash impersonator"),
            ("\\u2216", "backslash impersonator"),
        ):
            for descr_repr in (
                f"[('we{char}ight', '<f4'), ('bias', '<f4')]",
                f"[(('we{char}ight', 'weight'), '<f4'), ('bias', '<f4')]",
            ):
                with tempfile.TemporaryDirectory() as tmp:
                    weights = Path(tmp) / "weights.npz"
                    with zipfile.ZipFile(weights, "w") as archive:
                        archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                        archive.writestr(
                            "records.npy", structured_bytes(descr_repr)
                        )
                    with self.assertRaisesRegex(ValueError, family):
                        count_parameters_in_npz_file(weights)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr(
                    "records.npy",
                    structured_bytes(
                        "[('we,ight', '<f4'), ('bia$s%v2=x@y\\\\z', '<f4')]"
                    ),
                )
            self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_zero_size_descrs_and_truncated_records(self):
        # A zero-size text or void descr names no stored
        # array, and a structured payload shorter than
        # its packed record size times its element count
        # does not hold the records its shape claims:
        # waving either through as zero would pass a
        # corrupt entry a numeric entry would fail.
        def entry_bytes(descr_repr, shape, payload_bytes):
            header = (
                f"{{'descr': {descr_repr}, 'fortran_order': False, 'shape': {shape!r}, }}"
            ).encode("latin1")
            padding = 64 - ((10 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x01\x00"
                + struct.pack("<H", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        for descr_repr, shape, payload_bytes, verdict in (
            ("'|S0'", (3,), 0, "invalid .npy header"),
            ("'<U0'", (3,), 0, "invalid .npy header"),
            ("'|V0'", (3,), 0, "invalid .npy header"),
            ("[('x', '<U0')]", (3,), 0, "invalid .npy header"),
            ("[('x', '<f4')]", (4,), 8, "truncated payload"),
            ("[('x', '<f4', (2,))]", (4,), 16, "truncated payload"),
            ("[('x', [('a', '<f8')])]", (2,), 8, "truncated payload"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(
                        "bad.npy", entry_bytes(descr_repr, shape, payload_bytes)
                    )
                with self.assertRaisesRegex(ValueError, verdict):
                    count_parameters_in_npz_file(weights)
        # Records holding their packed bytes still
        # contribute zero beside the numeric array, and
        # an object field's pickled stream states no
        # packed size to verify against.
        for descr_repr, shape, payload_bytes in (
            ("[('x', '<f4')]", (4,), 16),
            ("[('x', '|O')]", (3,), 0),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr(
                        "records.npy", entry_bytes(descr_repr, shape, payload_bytes)
                    )
                self.assertEqual(count_parameters_in_npz_file(weights), 2)

    def test_count_parameters_in_npz_rejects_unknown_datetime_units_and_subarray_gaps(self):
        # A datetime descr carrying an unknown unit and
        # a subarray shape with an empty component name
        # no stored array: counting past them would wave
        # a corrupt header through a verified count.
        def entry_bytes(descr, shape, payload_bytes):
            header = (
                f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape!r}, }}"
            ).encode("latin1")
            padding = 64 - ((10 + len(header) + 1) % 64)
            header = header + b" " * padding + b"\n"
            return (
                b"\x93NUMPY\x01\x00"
                + struct.pack("<H", len(header))
                + header
                + b"\x00" * payload_bytes
            )

        for descr, payload_bytes in (
            ("<M8[foo]", 16),
            ("<m8[fortnights]", 16),
            ("(3,,4)<f4", 48),
            ("(,3)<f4", 12),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                    archive.writestr("bad.npy", entry_bytes(descr, (2,), payload_bytes))
                with self.assertRaisesRegex(ValueError, "invalid .npy header"):
                    count_parameters_in_npz_file(weights)
        # A stored datetime unit contributes zero beside
        # the numeric array, and the canonical "(3,)"
        # subarray shape counts its elements.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("times.npy", entry_bytes("<M8[ns]", (2,), 16))
                archive.writestr("sub.npy", entry_bytes("(3,)<f4", (2,), 24))
            self.assertEqual(count_parameters_in_npz_file(weights), 8)

    def test_count_parameters_in_npz_rejects_invalid_shape_for_non_numeric_arrays(self):
        # A boolean or structured entry contributes zero
        # parameters, but a negative or non-integer shape
        # dimension names no stored array: returning zero
        # for it would wave a corrupt header through a
        # verified count a numeric entry would fail.
        for descr, shape in (("|b1", (-5,)), ("<U5", (True,))):
            with tempfile.TemporaryDirectory() as tmp:
                weights = Path(tmp) / "weights.npz"
                with zipfile.ZipFile(weights, "w") as archive:
                    archive.writestr("w.npy", _npy_bytes("<f4", (2,)))
                    archive.writestr("bad.npy", _npy_bytes(descr, shape))
                with self.assertRaisesRegex(ValueError, "invalid shape"):
                    count_parameters_in_npz_file(weights)
        header = b"{'descr': [('x', '<f8')], 'fortran_order': False, 'shape': (-1,), }"
        padding = 64 - ((10 + len(header) + 1) % 64)
        header = header + b" " * padding + b"\n"
        structured = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f4", (2,)))
                archive.writestr("records.npy", structured)
            with self.assertRaisesRegex(ValueError, "invalid shape"):
                count_parameters_in_npz_file(weights)

    def test_count_parameters_in_npz_counts_complex_and_dedupes_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<c16", (3,)))
                archive.writestr("w.npy", _npy_bytes("<c16", (3,)))
                archive.writestr("b.npy", _npy_bytes("<f4", (2,)))
            # 3 complex elements store 6 real parameters; the
            # duplicate entry name must not count twice.
            self.assertEqual(count_parameters_in_npz_file(weights), 8)

    def test_count_parameters_in_npz_accepts_uppercase_entry_suffix(self):
        # Entry suffixes vary by writer (30 Nov 2026 cycle):
        # an uppercase .NPY entry is still a stored array.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("W.NPY", _npy_bytes("<f8", (3,)))
            self.assertEqual(count_parameters_in_npz_file(weights), 3)

    def test_count_parameters_in_paths_counts_each_file_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.json"
            weights.write_text(json.dumps({"w": [1, 2, 3]}), encoding="utf-8")
            result = count_parameters_in_paths([weights, weights, Path(tmp) / "." / "weights.json"])
        self.assertEqual(result["current_parameters"], 3)
        self.assertEqual(len(result["per_file"]), 1)

    def test_count_parameters_in_paths_counts_hardlinked_file_once(self):
        # A hard link names the same stored weights file
        # under a second path: counting both spellings
        # would double the verified total.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.json"
            weights.write_text(json.dumps({"w": [1, 2, 3]}), encoding="utf-8")
            linked = Path(tmp) / "linked.json"
            os.link(weights, linked)
            result = count_parameters_in_paths([weights, linked])
        self.assertEqual(result["current_parameters"], 3)
        self.assertEqual(len(result["per_file"]), 1)

    def test_count_parameters_in_npz_rejects_duplicate_header_keys(self):
        # A header dict repeating a key keeps only the
        # last value under a plain decode, so a shape
        # stated twice must fail instead of counting the
        # surviving value silently.
        header = (
            b"{'descr': '<f8', 'fortran_order': False, "
            b"'shape': (2,), 'shape': (5,), }"
        )
        padding = 64 - ((10 + len(header) + 1) % 64)
        header = header + b" " * padding + b"\n"
        payload = b"\x00" * (5 * 8)
        entry = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + payload
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", entry)
            with self.assertRaisesRegex(ValueError, "invalid .npy header"):
                count_parameters_in_npz_file(weights)

    def test_count_parameters_in_npz_reads_version3_utf8_header(self):
        # Version 3.0 headers are UTF-8 text, unlike the
        # latin1 headers of versions 1.0 and 2.0: a
        # datetime unit written with a micro sign must
        # decode as that unit instead of failing as a
        # corrupt header beside the numeric entry.
        header = (
            "{'descr': '<M8[μs]', 'fortran_order': False, "
            "'shape': (3,), }"
        ).encode("utf-8")
        padding = 64 - ((12 + len(header) + 1) % 64)
        header = header + b" " * padding + b"\n"
        entry = (
            b"\x93NUMPY\x03\x00"
            + struct.pack("<I", len(header))
            + header
            + b"\x00" * (3 * 8)
        )
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f4", (2,)))
                archive.writestr("t.npy", entry)
            result = count_parameters_in_npz_file(weights)
        self.assertEqual(result, 2)

    def test_count_parameters_in_paths_dedupes_missing_and_counts_npy(self):
        # A missing path listed twice is reported once, and
        # a standalone .npy weights file counts by its stored
        # numeric elements like an .npz entry.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npy"
            weights.write_bytes(_npy_bytes("<f4", (3, 2)))
            missing = Path(tmp) / "missing.json"
            result = count_parameters_in_paths([weights, missing, missing])
        self.assertEqual(result["current_parameters"], 6)
        self.assertEqual(result["missing"], [str(missing)])

    def test_count_catalog_parameters_sums_parameter_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"name": "a", "parameter_count": 100},
                            {"name": "b", "parameter_count": 250},
                            {"name": "c"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            result = count_catalog_parameters(catalog)
        self.assertEqual(result["catalog_parameters"], 350)
        self.assertEqual(result["models_counted"], 2)

    def test_count_catalog_parameters_names_models_missing_a_count(self):
        # A model without parameter_count must be named, not
        # silently dropped from the catalog total.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "a", "parameter_count": 100},
                            {"id": "b"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            result = count_catalog_parameters(catalog)
        self.assertEqual(result["catalog_parameters"], 100)
        self.assertEqual(result["models_missing_count"], ["b"])

    def test_count_catalog_parameters_names_unnamed_missing_entries(self):
        # Entries without a usable id still understate the
        # catalog total, so they are named "<unnamed>"
        # instead of vanishing from the report.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "a", "parameter_count": 100},
                            {"parameter_count_missing": True},
                            "not-a-model",
                        ]
                    }
                ),
                encoding="utf-8",
            )
            result = count_catalog_parameters(catalog)
        self.assertEqual(result["catalog_parameters"], 100)
        self.assertEqual(result["models_missing_count"], ["<unnamed>", "<unnamed>"])

    def test_count_catalog_parameters_names_non_string_missing_ids(self):
        # A non-string id still names one model, so a
        # missing-count entry carrying one is named by
        # its repr instead of hiding behind "<unnamed>".
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "a", "parameter_count": 100},
                            {"id": 7},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            result = count_catalog_parameters(catalog)
        self.assertEqual(result["models_missing_count"], ["7"])

    def test_count_catalog_parameters_names_missing_counts_folded(self):
        # A missing-count entry is named by the folded
        # id, as the duplicate check names it, so one
        # model keeps one spelling across reports.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "a", "parameter_count": 100},
                            {"id": "Web  Search"},
                            {"id": "  Support "},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            result = count_catalog_parameters(catalog)
        self.assertEqual(result["models_missing_count"], ["web search", "support"])

    def test_count_catalog_parameters_rejects_new_compatibility_and_lookalike_ids(self):
        # A catalog model id carrying a Roman numeral,
        # superscript or subscript, ordinal indicator,
        # ligature, letterlike symbol, squared letter,
        # small capital, IPA extension, spacing modifier
        # or Latin Extended letter reads as the plain
        # spelling in listings yet compares as a different
        # id, so each impersonates the clean id and
        # double-counts its parameters, as a fullwidth
        # letter does.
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
            with tempfile.TemporaryDirectory() as tmp:
                catalog = Path(tmp) / "models.json"
                catalog.write_text(
                    json.dumps(
                        {"models": [{"id": "m" + bad_char, "parameter_count": 3}]}
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, family):
                    count_catalog_parameters(catalog)

    def test_count_catalog_parameters_rejects_dot_slash_whitespace_and_decomposed_ids(self):
        # A dot-shaped or slash-shaped character reads as
        # the separator in listings yet compares as a
        # different id, a non-plain-space whitespace
        # character renders as a plain space, and a
        # decomposed spelling renders as the composed
        # spelling, so each impersonates the clean id
        # and double-counts its parameters, as a
        # lookalike letter does. Plain spaces stay
        # valid: multi-word ids use them.
        for bad_id, family in (
            ("gravion\u2024chat", "dot"),
            ("gravion\uff0fchat", "slash"),
            ("gravion\u00a0chat", "whitespace"),
            ("cafe\u0301", "decomposed"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                catalog = Path(tmp) / "models.json"
                catalog.write_text(
                    json.dumps(
                        {"models": [{"id": bad_id, "parameter_count": 3}]}
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, family):
                    count_catalog_parameters(catalog)

    def test_count_catalog_parameters_rejects_dash_impostor_ids(self):
        # A dash-shaped character reads as the hyphen
        # separator in listings yet compares as a
        # different id, so it impersonates the clean id
        # and double-counts its parameters, as a dot
        # impostor does. A plain hyphen-minus stays
        # valid: hyphenated ids use it.
        for bad_id in (
            "gravion\u2010chat",
            "gravion\u2013chat",
            "gravion\u2212chat",
            "gravion\uff0dchat",
            "gravion\u2043chat",
            "gravion\u2e3achat",
            "gravion\u2e3bchat",
        ):
            with tempfile.TemporaryDirectory() as tmp:
                catalog = Path(tmp) / "models.json"
                catalog.write_text(
                    json.dumps(
                        {"models": [{"id": bad_id, "parameter_count": 3}]}
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "dash"):
                    count_catalog_parameters(catalog)
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {"models": [{"id": "gravion-chat", "parameter_count": 3}]}
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                count_catalog_parameters(catalog)["catalog_parameters"], 3
            )

    def test_count_catalog_parameters_rejects_comma_dollar_percent_equals_at_and_backslash_impostor_ids(self):
        # A comma-, dollar-, percent-, equals-,
        # at-sign- or backslash-shaped character reads
        # as the list separator, currency marker,
        # format marker, assignment separator, mention
        # marker or path separator in listings yet
        # compares as a different id, so it impersonates
        # the clean id and double-counts its parameters,
        # as a grave impostor does. A plain comma,
        # dollar sign, percent sign, equals sign,
        # commercial at or backslash stays valid:
        # punctuated ids use them.
        for bad_id, family in (
            ("gravion\uff0cchat", "comma"),
            ("gravion\u3001chat", "comma"),
            ("gravion\u060cchat", "comma"),
            ("gravion\uff64chat", "comma"),
            ("gravion\u2e32chat", "comma"),
            ("gravion\u2e34chat", "comma"),
            ("gravion\uff04chat", "dollar"),
            ("gravion\uff05chat", "percent"),
            ("gravion\u066achat", "percent"),
            ("gravion\u2030chat", "percent"),
            ("gravion\u2031chat", "percent"),
            ("gravion\uff1dchat", "equals"),
            ("gravion\u2248chat", "equals"),
            ("gravion\u2261chat", "equals"),
            ("gravion\u2550chat", "equals"),
            ("gravion\u2a75chat", "equals"),
            ("gravion\uff20chat", "at-sign"),
            ("gravion\uff3cchat", "backslash"),
            ("gravion\u2216chat", "backslash"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                catalog = Path(tmp) / "models.json"
                catalog.write_text(
                    json.dumps(
                        {"models": [{"id": bad_id, "parameter_count": 3}]}
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, family):
                    count_catalog_parameters(catalog)
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "gravion,chat", "parameter_count": 3},
                            {"id": "gravion$chat", "parameter_count": 5},
                            {"id": "gravion%chat", "parameter_count": 7},
                            {"id": "gravion=chat", "parameter_count": 11},
                            {"id": "gravion@chat", "parameter_count": 13},
                            {"id": "gravion\\chat", "parameter_count": 17},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                count_catalog_parameters(catalog)["catalog_parameters"], 56
            )

    def test_count_catalog_parameters_rejects_colon_and_semicolon_impostor_ids(self):
        # A colon- or semicolon-shaped character
        # reads as the port or parameter separator
        # in listings yet compares as a different
        # id, so it impersonates the clean id and
        # double-counts its parameters, as a comma
        # impostor does; the weights archive entry
        # names already rejected both families, but
        # the catalog ids carried neither. A plain
        # colon or semicolon stays valid:
        # punctuated ids use them.
        for bad_id, family in (
            ("gravion\uff1achat", "colon"),
            ("gravion\u2236chat", "colon"),
            ("gravion\u0589chat", "colon"),
            ("gravion\ufe13chat", "colon"),
            ("gravion\uff1bchat", "semicolon"),
            ("gravion\u061bchat", "semicolon"),
            ("gravion\u1364chat", "semicolon"),
            ("gravion\u204fchat", "semicolon"),
            ("gravion\u236echat", "semicolon"),
            ("gravion\u2e35chat", "semicolon"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                catalog = Path(tmp) / "models.json"
                catalog.write_text(
                    json.dumps(
                        {"models": [{"id": bad_id, "parameter_count": 3}]}
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, family):
                    count_catalog_parameters(catalog)
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "gravion:chat", "parameter_count": 3},
                            {"id": "gravion;chat", "parameter_count": 5},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                count_catalog_parameters(catalog)["catalog_parameters"], 8
            )

    def test_count_catalog_parameters_rejects_underscore_quote_and_asterisk_ids(self):
        # A non-ASCII underscore, typographic quote
        # or asterisk-shaped symbol reads as the
        # separator, quote or wildcard character in
        # listings yet compares as a different id, so it
        # impersonates the clean id and double-counts its
        # parameters, as a dash impostor does. The
        # modifier-letter apostrophes fail with the quote
        # reason, not the spacing-modifier one. A plain
        # ASCII underscore or apostrophe stays valid:
        # underscored ids use them.
        for bad_id, family in (
            ("gravion\uff3fchat", "underscore"),
            ("gravion\u203fchat", "underscore"),
            ("gravion\u2040chat", "underscore"),
            ("gravion\ufe4fchat", "underscore"),
            ("gravion\u2017chat", "underscore"),
            ("gravion\u2019chat", "quote"),
            ("gravion\u201cchat", "quote"),
            ("gravion\u02b9chat", "quote"),
            ("gravion\u02bachat", "quote"),
            ("gravion\u02bbchat", "quote"),
            ("gravion\u02bcchat", "quote"),
            ("gravion\u201achat", "quote"),
            ("gravion\u201echat", "quote"),
            ("gravion\uff02chat", "quote"),
            ("gravion\uff07chat", "quote"),
            ("gravion\u2032chat", "quote"),
            ("gravion\u00abchat", "quote"),
            ("gravion\u00bbchat", "quote"),
            ("gravion\u05f3chat", "quote"),
            ("gravion\u05f4chat", "quote"),
            ("gravion\u201bchat", "quote"),
            ("gravion\u201fchat", "quote"),
            ("gravion\u275bchat", "quote"),
            ("gravion\u275cchat", "quote"),
            ("gravion\u275dchat", "quote"),
            ("gravion\u275echat", "quote"),
            ("gravion\u275fchat", "quote"),
            ("gravion\u2760chat", "quote"),
            ("gravion\u2e42chat", "quote"),
            ("gravion\u301dchat", "quote"),
            ("gravion\u301echat", "quote"),
            ("gravion\u301fchat", "quote"),
            ("gravion\u204echat", "asterisk"),
            ("gravion\u2217chat", "asterisk"),
            ("gravion\u2731chat", "asterisk"),
            ("gravion\uff0achat", "asterisk"),
            ("gravion\uff08chat", "parenthesis"),
            ("gravion\uff09chat", "parenthesis"),
            ("gravion\uff5fchat", "parenthesis"),
            ("gravion\uff60chat", "parenthesis"),
            ("gravion\u2768chat", "parenthesis"),
            ("gravion\u2769chat", "parenthesis"),
            ("gravion\u27eechat", "parenthesis"),
            ("gravion\u27efchat", "parenthesis"),
            ("gravion\u2985chat", "parenthesis"),
            ("gravion\u2986chat", "parenthesis"),
            ("gravion\u2e28chat", "parenthesis"),
            ("gravion\u2e29chat", "parenthesis"),
            ("gravion\uff3bchat", "bracket"),
            ("gravion\uff3dchat", "bracket"),
            ("gravion\u3010chat", "bracket"),
            ("gravion\u3011chat", "bracket"),
            ("gravion\u3014chat", "bracket"),
            ("gravion\u3015chat", "bracket"),
            ("gravion\u3016chat", "bracket"),
            ("gravion\u3017chat", "bracket"),
            ("gravion\u301achat", "bracket"),
            ("gravion\u301bchat", "bracket"),
            ("gravion\u27e6chat", "bracket"),
            ("gravion\u27e7chat", "bracket"),
            ("gravion\u298bchat", "bracket"),
            ("gravion\u298cchat", "bracket"),
            ("gravion\u2772chat", "bracket"),
            ("gravion\u2773chat", "bracket"),
            ("gravion\u2e26chat", "bracket"),
            ("gravion\u2e27chat", "bracket"),
            ("gravion\uff5bchat", "brace"),
            ("gravion\uff5dchat", "brace"),
            ("gravion\u2983chat", "brace"),
            ("gravion\u2984chat", "brace"),
            ("gravion\u2774chat", "brace"),
            ("gravion\u2775chat", "brace"),
            ("gravion\u3008chat", "angle"),
            ("gravion\u3009chat", "angle"),
            ("gravion\u300achat", "angle"),
            ("gravion\u300bchat", "angle"),
            ("gravion\u27e8chat", "angle"),
            ("gravion\u27e9chat", "angle"),
            ("gravion\u29fcchat", "angle"),
            ("gravion\u29fdchat", "angle"),
            ("gravion\u2039chat", "angle"),
            ("gravion\u203achat", "angle"),
            ("gravion\u02c2chat", "angle"),
            ("gravion\u02c3chat", "angle"),
            ("gravion\u276echat", "angle"),
            ("gravion\u276fchat", "angle"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                catalog = Path(tmp) / "models.json"
                catalog.write_text(
                    json.dumps(
                        {"models": [{"id": bad_id, "parameter_count": 3}]}
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, family):
                    count_catalog_parameters(catalog)
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {"models": [{"id": "gravion_chat", "parameter_count": 3}]}
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                count_catalog_parameters(catalog)["catalog_parameters"], 3
            )

    def test_count_catalog_parameters_rejects_pipe_tilde_caret_hash_ampersand_question_exclamation_plus_cross_division_grave_ids(self):
        # A pipe-, tilde-, caret-, hash-, ampersand-,
        # question-, exclamation-, plus-, cross-,
        # division- or grave-shaped character reads as
        # the separator or marker in listings yet
        # compares as a different id, so it impersonates
        # the clean id and double-counts its parameters,
        # as a dash impostor does. The dental click and
        # modifier-letter vertical lines fail with the
        # pipe reason, not the Latin Extended-B or
        # spacing-modifier one, and the turned ampersand
        # with the ampersand reason, not the
        # letterlike-symbol one. A plain ASCII pipe stays
        # valid: piped ids use it.
        for bad_id, family in (
            ("gravion\uff5cchat", "pipe"),
            ("gravion\u2223chat", "pipe"),
            ("gravion\u2016chat", "pipe"),
            ("gravion\u2758chat", "pipe"),
            ("gravion\u23b8chat", "pipe"),
            ("gravion\u01c0chat", "pipe"),
            ("gravion\u02c8chat", "pipe"),
            ("gravion\u02ccchat", "pipe"),
            ("gravion\uff5echat", "tilde"),
            ("gravion\u223cchat", "tilde"),
            ("gravion\u223dchat", "tilde"),
            ("gravion\ufe4bchat", "tilde"),
            ("gravion\u0303chat", "tilde"),
            ("gravion\uff3echat", "caret"),
            ("gravion\u2038chat", "caret"),
            ("gravion\u2303chat", "caret"),
            ("gravion\uff03chat", "hash"),
            ("gravion\u266fchat", "hash"),
            ("gravion\u2317chat", "hash"),
            ("gravion\uff06chat", "ampersand"),
            ("gravion\u204achat", "ampersand"),
            ("gravion\u214bchat", "ampersand"),
            ("gravion\uff1fchat", "question"),
            ("gravion\u00bfchat", "question"),
            ("gravion\u2047chat", "question"),
            ("gravion\u2048chat", "question"),
            ("gravion\u203dchat", "question"),
            ("gravion\uff01chat", "exclamation"),
            ("gravion\u00a1chat", "exclamation"),
            ("gravion\u203cchat", "exclamation"),
            ("gravion\u2049chat", "exclamation"),
            ("gravion\uff0bchat", "plus"),
            ("gravion\u229echat", "plus"),
            ("gravion\u2795chat", "plus"),
            ("gravion\u271achat", "plus"),
            ("gravion\u271bchat", "plus"),
            ("gravion\u00d7chat", "cross"),
            ("gravion\u2715chat", "cross"),
            ("gravion\u2716chat", "cross"),
            ("gravion\u2717chat", "cross"),
            ("gravion\u2718chat", "cross"),
            ("gravion\u2a2fchat", "cross"),
            ("gravion\u271cchat", "cross"),
            ("gravion\u2629chat", "cross"),
            ("gravion\u00f7chat", "division"),
            ("gravion\u27ccchat", "division"),
            ("gravion\uff40chat", "grave"),
            ("gravion\u2035chat", "grave"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                catalog = Path(tmp) / "models.json"
                catalog.write_text(
                    json.dumps(
                        {"models": [{"id": bad_id, "parameter_count": 3}]}
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, family):
                    count_catalog_parameters(catalog)
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {"models": [{"id": "gravion|chat", "parameter_count": 3}]}
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                count_catalog_parameters(catalog)["catalog_parameters"], 3
            )

    def test_preference_pairs_skip_identical_outputs_and_gate_rejects_nan(self):
        # A pair whose rejected and corrected outputs match
        # teaches nothing, and a NaN score must fail loudly
        # instead of reading as "did not improve".
        mistakes = [
            {"prompt": "p1", "rejected": "same", "corrected": "same", "route": "chat"},
            {"prompt": "p2", "rejected": "wrong", "corrected": "right", "route": "chat"},
        ]
        self.assertEqual(len(build_preference_pairs(mistakes)), 1)
        self.assertEqual(summarize_mistakes(mistakes)["preference_pair_count"], 1)
        cosmetic = [
            {"prompt": "p3", "rejected": "Right Answer", "corrected": "right  answer", "route": "chat"},
        ]
        self.assertEqual(build_preference_pairs(cosmetic), [])
        with self.assertRaises(ValueError):
            experiment_gate(float("nan"), 0.9, True)

    def test_average_margin_ignores_non_finite_scores(self):
        # A NaN margin must not poison the average (and every
        # priority derived from it) into NaN.
        mistakes = [
            {"prompt": "p1", "rejected": "a", "corrected": "b", "route": "chat",
             "score_before": float("nan"), "score_after": 0.9},
            {"prompt": "p2", "rejected": "a", "corrected": "b", "route": "chat",
             "score_before": 0.2, "score_after": 0.6},
        ]
        self.assertEqual(summarize_mistakes(mistakes)["average_margin"], 0.4)

    def test_summary_ignores_invalid_scores_like_non_finite(self):
        # Scores are accuracies: an out-of-range, boolean,
        # string or missing-value score from a direct caller
        # is not an accuracy, so it must not poison the
        # margin or route accuracy (or crash the summary).
        mistakes = [
            {"prompt": "p1", "rejected": "a", "corrected": "b", "route": "chat",
             "score_before": 0.2, "score_after": 0.6},
            {"prompt": "p2", "rejected": "a", "corrected": "b", "route": "chat",
             "score_before": 0.0, "score_after": 1.5},
            {"prompt": "p3", "rejected": "a", "corrected": "b", "route": "chat",
             "score_before": False, "score_after": True},
            {"prompt": "p4", "rejected": "a", "corrected": "b", "route": "chat",
             "score_before": "0.2", "score_after": "0.6"},
            {"prompt": "p5", "rejected": "a", "corrected": "b", "route": "chat",
             "score_before": None, "score_after": None},
        ]
        summary = summarize_mistakes(mistakes)
        self.assertEqual(summary["average_margin"], 0.4)
        self.assertEqual(summary["route_accuracy"], {"chat": 0.6})

    def test_count_catalog_parameters_rejects_duplicate_model_id(self):
        # The same model listed twice would double-count its
        # parameters; the catalog total must refuse it.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "gravion-core", "parameter_count": 100},
                            {"id": "gravion-core", "parameter_count": 100},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                count_catalog_parameters(catalog)

    def test_count_catalog_parameters_rejects_duplicate_id_without_count(self):
        # The same id listed once with a count and once
        # without is still one model listed twice; the
        # duplicate must not hide behind the
        # missing-count report.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "gravion-core", "parameter_count": 100},
                            {"id": " Gravion-Core "},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "twice"):
                count_catalog_parameters(catalog)

    def test_count_catalog_parameters_rejects_cyrillic_lookalike_model_id(self):
        # A Cyrillic lookalike letter reads as the
        # Latin letter or digit it resembles in
        # listings yet compares as a different id,
        # so it impersonates the clean id and
        # double-counts its parameters behind a
        # clean-looking catalog, as an invisible
        # character does.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "gravion-core", "parameter_count": 100},
                            {"id": "gr\u0430vion-core", "parameter_count": 100},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Cyrillic lookalike"):
                count_catalog_parameters(catalog)

    def test_count_catalog_parameters_rejects_greek_lookalike_model_id(self):
        # A Greek lookalike letter reads as the
        # Latin letter it resembles in listings yet
        # compares as a different id, so it
        # impersonates the clean id the same way.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "gravion-core", "parameter_count": 100},
                            {"id": "gr\u03b1vion-core", "parameter_count": 100},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Greek lookalike"):
                count_catalog_parameters(catalog)

    def test_count_catalog_parameters_rejects_fullwidth_model_id(self):
        # A fullwidth letter reads as the ASCII
        # letter in listings yet compares as a
        # different id, so it impersonates the clean
        # id and double-counts its parameters behind
        # a clean-looking catalog, as a lookalike
        # letter does.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "gravion-core", "parameter_count": 100},
                            {"id": "gr\uff41vion-core", "parameter_count": 100},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "fullwidth"):
                count_catalog_parameters(catalog)

    def test_count_catalog_parameters_rejects_compatibility_folding_model_id(self):
        # A halfwidth Katakana form, small form
        # variant, CJK radical, Kangxi radical,
        # enclosed letter or mathematical alphanumeric
        # reads as the plain spelling in listings yet
        # compares as a different id, so each
        # impersonates the clean id and double-counts
        # its parameters behind a clean-looking
        # catalog, as a fullwidth letter does.
        for bad_char, family in (
            ("\uff71", "halfwidth Katakana"),
            ("\ufe50", "small form variant"),
            ("\u2e80", "CJK radical supplement"),
            ("\u2f00", "Kangxi radical"),
            ("\u2460", "enclosed"),
            ("\U0001d400", "mathematical"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                catalog = Path(tmp) / "models.json"
                catalog.write_text(
                    json.dumps(
                        {
                            "models": [
                                {"id": "gravion-core", "parameter_count": 100},
                                {"id": "gr" + bad_char + "vion-core", "parameter_count": 100},
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, family):
                    count_catalog_parameters(catalog)

    def test_count_catalog_parameters_rejects_empty_catalog(self):
        # An empty catalog stores no model counts, so a
        # zero total would hide a broken catalog file.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(json.dumps({"models": []}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no models"):
                count_catalog_parameters(catalog)

    def test_count_parameters_rejects_empty_inputs(self):
        # No weights paths and a catalog with no counted
        # models both store no verified total, so a zero
        # result would hide the caller error.
        with self.assertRaisesRegex(ValueError, "At least one weights path"):
            count_parameters_in_paths([])
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps({"models": [{"id": "a"}, {"id": "b"}]}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "no counted models: a, b"):
                count_catalog_parameters(catalog)

    def test_count_catalog_parameters_rejects_zero_count_and_padded_duplicate(self):
        # A zero count presents a weightless entry as a
        # verified model, and padding must not disguise a
        # duplicated id.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps({"models": [{"id": "a", "parameter_count": 0}]}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "must be positive"):
                count_catalog_parameters(catalog)
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "a", "parameter_count": 10},
                            {"id": " a ", "parameter_count": 10},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "twice"):
                count_catalog_parameters(catalog)
            catalog.write_text(
                json.dumps({"models": [{"id": "  ", "parameter_count": 10}]}),
                encoding="utf-8",
            )
            result = count_catalog_parameters(catalog)
            self.assertEqual(result["models_missing_id"], ["<unnamed>"])

    def test_count_catalog_parameters_rejects_case_variant_duplicate(self):
        # Letter case must not disguise a duplicated id:
        # "Gravion-Core" beside "gravion-core" is one
        # model listed twice, not two models.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "gravion-core", "parameter_count": 10},
                            {"id": "Gravion-Core", "parameter_count": 10},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "twice"):
                count_catalog_parameters(catalog)

    def test_count_catalog_parameters_rejects_respaced_and_canonical_duplicate(self):
        # Ids fold the way intent names and case ids
        # fold: a whitespace run must not disguise a
        # duplicated id and double-count its
        # parameters, and a canonically equivalent
        # spelling is rejected at load before it can
        # disguise one.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "web search", "parameter_count": 10},
                            {"id": "web  search", "parameter_count": 10},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "twice"):
                count_catalog_parameters(catalog)
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "caf\u00e9-model", "parameter_count": 10},
                            {"id": "cafe\u0301-model", "parameter_count": 10},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "decomposed"):
                count_catalog_parameters(catalog)

    def test_count_catalog_parameters_rejects_invisible_id(self):
        # An invisible character makes one model id
        # read as another while folding to a
        # different key, so the same model could be
        # counted twice behind a clean-looking
        # listing: reject it instead of folding it
        # away silently.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "gravion-ai", "parameter_count": 10},
                            {"id": "gravion\u200b-ai", "parameter_count": 10},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "invisible"):
                count_catalog_parameters(catalog)

    def test_count_catalog_parameters_rejects_blank_rendering_id(self):
        # A blank-rendering character shows as
        # nothing in listings yet folds to a
        # different key, so it impersonates the
        # clean id and the same model could be
        # counted twice behind a clean-looking
        # listing, as an invisible character does.
        for bad_id in ("gravion\ufe0f-ai", "gravion\u3164-ai", "gravion\u180f-ai"):
            with tempfile.TemporaryDirectory() as tmp:
                catalog = Path(tmp) / "models.json"
                catalog.write_text(
                    json.dumps(
                        {
                            "models": [
                                {"id": "gravion-ai", "parameter_count": 10},
                                {"id": bad_id, "parameter_count": 10},
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "blank-rendering"):
                    count_catalog_parameters(catalog)

    def test_json_weights_and_catalog_reject_duplicate_keys(self):
        # A repeated JSON key keeps only its last value
        # under a plain decode, so earlier leaves would
        # vanish from the count silently: both loaders
        # fail loudly instead.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.json"
            weights.write_text(
                '{"a": [1, 2, 3], "a": [4]}', encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "repeats key"):
                count_parameters_in_json_file(weights)
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                '{"models": [{"id": "m", "parameter_count": 5,'
                ' "parameter_count": 9}]}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "repeats key"):
                count_catalog_parameters(catalog)

    def test_experiment_gate_rejects_scores_outside_accuracy_range(self):
        # Scores are accuracies: a value outside 0..1
        # is not an accuracy, and accepting it would
        # claim accuracy improved on an impossible
        # number.
        with self.assertRaisesRegex(ValueError, "baseline_score must be between 0 and 1"):
            experiment_gate(-0.1, 0.9, True)
        with self.assertRaisesRegex(ValueError, "candidate_score must be between 0 and 1"):
            experiment_gate(0.5, 1.5, True)
        self.assertTrue(experiment_gate(0.0, 1.0, True)["accepted"])
        self.assertTrue(experiment_gate(1.0, 1.0, True)["accepted"])

    def test_experiment_gate_rejects_min_gain_above_one(self):
        # Accuracy gains cannot exceed 1, so a minimum
        # gain above 1 is a caller error, not an
        # accuracy rejection (30 Nov 2026 cycle).
        with self.assertRaisesRegex(ValueError, "min_gain must not exceed 1"):
            experiment_gate(0.5, 1.0, True, min_gain=1.5)
        self.assertTrue(experiment_gate(0.0, 1.0, True, min_gain=1.0)["accepted"])

    def test_experiment_gate_decides_on_raw_delta(self):
        # A gain of 0.00004 rounds to 0.0 for reporting
        # but is below a 0.0001 minimum gain, so the
        # gate must reject it instead of accepting the
        # rounded hold.
        result = experiment_gate(0.9, 0.90004, True, min_gain=0.0001)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["delta"], 0.0)

    def test_experiment_gate_reason_uses_raw_delta(self):
        # A gain of 0.00004 rounds to 0.0 for reporting
        # but is still an improvement, so the reason
        # must say improved, not held.
        result = experiment_gate(0.9, 0.90004, True)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["delta"], 0.0)
        self.assertIn("improved", result["reason"])

    def test_dialogue_cross_check_decides_on_raw_spread(self):
        # The disagreement threshold is a raw spread of
        # 0.5: a spread just under it stays unflagged
        # while a spread at it flags.
        from gravion_trainner.evaluator import EvalCase

        phrases = [f"phrase{i}" for i in range(200)]
        full = " ".join(phrases)
        near = " ".join(phrases[:101])  # 0.505, spread 0.495
        half = " ".join(phrases[:100])  # 0.5, spread 0.5
        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=phrases)]
        report = dialogue_cross_check(
            cases, {"a": lambda _p: full, "b": lambda _p: near}
        )
        self.assertEqual(report["disagreements"], [])
        report = dialogue_cross_check(
            cases, {"a": lambda _p: full, "b": lambda _p: half}
        )
        self.assertEqual(report["disagreements"], ["c1"])

    def test_responder_and_catalog_reject_enclosed_cjk_squared_latin_and_vertical_forms(self):
        # An enclosed CJK form, squared Latin
        # abbreviation or vertical presentation form
        # keys scores or catalog totals under a
        # spelling nobody can match to the stated one:
        # responder names and catalog model ids reject
        # each, the vertical colon still fails as a
        # colon, and plain ASCII names stay valid.
        case = EvalCase("c1", "hi", ["hi"], "chat")
        for bad_char, family in (
            ("\u3251", "enclosed CJK"),
            ("\u3371", "squared Latin abbreviation"),
            ("\ufe10", "vertical presentation form"),
            ("\ufe13", "colon"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                dialogue_cross_check(
                    [case],
                    {"resp" + bad_char + "one": lambda prompt: "hi", "other": lambda prompt: "hi"},
                )
            with tempfile.TemporaryDirectory() as tmp:
                catalog = Path(tmp) / "models.json"
                catalog.write_text(
                    json.dumps(
                        {"models": [{"id": "chat" + bad_char + "support", "parameter_count": 10}]}
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, family):
                    count_catalog_parameters(catalog)

    def test_responder_and_catalog_reject_enclosed_supplement_segmented_cjk_vertical_and_ellipsis(self):
        # An enclosed supplement digit, segmented
        # digit, CJK vertical form or ellipsis keys
        # scores or catalog totals under a spelling
        # nobody can match to the stated one:
        # responder names and catalog model ids
        # reject each, the wavy low line still
        # fails as an underscore, and plain ASCII
        # names stay valid.
        case = EvalCase("c1", "hi", ["hi"], "chat")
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
            with self.assertRaisesRegex(ValueError, family):
                dialogue_cross_check(
                    [case],
                    {"resp" + bad_char + "one": lambda prompt: "hi", "other": lambda prompt: "hi"},
                )
            with tempfile.TemporaryDirectory() as tmp:
                catalog = Path(tmp) / "models.json"
                catalog.write_text(
                    json.dumps(
                        {"models": [{"id": "chat" + bad_char + "support", "parameter_count": 10}]}
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, family):
                    count_catalog_parameters(catalog)

    def test_responder_and_catalog_reject_fullwidth_angle_equals_rupee(self):
        # A fullwidth angle bracket, a
        # double-colon-equal or three
        # consecutive equals sign, or the
        # rupee sign folds to the plain ASCII
        # spelling yet keys scores or catalog
        # totals under a spelling nobody can
        # match to the stated one: responder
        # names and catalog model ids reject
        # each, and plain ASCII names stay
        # valid.
        case = EvalCase("c1", "hi", ["hi"], "chat")
        for bad_char, family in (
            ("\uff1c", "angle"),
            ("\uff1e", "angle"),
            ("\u2a74", "equals"),
            ("\u2a76", "equals"),
            ("\u20a8", "currency"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                dialogue_cross_check(
                    [case],
                    {"resp" + bad_char + "one": lambda prompt: "hi", "other": lambda prompt: "hi"},
                )
            with tempfile.TemporaryDirectory() as tmp:
                catalog = Path(tmp) / "models.json"
                catalog.write_text(
                    json.dumps(
                        {"models": [{"id": "chat" + bad_char + "support", "parameter_count": 10}]}
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, family):
                    count_catalog_parameters(catalog)

    def test_responder_and_catalog_reject_enclosing_digit_and_symbol_markers(self):
        # A combining enclosing mark, a
        # non-ASCII decimal digit or a bullet,
        # star, check, arrow, geometric, heart
        # or fullwidth currency marker keys
        # scores or catalog totals under a
        # spelling nobody can match to the
        # stated one: responder names and
        # catalog model ids reject each, and
        # plain ASCII names stay valid.
        case = EvalCase("c1", "hi", ["hi"], "chat")
        for bad_char, family in (
            ("\u20e3", "enclosing mark"),
            ("\u0660", "non-ASCII digit"),
            ("\u0966", "non-ASCII digit"),
            ("\u00b7", "bullet"),
            ("\u2022", "bullet"),
            ("\u2605", "star"),
            ("\u2713", "check"),
            ("\u2190", "arrow"),
            ("\u25a0", "geometric"),
            ("\u2764", "heart"),
            ("\uffe0", "currency"),
            ("\uffe5", "currency"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                dialogue_cross_check(
                    [case],
                    {"resp" + bad_char + "one": lambda prompt: "hi", "other": lambda prompt: "hi"},
                )
            with tempfile.TemporaryDirectory() as tmp:
                catalog = Path(tmp) / "models.json"
                catalog.write_text(
                    json.dumps(
                        {"models": [{"id": "chat" + bad_char + "support", "parameter_count": 10}]}
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, family):
                    count_catalog_parameters(catalog)

    def test_responder_and_catalog_reject_negative_enclosed_fraction_and_presentation_forms(self):
        # A dingbat circled digit, negative circled
        # or squared letter, squared word, regional
        # indicator, fraction or presentation form
        # keys scores or catalog totals under a
        # spelling nobody can match to the stated
        # one: responder names and catalog model
        # ids reject each, the byte order mark
        # still fails as invisible, and plain ASCII
        # names stay valid.
        case = EvalCase("c1", "hi", ["hi"], "chat")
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
            with self.assertRaisesRegex(ValueError, family):
                dialogue_cross_check(
                    [case],
                    {"resp" + bad_char + "one": lambda prompt: "hi", "other": lambda prompt: "hi"},
                )
            with tempfile.TemporaryDirectory() as tmp:
                catalog = Path(tmp) / "models.json"
                catalog.write_text(
                    json.dumps(
                        {"models": [{"id": "chat" + bad_char + "support", "parameter_count": 10}]}
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, family):
                    count_catalog_parameters(catalog)

    def test_dialogue_cross_check_rejects_new_compatibility_and_lookalike_responder_names(self):
        # A responder name carrying a Roman numeral,
        # superscript or subscript, ordinal indicator,
        # ligature, letterlike symbol, squared letter,
        # small capital, IPA extension, spacing modifier
        # or Latin Extended letter reads as the plain
        # spelling in the report yet keys scores
        # separately, so it reports one responder as two
        # the same way a fullwidth letter does.
        from gravion_trainner.evaluator import EvalCase

        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=["hi"])]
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
            with self.assertRaisesRegex(ValueError, family):
                dialogue_cross_check(
                    cases,
                    {
                        "a": lambda _p: "hi",
                        "r" + bad_char + "s": lambda _p: "hi",
                    },
                )

    def test_dialogue_cross_check_rejects_colon_semicolon_and_comma_impostor_responder_names(self):
        # A responder name carrying a colon-, semicolon-
        # or comma-shaped character reads as the plain
        # spelling in the report yet keys scores
        # separately, so it reports one responder as two
        # the same way a fullwidth letter does. The
        # endpoint validators already rejected all three
        # families, but the responder names carried no
        # colon, semicolon or comma check at all, while a
        # name carrying a plain colon, semicolon or comma
        # still cross-checks.
        from gravion_trainner.evaluator import EvalCase

        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=["hi"])]
        for bad_char, family in (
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
            ("\uff0c", "comma impersonator"),
            ("\u3001", "comma impersonator"),
            ("\u060c", "comma impersonator"),
            ("\uff64", "comma impersonator"),
            ("\u2e32", "comma impersonator"),
            ("\u2e34", "comma impersonator"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                dialogue_cross_check(
                    cases,
                    {
                        "a": lambda _p: "hi",
                        "r" + bad_char + "s": lambda _p: "hi",
                    },
                )
        for plain_name in ("r:s", "r;s", "r,s"):
            report = dialogue_cross_check(
                cases, {"a": lambda _p: "hi", plain_name: lambda _p: "hi"}
            )
            self.assertEqual(report["disagreements"], [])

    def test_dialogue_cross_check_rejects_dollar_percent_equals_at_and_backslash_impostor_responder_names(self):
        # A responder name carrying a dollar-, percent-,
        # equals-, at-sign- or backslash-shaped character
        # reads as the plain spelling in the report yet
        # keys scores separately, so it reports one
        # responder as two the same way a fullwidth
        # letter does. The project identities already
        # rejected the percent and equals families, but
        # the responder names carried no dollar, percent,
        # equals, at-sign or backslash check at all, while
        # a name carrying a plain dollar sign, percent
        # sign, equals sign, commercial at or backslash
        # still cross-checks.
        from gravion_trainner.evaluator import EvalCase

        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=["hi"])]
        for bad_char, family in (
            ("\uff04", "dollar impersonator"),
            ("\uff05", "percent impersonator"),
            ("\u066a", "percent impersonator"),
            ("\u2030", "percent impersonator"),
            ("\u2031", "percent impersonator"),
            ("\uff1d", "equals impersonator"),
            ("\u2248", "equals impersonator"),
            ("\u2261", "equals impersonator"),
            ("\u2550", "equals impersonator"),
            ("\uff20", "at-sign impersonator"),
            ("\uff3c", "backslash impersonator"),
            ("\u2216", "backslash impersonator"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                dialogue_cross_check(
                    cases,
                    {
                        "a": lambda _p: "hi",
                        "r" + bad_char + "s": lambda _p: "hi",
                    },
                )
        for plain_name in ("r$s", "r%s", "r=s", "r@s", "r\\s"):
            report = dialogue_cross_check(
                cases, {"a": lambda _p: "hi", plain_name: lambda _p: "hi"}
            )
            self.assertEqual(report["disagreements"], [])

    def test_dialogue_cross_check_uses_raw_coverage_not_rounded_score(self):
        # 19,999 of 20,000 phrases reports score 1.0
        # after four-place rounding, but raw coverage
        # is 0.99995: against 0.5 the raw spread is
        # 0.49995, under the disagreement threshold.
        from gravion_trainner.evaluator import EvalCase

        phrases = [chr(0x4E00 + i) for i in range(20_000)]
        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=phrases)]
        report = dialogue_cross_check(
            cases,
            {
                "a": lambda _p: "".join(phrases[:-1]),
                "b": lambda _p: "".join(phrases[:10_000]),
            },
        )
        self.assertEqual(report["results"][0]["scores"], {"a": 1.0, "b": 0.5})
        self.assertEqual(report["disagreements"], [])

    def test_dialogue_cross_check_flags_exact_half_spread(self):
        # 7 of 10 phrases against 2 of 10 is an exact
        # 0.5 spread, at the disagreement threshold:
        # float subtraction (0.7 - 0.2 = 0.4999...)
        # would leave it unflagged while reporting a
        # 0.5 spread.
        from gravion_trainner.evaluator import EvalCase

        phrases = [f"phrase{i}" for i in range(10)]
        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=phrases)]
        report = dialogue_cross_check(
            cases,
            {
                "a": lambda _p: " ".join(phrases[:7]),
                "b": lambda _p: " ".join(phrases[:2]),
            },
        )
        self.assertEqual(report["results"][0]["spread"], 0.5)
        self.assertTrue(report["results"][0]["disagreement"])
        self.assertEqual(report["disagreements"], ["c1"])

    def test_experiment_gate_accepts_decimal_and_fraction_scores(self):
        # Scores decoded with parse_float=Decimal or
        # built as Fractions are stored numbers, as the
        # parameter counter accepts those leaves.
        from decimal import Decimal
        from fractions import Fraction

        self.assertTrue(
            experiment_gate(Decimal("0.9"), Decimal("0.95"), True)["accepted"]
        )
        self.assertTrue(
            experiment_gate(Fraction(9, 10), Fraction(19, 20), True)["accepted"]
        )
        with self.assertRaises(ValueError):
            experiment_gate(Decimal("NaN"), Decimal("0.9"), True)

    def test_experiment_gate_decides_decimal_fraction_gain_exactly(self):
        # A Decimal or Fraction gain exactly at the
        # minimum meets it: subtracting the float
        # conversions (0.3 - 0.1 = 0.1999...) would
        # reject a gain the stored values state
        # exactly, while a gain just under the
        # minimum still rejects.
        from decimal import Decimal
        from fractions import Fraction

        result = experiment_gate(
            Decimal("0.1"), Decimal("0.3"), True, min_gain=Decimal("0.2")
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(result["delta"], 0.2)
        self.assertTrue(
            experiment_gate(
                Fraction(1, 10), Fraction(3, 10), True, min_gain=Fraction(1, 5)
            )["accepted"]
        )
        self.assertFalse(
            experiment_gate(
                Decimal("0.1"), Decimal("0.2999"), True, min_gain=Decimal("0.2")
            )["accepted"]
        )

    def test_experiment_gate_decides_float_gain_exactly(self):
        # A float gain exactly at the minimum meets
        # it: float scores state decimal accuracies,
        # so 0.3 - 0.1 is the stated 0.2 gain, not the
        # binary expansion sitting just under it.
        # Deciding on the binary values rejected these
        # gains while reporting their exact deltas,
        # and a gain just under the minimum still
        # rejects.
        for baseline, candidate, minimum in (
            (0.1, 0.3, 0.2),
            (0.2, 0.7, 0.5),
            (0.9, 1.0, 0.1),
        ):
            result = experiment_gate(
                baseline, candidate, True, min_gain=minimum
            )
            self.assertTrue(result["accepted"])
            self.assertEqual(result["delta"], minimum)
        self.assertFalse(
            experiment_gate(0.1, 0.2999, True, min_gain=0.2)["accepted"]
        )

    def test_experiment_gate_rejects_huge_scores_without_crashing(self):
        # float() on a huge int or Fraction raises
        # OverflowError: the gate must give its range
        # verdict as a ValueError instead of leaking
        # the conversion crash.
        from decimal import Decimal
        from fractions import Fraction

        with self.assertRaises(ValueError):
            experiment_gate(10**400, 0.9, True)
        with self.assertRaises(ValueError):
            experiment_gate(Fraction(10**400, 1), 0.9, True)
        with self.assertRaises(ValueError):
            experiment_gate(Decimal("1e999"), 0.9, True)
        with self.assertRaises(ValueError):
            experiment_gate(0.9, 0.95, True, min_gain=10**400)

    def test_numeric_validation_rejects_huge_values_without_crashing(self):
        # The same float() conversion crash hid in the
        # dedupe thresholds, the mistake summary and
        # the method ranking: each must give its
        # verdict instead, and Decimal or Fraction
        # values count as stored numbers there too.
        from decimal import Decimal
        from fractions import Fraction

        from gravion_trainner.evaluator import dedupe_cases

        case = EvalCase(case_id="c1", prompt="hi", expected_contains=["x"])
        with self.assertRaises(ValueError):
            dedupe_cases([case], near_threshold=10**400)
        with self.assertRaises(ValueError):
            dedupe_mistakes([], near_threshold=10**400)
        _, report = dedupe_cases([case], near_threshold=Decimal("0.9"))
        self.assertEqual(report["kept"], 1)
        summary = summarize_mistakes(
            [
                {
                    "prompt": "p",
                    "rejected": "r",
                    "corrected": "c",
                    "score_after": 10**400,
                }
            ]
        )
        self.assertEqual(summary["route_accuracy"], {})
        summary = summarize_mistakes(
            [
                {
                    "prompt": "p",
                    "rejected": "r",
                    "corrected": "c",
                    "score_after": Fraction(1, 2),
                }
            ]
        )
        self.assertEqual(summary["route_accuracy"], {"unknown": 0.5})
        with self.assertRaises(ValueError):
            propose_methods(
                {"total": 1, "weakest_route": "chat", "weakest_route_share": 10**400}
            )
        methods = propose_methods(
            {
                "total": 1,
                "weakest_route": "chat",
                "weakest_route_share": Decimal("0.5"),
                "average_margin": 10**400,
            }
        )
        self.assertEqual(methods[0]["method"], "seed_expansion")

    def test_near_duplicate_decisions_use_exact_thresholds(self):
        # A threshold just above 1/3 shares the float
        # nearest 1/3, so deciding on floats would
        # drop a pair whose exact similarity is 1/3:
        # the exact threshold is above it, and the
        # pair is not a near-duplicate.
        from fractions import Fraction

        from gravion_trainner.evaluator import dedupe_cases

        threshold = Fraction(33333333333333334, 10**17)
        cases = [
            EvalCase(case_id="c1", prompt="alpha", expected_contains=["beta"]),
            EvalCase(case_id="c2", prompt="alpha", expected_contains=["gamma"]),
        ]
        kept, report = dedupe_cases(cases, near_threshold=threshold)
        self.assertEqual(report["kept"], 2)
        self.assertEqual(len(kept), 2)
        mistakes = [
            {"prompt": "alpha beta", "rejected": "wrong one", "corrected": "gamma"},
            {"prompt": "alpha beta", "rejected": "wrong two", "corrected": "delta"},
        ]
        kept_mistakes, mistake_report = dedupe_mistakes(
            mistakes, near_threshold=threshold
        )
        self.assertEqual(mistake_report["kept"], 2)
        self.assertEqual(len(kept_mistakes), 2)
        # At exactly 1/3 the same pairs do meet the
        # threshold and dedupe as near-duplicates.
        _, report = dedupe_cases(cases, near_threshold=Fraction(1, 3))
        self.assertEqual(report["kept"], 1)
        _, mistake_report = dedupe_mistakes(
            mistakes, near_threshold=Fraction(1, 3)
        )
        self.assertEqual(mistake_report["kept"], 1)

    def test_dedupe_cases_zero_threshold_meets_measured_zero_similarity(self):
        # A zero threshold is met by a measured zero
        # similarity, as in the mistake dedupe: seeding
        # the best score at zero and requiring a strict
        # improvement kept every zero-overlap case the
        # threshold says to dedupe. Tokenless prompts
        # carry no token evidence, so their zero is the
        # absence of a comparison and they stay distinct.
        cases = [
            EvalCase(
                case_id="c1",
                prompt="alpha prompt",
                expected_contains=["xray"],
                intent="chat",
            ),
            EvalCase(
                case_id="c2",
                prompt="beta other",
                expected_contains=["yankee"],
                intent="chat",
            ),
            EvalCase(
                case_id="c3",
                prompt="gamma third",
                expected_contains=["zulu"],
                intent="support",
            ),
        ]
        kept, report = dedupe_cases(cases, near_threshold=0)
        self.assertEqual([case.case_id for case in kept], ["c1", "c3"])
        self.assertEqual(
            report["duplicates"],
            [
                {
                    "id": "c2",
                    "duplicate_of": "c1",
                    "kind": "near",
                    "similarity": 0.0,
                }
            ],
        )
        tokenless = [
            EvalCase(
                case_id="t1",
                prompt="???",
                expected_contains=["???"],
                intent="chat",
            ),
            EvalCase(
                case_id="t2",
                prompt="!!!",
                expected_contains=["!!!"],
                intent="chat",
            ),
        ]
        kept, report = dedupe_cases(tokenless, near_threshold=0)
        self.assertEqual(report["kept"], 2)
        self.assertEqual(len(kept), 2)

    def test_dedupe_mistakes_computes_kept_comparison_data_once(self):
        # Each kept record's folded route, tokens and
        # bigrams were recomputed for every later
        # candidate, so deduping the bundled mistake
        # log took seconds and the improve command,
        # which dedupes several times, took over a
        # minute. Kept comparison data is computed
        # once: tokenizing happens once per candidate
        # record, not once per compared pair, and the
        # verdicts stay the same.
        from unittest import mock

        from gravion_trainner import improvement

        records = [
            {
                "prompt": f"prompt number {index} about topic {index}",
                "rejected": f"rejected answer {index} entirely wrong",
                "corrected": f"corrected answer {index} fully right",
                "route": "chat",
            }
            for index in range(12)
        ]
        near = dict(records[0], prompt="prompt number 0 about topic 0 please")
        calls = []
        real_tokens = improvement._mistake_tokens

        def counting_tokens(record):
            calls.append(record)
            return real_tokens(record)

        with mock.patch.object(
            improvement, "_mistake_tokens", side_effect=counting_tokens
        ):
            kept, report = dedupe_mistakes(records + [near])
        self.assertEqual(len(kept), 12)
        self.assertEqual(report["duplicates"][0]["kind"], "near")
        self.assertEqual(len(calls), 13)

    def test_summarize_and_improve_dedupe_once(self):
        # The summary deduped once for its counts and
        # again inside the preference-pair count, and
        # the improve command deduped the same records
        # five times across its sections. One dedupe
        # now feeds every section, with the same
        # verdicts: a duplicate record still counts
        # once in the pairs and regression cases.
        from unittest import mock

        from gravion_trainner import improvement

        records = [dict(item) for item in MISTAKES] + [dict(MISTAKES[0])]
        calls = []
        real_dedupe = improvement.dedupe_mistakes

        def counting_dedupe(mistakes):
            calls.append(1)
            return real_dedupe(mistakes)

        with mock.patch.object(
            improvement, "dedupe_mistakes", side_effect=counting_dedupe
        ):
            summary = summarize_mistakes(records)
        self.assertEqual(len(calls), 1)
        self.assertEqual(summary["unique_total"], len(MISTAKES))
        self.assertEqual(summary["duplicates_removed"], 1)
        self.assertEqual(
            summary["preference_pair_count"],
            len(build_preference_pairs(records)),
        )
        calls.clear()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mistakes = root / "mistakes.jsonl"
            mistakes.write_text(
                "\n".join(json.dumps(item) for item in records),
                encoding="utf-8",
            )
            improve_out = root / "improve.json"
            with mock.patch.object(
                improvement, "dedupe_mistakes", side_effect=counting_dedupe
            ), mock.patch.object(
                cli, "dedupe_mistakes", side_effect=counting_dedupe
            ), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli.main(
                        [
                            "improve",
                            "--mistakes",
                            str(mistakes),
                            "--output",
                            str(improve_out),
                        ]
                    ),
                    0,
                )
            improve = json.loads(improve_out.read_text(encoding="utf-8"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(improve["dedup"]["kept"], len(MISTAKES))
        self.assertEqual(
            len(improve["preference_pairs"]), summary["preference_pair_count"]
        )
        self.assertEqual(
            len(improve["regression_cases"]),
            len(mistake_regression_cases(records)),
        )

    def test_dedupe_mistakes_keeps_records_rejecting_different_outputs(self):
        # Near-duplicate scoring read only the prompt
        # and correction, so two mistakes rejecting
        # different outputs for one prompt scored as
        # identical and the second preference pair was
        # lost. The rejected output is part of the
        # record: a substantially different one keeps
        # both records, while a near-identical one
        # still dedupes.
        base = {
            "prompt": "explain tls handshake steps",
            "rejected": "tls is a fruit salad recipe",
            "corrected": "tls provides encryption and authentication",
            "route": "chat",
        }
        other_rejected = dict(
            base, rejected="tls stands for total lemon soup"
        )
        kept, report = dedupe_mistakes([base, other_rejected])
        self.assertEqual(len(kept), 2)
        self.assertEqual(report["removed"], 0)
        self.assertEqual(len(build_preference_pairs([base, other_rejected])), 2)
        near_rejected = dict(
            base,
            rejected="the handshake negotiates session keys securely today",
        )
        repeated = dict(
            near_rejected,
            rejected="the handshake negotiates session keys securely today now",
        )
        kept, report = dedupe_mistakes([near_rejected, repeated])
        self.assertEqual(len(kept), 1)
        self.assertEqual(report["duplicates"][0]["kind"], "near")

    def test_dedupe_mistakes_rejects_malformed_direct_caller_records(self):
        # A direct caller bypasses the mistake loader:
        # a record missing its corrected text used to
        # fingerprint under empty text and crash with
        # a KeyError when preference pairs read it.
        with self.assertRaises(ValueError):
            dedupe_mistakes([{"prompt": "p", "rejected": "r"}])
        with self.assertRaises(ValueError):
            build_preference_pairs([{"prompt": "p", "rejected": "r"}])
        with self.assertRaises(ValueError):
            summarize_mistakes([{"prompt": "p", "rejected": "r"}])
        with self.assertRaises(ValueError):
            dedupe_mistakes(
                [{"prompt": 5, "rejected": "r", "corrected": "c"}]
            )
        with self.assertRaises(ValueError):
            dedupe_mistakes(
                [{"prompt": "p", "rejected": "r", "corrected": "  "}]
            )
        with self.assertRaises(ValueError):
            dedupe_mistakes(["not a record"])
        with self.assertRaises(ValueError):
            dedupe_mistakes(None)

    def test_dedupe_cases_and_summaries_reject_malformed_direct_caller_input(self):
        # A bare string, mapping or non-record item is
        # not a list of cases or mistakes: iterating it
        # used to crash with AttributeError instead of
        # naming the caller error.
        from gravion_trainner.accuracy import compact_report
        from gravion_trainner.evaluator import dedupe_cases

        with self.assertRaises(ValueError):
            dedupe_cases("not cases")
        with self.assertRaises(ValueError):
            dedupe_cases([{"case_id": "1"}])
        # The loader rejects an id carrying an invisible
        # character because it can impersonate a clean
        # id: a direct caller bypassing the loader gets
        # the same verdict instead of a dedup report
        # naming cases nobody can tell apart.
        with self.assertRaisesRegex(ValueError, "invisible"):
            dedupe_cases(
                [EvalCase(case_id="a\u200bb", prompt="hi", expected_contains=["x"])]
            )
        with self.assertRaises(ValueError):
            summarize_mistakes("not mistakes")
        with self.assertRaises(ValueError):
            summarize_mistakes([42])
        with self.assertRaises(ValueError):
            compact_report([])

    def test_dialogue_cross_check_rejects_duplicate_case_ids(self):
        # A direct caller bypasses the dataset loader:
        # folded-duplicate or empty case ids must fail
        # loudly instead of naming two cases with one id.
        from gravion_trainner.evaluator import EvalCase

        cases = [
            EvalCase(case_id="c1", prompt="hi", expected_contains=["x"]),
            EvalCase(case_id=" C1 ", prompt="yo", expected_contains=["x"]),
        ]
        with self.assertRaises(ValueError):
            dialogue_cross_check(cases, {"a": lambda _p: "x"})
        with self.assertRaises(ValueError):
            dialogue_cross_check(
                [EvalCase(case_id="", prompt="hi", expected_contains=["x"])],
                {"a": lambda _p: "x"},
            )

    def test_dialogue_cross_check_rejects_malformed_responders(self):
        # The report sorts responder names and keys scores
        # by them: a non-mapping responders argument or a
        # non-string name must fail as a caller error
        # instead of crashing the sort.
        from gravion_trainner.evaluator import EvalCase

        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=["x"])]
        with self.assertRaises(ValueError):
            dialogue_cross_check(cases, [lambda _p: "x"])
        with self.assertRaises(ValueError):
            dialogue_cross_check(cases, {1: lambda _p: "x"})
        with self.assertRaises(ValueError):
            dialogue_cross_check(cases, {"  ": lambda _p: "x"})
        with self.assertRaises(ValueError):
            dialogue_cross_check("c1", {"a": lambda _p: "x"})

    def test_dialogue_cross_check_rejects_folded_duplicate_responder_names(self):
        # Responder names fold the way intent names fold:
        # "Model-A" beside " model-a " names one responder
        # twice, and keying scores by both spellings would
        # report one responder as two. The duplicate fails
        # before any responder is called.
        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=["x"])]
        calls = []

        def responder(prompt):
            calls.append(prompt)
            return "x"

        with self.assertRaisesRegex(ValueError, "duplicated"):
            dialogue_cross_check(
                cases, {"Model-A": responder, " model-a ": responder}
            )
        self.assertEqual(calls, [])
        # An invisible character makes one responder
        # name impersonate another in the report while
        # keying scores separately: it fails before any
        # responder is called, as a case id carrying
        # one impersonates a clean id.
        with self.assertRaisesRegex(ValueError, "invisible"):
            dialogue_cross_check(
                cases, {"Model-A": responder, "Model\u200b-A": responder}
            )
        self.assertEqual(calls, [])
        # A fullwidth letter reads as the ASCII
        # letter in the report yet keys scores
        # separately, so it reports one responder
        # as two the same way.
        with self.assertRaisesRegex(ValueError, "fullwidth"):
            dialogue_cross_check(
                cases, {"Model-A": responder, "Model\uff21": responder}
            )
        self.assertEqual(calls, [])
        # A mathematical alphanumeric reads as the
        # plain letter in the report yet keys scores
        # separately, so it reports one responder as
        # two the same way.
        with self.assertRaisesRegex(ValueError, "mathematical"):
            dialogue_cross_check(
                cases, {"Model-A": responder, "Model\U0001d400": responder}
            )
        self.assertEqual(calls, [])

    def test_dialogue_cross_check_rejects_lookalike_responder_names(self):
        # A lookalike letter reads as the Latin letter
        # or digit it resembles in the report yet keys
        # scores separately, so it reports one responder
        # as two: it fails before any responder is
        # called, as a fullwidth letter does, while a
        # non-lookalike Cyrillic or Greek letter stays
        # a usable responder name.
        from gravion_trainner.evaluator import EvalCase

        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=["x"])]
        calls = []

        def responder(prompt):
            calls.append(prompt)
            return "x"

        for bad_name, family in (
            ("Model-с", "Cyrillic lookalike"),
            ("Model-\u03b1", "Greek lookalike"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                dialogue_cross_check(
                    cases, {"Model-A": responder, bad_name: responder}
                )
        self.assertEqual(calls, [])
        report = dialogue_cross_check(
            cases, {"ж": responder, "ψ": responder}
        )
        self.assertEqual(report["responders"], ["ψ", "ж"])

    def test_dialogue_cross_check_rejects_blank_rendering_responder_names(self):
        # A blank-rendering character shows as nothing
        # in the report yet keys scores separately, so
        # it reports one responder as two: it fails
        # before any responder is called, as a lookalike
        # letter does.
        from gravion_trainner.evaluator import EvalCase

        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=["x"])]
        calls = []

        def responder(prompt):
            calls.append(prompt)
            return "x"

        for bad_name in ("Model-ch\ufe0fat", "Model-ch\u034fat"):
            with self.assertRaisesRegex(ValueError, "blank-rendering"):
                dialogue_cross_check(
                    cases, {"Model-A": responder, bad_name: responder}
                )
        self.assertEqual(calls, [])

    def test_dialogue_cross_check_rejects_dot_slash_whitespace_and_decomposed_responder_names(self):
        # A dot or slash impostor, a non-plain-space
        # whitespace character or a decomposed spelling
        # reads as the clean responder name in the
        # report yet keys scores separately, so it
        # reports one responder as two: it fails before
        # any responder is called, as a blank-rendering
        # character does, while a plain space and a
        # composed spelling stay usable names.
        from gravion_trainner.evaluator import EvalCase

        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=["x"])]
        calls = []

        def responder(prompt):
            calls.append(prompt)
            return "x"

        for bad_name, family in (
            ("Model\u2024A", "dot impersonator"),
            ("Model\uff0fA", "slash impersonator"),
            ("Model\u00a0A", "whitespace impersonator"),
            ("cafe\u0301", "decomposed impersonator"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                dialogue_cross_check(
                    cases, {"Model-A": responder, bad_name: responder}
                )
        self.assertEqual(calls, [])
        report = dialogue_cross_check(
            cases, {"Model A": responder, "café": responder}
        )
        self.assertEqual(report["responders"], ["café", "Model A"])

    def test_dialogue_cross_check_rejects_dash_impostor_responder_names(self):
        # A dash-shaped character reads as the hyphen
        # separator in the report yet keys scores
        # separately, so it reports one responder as
        # two: it fails before any responder is called,
        # as a dot impostor does, while a plain
        # hyphen-minus stays a usable name.
        from gravion_trainner.evaluator import EvalCase

        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=["x"])]
        calls = []

        def responder(prompt):
            calls.append(prompt)
            return "x"

        for bad_name in (
            "Model\u2010A",
            "Model\u2013A",
            "Model\u2212A",
            "Model\uff0dA",
            "Model\u2043A",
            "Model\u2e3aA",
            "Model\u2e3bA",
        ):
            with self.assertRaisesRegex(ValueError, "dash impersonator"):
                dialogue_cross_check(
                    cases, {"Model-A": responder, bad_name: responder}
                )
        self.assertEqual(calls, [])
        report = dialogue_cross_check(
            cases, {"Model-A": responder, "Model-B": responder}
        )
        self.assertEqual(report["responders"], ["Model-A", "Model-B"])

    def test_dialogue_cross_check_rejects_underscore_quote_and_asterisk_impostor_responder_names(self):
        # A non-ASCII underscore, typographic quote
        # or asterisk-shaped symbol reads as the
        # separator, quote or wildcard in the report
        # yet keys scores separately, so it reports
        # one responder as two: it fails before any
        # responder is called, as a dash impostor
        # does, while a plain ASCII asterisk stays a
        # usable name. The modifier-letter apostrophes
        # fail with the quote reason, not the
        # spacing-modifier one.
        from gravion_trainner.evaluator import EvalCase

        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=["x"])]
        calls = []

        def responder(prompt):
            calls.append(prompt)
            return "x"

        for bad_name, family in (
            ("Model\uff3fA", "underscore impersonator"),
            ("Model\u2017A", "underscore impersonator"),
            ("Model\u2019A", "quote impersonator"),
            ("Model\u201cA", "quote impersonator"),
            ("Model\u02b9A", "quote impersonator"),
            ("Model\u02baA", "quote impersonator"),
            ("Model\u02bbA", "quote impersonator"),
            ("Model\u02bcA", "quote impersonator"),
            ("Model\u201aA", "quote impersonator"),
            ("Model\u201eA", "quote impersonator"),
            ("Model\uff02A", "quote impersonator"),
            ("Model\uff07A", "quote impersonator"),
            ("Model\u2032A", "quote impersonator"),
            ("Model\u00abA", "quote impersonator"),
            ("Model\u00bbA", "quote impersonator"),
            ("Model\u05f3A", "quote impersonator"),
            ("Model\u05f4A", "quote impersonator"),
            ("Model\u201bA", "quote impersonator"),
            ("Model\u201fA", "quote impersonator"),
            ("Model\u275bA", "quote impersonator"),
            ("Model\u275cA", "quote impersonator"),
            ("Model\u275dA", "quote impersonator"),
            ("Model\u275eA", "quote impersonator"),
            ("Model\u275fA", "quote impersonator"),
            ("Model\u2760A", "quote impersonator"),
            ("Model\u2e42A", "quote impersonator"),
            ("Model\u301dA", "quote impersonator"),
            ("Model\u301eA", "quote impersonator"),
            ("Model\u301fA", "quote impersonator"),
            ("Model\u204eA", "asterisk impersonator"),
            ("Model\u2217A", "asterisk impersonator"),
            ("Model\u2731A", "asterisk impersonator"),
            ("Model\uff0aA", "asterisk impersonator"),
            ("Model\uff08A", "parenthesis impersonator"),
            ("Model\uff09A", "parenthesis impersonator"),
            ("Model\uff5fA", "parenthesis impersonator"),
            ("Model\uff60A", "parenthesis impersonator"),
            ("Model\u2768A", "parenthesis impersonator"),
            ("Model\u2769A", "parenthesis impersonator"),
            ("Model\u27eeA", "parenthesis impersonator"),
            ("Model\u27efA", "parenthesis impersonator"),
            ("Model\u2985A", "parenthesis impersonator"),
            ("Model\u2986A", "parenthesis impersonator"),
            ("Model\u2e28A", "parenthesis impersonator"),
            ("Model\u2e29A", "parenthesis impersonator"),
            ("Model\uff3bA", "bracket impersonator"),
            ("Model\uff3dA", "bracket impersonator"),
            ("Model\u3010A", "bracket impersonator"),
            ("Model\u3011A", "bracket impersonator"),
            ("Model\u3014A", "bracket impersonator"),
            ("Model\u3015A", "bracket impersonator"),
            ("Model\u3016A", "bracket impersonator"),
            ("Model\u3017A", "bracket impersonator"),
            ("Model\u301aA", "bracket impersonator"),
            ("Model\u301bA", "bracket impersonator"),
            ("Model\u27e6A", "bracket impersonator"),
            ("Model\u27e7A", "bracket impersonator"),
            ("Model\u298bA", "bracket impersonator"),
            ("Model\u298cA", "bracket impersonator"),
            ("Model\u2772A", "bracket impersonator"),
            ("Model\u2773A", "bracket impersonator"),
            ("Model\u2e26A", "bracket impersonator"),
            ("Model\u2e27A", "bracket impersonator"),
            ("Model\uff5bA", "brace impersonator"),
            ("Model\uff5dA", "brace impersonator"),
            ("Model\u2983A", "brace impersonator"),
            ("Model\u2984A", "brace impersonator"),
            ("Model\u2774A", "brace impersonator"),
            ("Model\u2775A", "brace impersonator"),
            ("Model\u3008A", "angle impersonator"),
            ("Model\u3009A", "angle impersonator"),
            ("Model\u300aA", "angle impersonator"),
            ("Model\u300bA", "angle impersonator"),
            ("Model\u27e8A", "angle impersonator"),
            ("Model\u27e9A", "angle impersonator"),
            ("Model\u29fcA", "angle impersonator"),
            ("Model\u29fdA", "angle impersonator"),
            ("Model\u2039A", "angle impersonator"),
            ("Model\u203aA", "angle impersonator"),
            ("Model\u02c2A", "angle impersonator"),
            ("Model\u02c3A", "angle impersonator"),
            ("Model\u276eA", "angle impersonator"),
            ("Model\u276fA", "angle impersonator"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                dialogue_cross_check(
                    cases, {"Model-A": responder, bad_name: responder}
                )
        self.assertEqual(calls, [])
        report = dialogue_cross_check(
            cases, {"Model*A": responder, "Model-B": responder}
        )
        self.assertEqual(report["responders"], ["Model*A", "Model-B"])

    def test_dialogue_cross_check_rejects_pipe_tilde_caret_hash_ampersand_question_exclamation_plus_cross_division_grave_impostor_responder_names(self):
        # A pipe-, tilde-, caret-, hash-, ampersand-,
        # question-, exclamation-, plus-, cross-,
        # division- or grave-shaped character reads as
        # the separator or marker in the report yet keys
        # scores separately, so it reports one responder
        # as two: it fails before any responder is called,
        # as a dash impostor does, while a plain ASCII
        # pipe stays a usable name. The dental click and
        # modifier-letter vertical lines fail with the pipe
        # reason, not the Latin Extended-B or
        # spacing-modifier one, and the turned ampersand
        # with the ampersand reason, not the
        # letterlike-symbol one.
        from gravion_trainner.evaluator import EvalCase

        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=["x"])]
        calls = []

        def responder(prompt):
            calls.append(prompt)
            return "x"

        for bad_name, family in (
            ("Model\uff5cA", "pipe impersonator"),
            ("Model\u2223A", "pipe impersonator"),
            ("Model\u2016A", "pipe impersonator"),
            ("Model\u2758A", "pipe impersonator"),
            ("Model\u23b8A", "pipe impersonator"),
            ("Model\u01c0A", "pipe impersonator"),
            ("Model\u02c8A", "pipe impersonator"),
            ("Model\u02ccA", "pipe impersonator"),
            ("Model\uff5eA", "tilde impersonator"),
            ("Model\u223cA", "tilde impersonator"),
            ("Model\u223dA", "tilde impersonator"),
            ("Model\ufe4bA", "tilde impersonator"),
            ("Model\u0303A", "tilde impersonator"),
            ("Model\uff3eA", "caret impersonator"),
            ("Model\u2038A", "caret impersonator"),
            ("Model\u2303A", "caret impersonator"),
            ("Model\uff03A", "hash impersonator"),
            ("Model\u266fA", "hash impersonator"),
            ("Model\u2317A", "hash impersonator"),
            ("Model\uff06A", "ampersand impersonator"),
            ("Model\u204aA", "ampersand impersonator"),
            ("Model\u214bA", "ampersand impersonator"),
            ("Model\uff1fA", "question impersonator"),
            ("Model\u00bfA", "question impersonator"),
            ("Model\u2047A", "question impersonator"),
            ("Model\u2048A", "question impersonator"),
            ("Model\u203dA", "question impersonator"),
            ("Model\uff01A", "exclamation impersonator"),
            ("Model\u00a1A", "exclamation impersonator"),
            ("Model\u203cA", "exclamation impersonator"),
            ("Model\u2049A", "exclamation impersonator"),
            ("Model\uff0bA", "plus impersonator"),
            ("Model\u229eA", "plus impersonator"),
            ("Model\u2795A", "plus impersonator"),
            ("Model\u271aA", "plus impersonator"),
            ("Model\u271bA", "plus impersonator"),
            ("Model\u00d7A", "cross impersonator"),
            ("Model\u2715A", "cross impersonator"),
            ("Model\u2716A", "cross impersonator"),
            ("Model\u2717A", "cross impersonator"),
            ("Model\u2718A", "cross impersonator"),
            ("Model\u2a2fA", "cross impersonator"),
            ("Model\u271cA", "cross impersonator"),
            ("Model\u2629A", "cross impersonator"),
            ("Model\u00f7A", "division impersonator"),
            ("Model\u27ccA", "division impersonator"),
            ("Model\uff40A", "grave impersonator"),
            ("Model\u2035A", "grave impersonator"),
        ):
            with self.assertRaisesRegex(ValueError, family):
                dialogue_cross_check(
                    cases, {"Model-A": responder, bad_name: responder}
                )
        self.assertEqual(calls, [])
        report = dialogue_cross_check(
            cases, {"Model|A": responder, "Model-B": responder}
        )
        self.assertEqual(report["responders"], ["Model-B", "Model|A"])

    def test_dialogue_cross_check_orders_responders_on_folded_names(self):
        # Responder names fold the way intent names fold:
        # ordering the report on the caller spelling
        # would list "Bravo" before "alpha" on letter
        # case alone, and keying per-case maps in caller
        # order would let dict order move a responder.
        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=["x"])]
        report = dialogue_cross_check(
            cases,
            {"Bravo": lambda _p: "x", "alpha": lambda _p: "x"},
        )
        self.assertEqual(report["responders"], ["alpha", "Bravo"])
        self.assertEqual(list(report["results"][0]["scores"]), ["alpha", "Bravo"])
        self.assertEqual(list(report["results"][0]["outputs"]), ["alpha", "Bravo"])

    def test_dialogue_cross_check_rejects_dict_cases(self):
        # Plain dicts are not EvalCase records: reading
        # .case_id off one must fail as a caller error,
        # not leak an AttributeError.
        with self.assertRaisesRegex(ValueError, "eval case records"):
            dialogue_cross_check(
                [{"id": "c1", "prompt": "hi", "expected_contains": ["x"]}],
                {"a": lambda _p: "x"},
            )

    def test_dialogue_cross_check_requires_two_callable_responders(self):
        # A cross-check compares responders against each
        # other: with one responder the best and worst
        # scores are the same number, so no case can ever
        # disagree and a clean report would claim an
        # agreement nobody measured. A responder that is
        # not callable is a caller error, not a model
        # that answered nothing on every case.
        cases = [EvalCase(case_id="c1", prompt="hi", expected_contains=["x"])]
        calls = []

        def responder(prompt):
            calls.append(prompt)
            return "x"

        with self.assertRaisesRegex(ValueError, "two responders"):
            dialogue_cross_check(cases, {"only": responder})
        with self.assertRaisesRegex(ValueError, "callables"):
            dialogue_cross_check(cases, {"a": responder, "b": "not-a-callable"})
        self.assertEqual(calls, [])

    def test_fingerprint_folds_internal_whitespace(self):
        # Internal whitespace runs carry no meaning, so
        # outputs differing only by spacing fingerprint
        # alike and dedupe as exact duplicates.
        base = {
            "prompt": "hello",
            "rejected": "wrong  answer",
            "corrected": "right answer",
            "route": "chat",
        }
        spaced = dict(base, rejected="wrong answer", corrected="right  answer")
        self.assertEqual(mistake_fingerprint(base), mistake_fingerprint(spaced))
        kept, report = dedupe_mistakes([base, spaced])
        self.assertEqual(len(kept), 1)
        self.assertEqual(report["duplicates"][0]["kind"], "exact")

    def test_mistake_fingerprint_rejects_malformed_records(self):
        # The fingerprint is public API: a non-record
        # leaked an AttributeError, and a non-string
        # prompt stringified into the payload
        # fingerprinted 123 like "123", merging two
        # different malformed records as exact
        # duplicates. Each is the caller error the
        # dedupe already names.
        base = {"prompt": "hello", "rejected": "wrong", "corrected": "right"}
        for bad in (
            "not a record",
            dict(base, prompt=123),
            dict(base, rejected=["wrong"]),
            dict(base, corrected=""),
            dict(base, route=123),
            {"prompt": "hello"},
        ):
            with self.assertRaises(ValueError):
                mistake_fingerprint(bad)

    def test_canonically_equivalent_text_folds_alike(self):
        # Composed and decomposed spellings of one
        # word are the same text: without NFC folding
        # the decomposed form tokenizes without its
        # accent, so the pair fingerprints apart and
        # a repeated mistake inflates the training
        # signal instead of deduping.
        composed = "caf\u00e9 au lait"
        decomposed = "cafe\u0301 au lait"
        base = {
            "prompt": composed,
            "rejected": "wrong",
            "corrected": "right",
            "route": "chat",
        }
        twin = dict(base, prompt=decomposed)
        self.assertEqual(mistake_fingerprint(base), mistake_fingerprint(twin))
        kept, report = dedupe_mistakes([base, twin])
        self.assertEqual(len(kept), 1)
        self.assertEqual(report["duplicates"][0]["kind"], "exact")
        # Scoring folds the same way: a composed
        # expectation matches decomposed output.
        result = score_output(decomposed, [composed])
        self.assertEqual(result["score"], 1.0)

    def test_none_route_reads_as_unknown(self):
        # A direct caller may pass route=None for a
        # record with no stated route: it names no
        # route, so it must fold to "unknown" like a
        # missing route instead of inventing a route
        # literally named "none".
        base = {
            "prompt": "hello",
            "rejected": "wrong",
            "corrected": "right",
            "route": None,
        }
        twin = dict(base, route="unknown")
        self.assertEqual(mistake_fingerprint(base), mistake_fingerprint(twin))
        kept, _ = dedupe_mistakes([base, twin])
        self.assertEqual(len(kept), 1)
        summary = summarize_mistakes([base, twin])
        self.assertEqual(summary["by_route"], {"unknown": 2})

    def test_none_or_blank_route_names_unknown_in_pairs_and_cases(self):
        # The fingerprint and the summary read a missing,
        # None or blank route as "unknown", so the
        # preference pairs and regression cases built from
        # the same records must too: stringifying None
        # filed them under a route literally named "None",
        # and a blank spelling built a regression case the
        # case dedupe rejects as malformed.
        base = {
            "prompt": "hello there friend",
            "rejected": "wrong answer",
            "corrected": "right answer",
        }
        for route in (None, "  "):
            record = dict(base, route=route)
            pairs = build_preference_pairs([record])
            self.assertEqual(pairs[0]["route"], "unknown")
            cases = mistake_regression_cases([record])
            self.assertEqual(cases[0].intent, "unknown")
            dedupe_cases(cases)
        record = dict(base, route=" chat ")
        self.assertEqual(build_preference_pairs([record])[0]["route"], "chat")
        self.assertEqual(mistake_regression_cases([record])[0].intent, "chat")
        # The regression case stores the folded route
        # as its intent, as dataset cases store folded
        # intents, while the preference pair keeps the
        # route's display spelling.
        record = dict(base, route="Web  Search")
        self.assertEqual(build_preference_pairs([record])[0]["route"], "Web  Search")
        self.assertEqual(mistake_regression_cases([record])[0].intent, "web search")

    def test_non_string_route_rejected_cleanly(self):
        # A stated route that is not a string is
        # malformed, not a route to coerce into text:
        # stringifying it invents a route such as
        # "['x']" and aims summaries and preference
        # pairs at a route nobody wrote, as a
        # non-string dataset intent is rejected at
        # load time.
        base = {
            "prompt": "hello there friend",
            "rejected": "wrong answer",
            "corrected": "right answer",
            "route": "chat",
        }
        for bad_route in (123, ["chat"], {"name": "chat"}, True):
            record = dict(base, route=bad_route)
            with self.assertRaises(ValueError):
                dedupe_mistakes([record])
            with self.assertRaises(ValueError):
                summarize_mistakes([record])
            with self.assertRaises(ValueError):
                build_preference_pairs([record])

    def test_non_latin_prompts_keep_distinct_mistake_fingerprints(self):
        # Tokenizing only a-z0-9 drops non-Latin words, so
        # two different prompts would fingerprint alike
        # and the second mistake would drop as an exact
        # duplicate nobody wrote, as dataset cases once
        # did. Near-duplicate scoring must see the words
        # too, or a repeated non-Latin mistake inflates
        # the training signal.
        left = {
            "prompt": "मुझे मदद चाहिए",
            "rejected": "गलत उत्तर",
            "corrected": "सही उत्तर",
            "route": "chat",
        }
        right = dict(left, prompt="कृपया सहायता करें")
        self.assertNotEqual(mistake_fingerprint(left), mistake_fingerprint(right))
        kept, _ = dedupe_mistakes([left, right])
        self.assertEqual(len(kept), 2)
        near = {
            "prompt": "मुझे अपने खाते का पासवर्ड बदलना है",
            "rejected": "खाता बंद है",
            "corrected": "पासवर्ड रीसेट लिंक का उपयोग करें",
            "route": "support",
        }
        repeated = dict(near, corrected="पासवर्ड रीसेट लिंक का उपयोग करें अभी")
        kept, report = dedupe_mistakes([near, repeated])
        self.assertEqual(len(kept), 1)
        self.assertEqual(report["duplicates"][0]["kind"], "near")

    def test_tokenless_mistake_prompts_fingerprint_distinctly(self):
        # Prompts with no word tokens ("???" vs "!!!")
        # tokenize to the empty string; fingerprinting
        # that alone would drop a different mistake as
        # an exact duplicate of another, as dataset
        # cases once did.
        question = {
            "prompt": "???",
            "rejected": "no",
            "corrected": "yes please now",
            "route": "chat",
        }
        bang = dict(question, prompt="!!!")
        self.assertNotEqual(mistake_fingerprint(question), mistake_fingerprint(bang))
        # Fully tokenless records carry no tokens for
        # the near-duplicate check either, so the
        # fingerprint alone decides: distinct prompts
        # stay, an identical repeat still drops.
        tokenless = {
            "prompt": "???",
            "rejected": ":-(",
            "corrected": ":-)",
            "route": "chat",
        }
        other = dict(tokenless, prompt="!!!")
        kept, report = dedupe_mistakes([tokenless, other, dict(tokenless)])
        self.assertEqual([item["prompt"] for item in kept], ["???", "!!!"])
        self.assertEqual(report["removed"], 1)
        self.assertEqual(report["duplicates"][0]["kind"], "exact")

    def test_experiment_gate_rejects_negative_min_gain(self):
        # A negative minimum gain would accept an
        # accuracy regression as if accuracy had held.
        with self.assertRaisesRegex(ValueError, "min_gain must not be negative"):
            experiment_gate(0.90, 0.85, True, min_gain=-0.1)
        held = experiment_gate(0.90, 0.90, True)
        self.assertTrue(held["accepted"])

    def test_count_parameters_in_paths_rejects_unsupported_type_by_name(self):
        # A binary weights file is not corrupt JSON: the error
        # must name the unsupported type, not a JSON failure.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.bin"
            weights.write_bytes(b"\x00\x01\x02")
            with self.assertRaisesRegex(ValueError, "Unsupported weights file type"):
                count_parameters_in_paths([weights])

    def test_count_parameters_in_npz_file_names_unreadable_entry(self):
        # An entry that cannot be read (encrypted or corrupt)
        # fails by entry name, not as a raw zip error.
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("a.npy", _npy_bytes("<f4", (3,)))
            with mock.patch.object(
                zipfile.ZipFile, "open", side_effect=RuntimeError("encrypted")
            ):
                with self.assertRaisesRegex(ValueError, "cannot be read: a.npy"):
                    count_parameters_in_npz_file(weights)

    def test_count_parameters_in_npz_counts_without_loading_whole_entries(self):
        # Counting reads only each entry's header and
        # drains the payload in bounded chunks: loading
        # a whole entry into memory would fail on a
        # weights file larger than memory even though
        # its count sits in the header.
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f4", (1000,)))
                archive.writestr("flags.npy", _npy_bytes("|b1", (5,)))
            with mock.patch.object(
                zipfile.ZipFile,
                "read",
                side_effect=AssertionError("whole entry loaded"),
            ):
                self.assertEqual(count_parameters_in_npz_file(weights), 1000)
            standalone = Path(tmp) / "standalone.npy"
            standalone.write_bytes(_npy_bytes("<f8", (3,)))
            result = count_parameters_in_paths([standalone])
        self.assertEqual(result["current_parameters"], 3)

    def test_count_parameters_in_npz_rejects_entry_with_bad_checksum(self):
        # The payload drain verifies the entry checksum:
        # an entry whose stored bytes were altered after
        # writing must fail by name instead of counting
        # parameters from its header alone.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            payload = _npy_bytes("<f4", (4,))
            with zipfile.ZipFile(weights, "w", zipfile.ZIP_STORED) as archive:
                archive.writestr("w.npy", payload)
            stored = bytearray(weights.read_bytes())
            offset = stored.index(b"\x93NUMPY")
            stored[offset + len(payload) - 1] ^= 0xFF
            weights.write_bytes(bytes(stored))
            with self.assertRaisesRegex(ValueError, "cannot be read: w.npy"):
                count_parameters_in_npz_file(weights)

    def test_count_parameters_in_paths_rejects_bare_string_and_bad_items(self):
        # A bare string is one path, not a list of them:
        # iterating it character by character would report
        # single letters as missing files behind a
        # plausible-looking zero total. A non-path item
        # must fail as a ValueError naming the problem,
        # not leak a raw TypeError from Path().
        with self.assertRaises(ValueError):
            count_parameters_in_paths("weights")
        with self.assertRaises(ValueError):
            count_parameters_in_paths([5])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.json"
            path.write_text('{"w": [1.0, 2.0]}', encoding="utf-8")
            counted = count_parameters_in_paths((path,))
            self.assertEqual(counted["current_parameters"], 2)

    def test_count_parameters_in_paths_rejects_directory_by_name(self):
        # A directory is not a missing file: it must fail by
        # name instead of hiding in the missing list.
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "directory, not a file"):
                count_parameters_in_paths([Path(tmp)])

    def test_count_parameters_in_paths_rejects_existing_non_file_by_name(self):
        # An existing FIFO is not a missing weights
        # file: it must fail by name instead of hiding
        # in the missing list beside a mistyped path.
        if not hasattr(os, "mkfifo"):
            self.skipTest("FIFO creation is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "weights.fifo"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "not a file"):
                count_parameters_in_paths([fifo])

    def test_count_parameters_in_npz_counts_subarray_elements(self):
        # A subarray dtype stores several numeric elements
        # per array element: (3,)<f4 over shape (2,) is six
        # stored parameters, not a non-numeric entry.
        header = b"{'descr': '(3,)<f4', 'fortran_order': False, 'shape': (2,), }"
        padding = 64 - ((10 + len(header) + 1) % 64)
        header = header + b" " * padding + b"\n"
        payload = b"\x00" * (2 * 3 * 4)
        entry = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + payload
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", entry)
            self.assertEqual(count_parameters_in_npz_file(weights), 6)

    def test_count_parameters_in_npz_rejects_empty_archive(self):
        # An archive with no array entries stores no
        # weights: it must fail by name instead of
        # reporting a plausible-looking zero.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w"):
                pass
            with self.assertRaisesRegex(ValueError, "no array entries"):
                count_parameters_in_npz_file(weights)

    def test_count_parameters_in_npz_rejects_archive_without_numeric_parameters(self):
        # An archive whose arrays store no numeric
        # parameters (only boolean or zero-size arrays)
        # stores no weights: it must fail by name instead
        # of reporting a plausible-looking zero, as with
        # a zero-leaf JSON weights file.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("flags.npy", _npy_bytes("|b1", (5,)))
            with self.assertRaisesRegex(ValueError, "no numeric parameters"):
                count_parameters_in_npz_file(weights)
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f4", (0,)))
            with self.assertRaisesRegex(ValueError, "no numeric parameters"):
                count_parameters_in_npz_file(weights)
            standalone = Path(tmp) / "weights.npy"
            standalone.write_bytes(_npy_bytes("|b1", (5,)))
            with self.assertRaisesRegex(ValueError, "no numeric parameters"):
                count_parameters_in_paths([standalone])

    def test_count_catalog_parameters_names_counted_entries_missing_id(self):
        # A counted entry with no usable id cannot be deduped,
        # so the gap is named instead of hidden in the total.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "gravion-core", "parameter_count": 100},
                            {"parameter_count": 50},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            result = count_catalog_parameters(catalog)
        self.assertEqual(result["catalog_parameters"], 150)
        self.assertEqual(result["models_missing_id"], ["<unnamed>"])

    def test_count_catalog_parameters_rejects_duplicate_non_string_id(self):
        # A non-string id still names one model: the same
        # value listed twice would double-count its
        # parameters behind the missing-id report, so the
        # duplicate fails instead of inflating the total.
        # A single non-string id is named by its repr in
        # the missing-id report, as missing-count entries
        # are, instead of hiding behind "<unnamed>".
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": 7, "parameter_count": 10},
                            {"id": 7, "parameter_count": 10},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "twice"):
                count_catalog_parameters(catalog)
            catalog.write_text(
                json.dumps({"models": [{"id": 7, "parameter_count": 10}]}),
                encoding="utf-8",
            )
            result = count_catalog_parameters(catalog)
        self.assertEqual(result["catalog_parameters"], 10)
        self.assertEqual(result["models_missing_id"], ["7"])

    def test_count_catalog_parameters_names_non_string_counted_ids(self):
        # A counted non-string id and a whitespace-only
        # id are different gaps: naming both "<unnamed>"
        # would hide which entry carries which, so the
        # non-string id is named by its repr.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": 7, "parameter_count": 10},
                            {"id": "  ", "parameter_count": 5},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            result = count_catalog_parameters(catalog)
        self.assertEqual(result["catalog_parameters"], 15)
        self.assertEqual(result["models_missing_id"], ["7", "<unnamed>"])

    def test_deeply_nested_json_weights_fail_as_value_error(self):
        # The numeric-leaf walk is iterative so deeply
        # nested weights cannot hit the recursion limit,
        # but the JSON decode itself recurses: a file
        # nested past the decoder limit must fail with
        # the weights verdict, not leak a RecursionError
        # crash past every ValueError handler.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.json"
            weights.write_text("[" * 30000 + "1" + "]" * 30000, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "valid JSON"):
                count_parameters_in_json_file(weights)

    def test_deeply_nested_catalog_fails_as_value_error(self):
        # A catalog nested past the decoder limit must
        # fail with the catalog verdict, not leak a
        # RecursionError crash.
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                '{"models": ' + "[" * 30000 + "]" * 30000 + "}", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "valid JSON"):
                count_catalog_parameters(catalog)

    def test_capacity_plan_is_honest_about_target(self):
        plan = capacity_plan(30_000_000_000, current_parameters=12_709_042)
        self.assertFalse(plan["target_reached"])
        self.assertEqual(plan["gap_parameters"], 30_000_000_000 - 12_709_042)
        self.assertEqual(plan["storage_gb"]["fp16"], 60.0)
        self.assertEqual(plan["storage_gb"]["int4"], 15.0)
        self.assertIn("do not exist", plan["notice"])

    def test_capacity_plan_rejects_bad_target(self):
        with self.assertRaises(ValueError):
            capacity_plan(0)

    def test_capacity_plan_rejects_target_past_float_range(self):
        # A target past float range used to leak an
        # OverflowError from the storage arithmetic
        # instead of the planning verdict: the exact
        # storage figure is computed first, and only
        # its float report can overflow.
        with self.assertRaisesRegex(ValueError, "too large to plan storage"):
            capacity_plan(10**400)
        plan = capacity_plan(10**20, current_parameters=10**400)
        self.assertTrue(plan["target_reached"])
        self.assertEqual(plan["gap_parameters"], 0)
        self.assertEqual(plan["storage_gb"]["fp16"], 200_000_000_000.0)
        self.assertEqual(plan["storage_gb"]["int4"], 50_000_000_000.0)


class ImprovementTests(unittest.TestCase):
    def test_load_mistakes_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mistakes.jsonl"
            path.write_text(
                "\n".join(json.dumps(item) for item in MISTAKES), encoding="utf-8"
            )
            mistakes = load_mistakes(path)
        summary = summarize_mistakes(mistakes)
        self.assertEqual(summary["total"], 3)
        self.assertEqual(summary["weakest_route"], "chat")
        self.assertEqual(summary["by_route"], {"chat": 2, "support": 1})
        self.assertEqual(len(build_preference_pairs(mistakes)), 3)

    def test_load_mistakes_rejects_a_line_past_the_per_line_limit(self):
        # Mistake lines carry the dataset per-line
        # limit: one record past it is a pathological
        # line, not a mistake to parse and train on,
        # while a large line under the limit still
        # loads.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mistakes.jsonl"
            oversized = {
                "prompt": "x" * (1024 * 1024),
                "rejected": "wrong",
                "corrected": "right",
            }
            path.write_text(json.dumps(oversized), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "per-line size limit"):
                load_mistakes(path)
            large = {
                "prompt": "x" * (512 * 1024),
                "rejected": "wrong",
                "corrected": "right",
            }
            path.write_text(json.dumps(large), encoding="utf-8")
            mistakes = load_mistakes(path)
        self.assertEqual(len(mistakes), 1)

    def test_summary_ranks_weakest_accuracy_route_on_raw_accuracy(self):
        # Both routes report 0.9 after rounding, but the
        # raw accuracy of b_route is lower: ranking on
        # the rounded values would name a_route weakest
        # on alphabetical order alone.
        mistakes = [
            {
                "prompt": "first prompt",
                "rejected": "wrong",
                "corrected": "right answer one",
                "route": "a_route",
                "score_after": 0.90004,
            },
            {
                "prompt": "second prompt",
                "rejected": "wrong",
                "corrected": "right answer two",
                "route": "b_route",
                "score_after": 0.90001,
            },
        ]
        summary = summarize_mistakes(mistakes)
        self.assertEqual(summary["route_accuracy"], {"a_route": 0.9, "b_route": 0.9})
        self.assertEqual(summary["weakest_accuracy_route"], "b_route")

    def test_summary_ranks_weakest_accuracy_route_on_exact_scores(self):
        # A Fraction 1/3 and a Decimal
        # 0.33333333333333334 share one float, yet the
        # fraction is the weaker route: averaging the
        # float conversions ties the routes and names
        # a_route weakest on alphabetical order alone,
        # while the exact scores rank b_route first.
        from decimal import Decimal
        from fractions import Fraction

        mistakes = [
            {
                "prompt": "first prompt",
                "rejected": "wrong",
                "corrected": "right answer one",
                "route": "a_route",
                "score_after": Decimal("0.33333333333333334"),
            },
            {
                "prompt": "second prompt",
                "rejected": "wrong",
                "corrected": "right answer two",
                "route": "b_route",
                "score_after": Fraction(1, 3),
            },
        ]
        summary = summarize_mistakes(mistakes)
        self.assertEqual(summary["route_accuracy"], {"a_route": 0.3333, "b_route": 0.3333})
        self.assertEqual(summary["weakest_accuracy_route"], "b_route")

    def test_summary_folds_route_names_like_dedupe(self):
        # Routes fold the way the fingerprint and the
        # near-duplicate check fold them: "Chat" and
        # " chat " are one route, so counting the exact
        # spellings would split its mistakes, shrink
        # its share and could name the wrong weakest
        # route. The first-seen spelling names it.
        mistakes = [
            {
                "prompt": "explain gravity simply",
                "rejected": "echo fallback",
                "corrected": "gravity pulls masses together",
                "route": "Chat",
                "score_after": 0.5,
            },
            {
                "prompt": "describe ocean tides",
                "rejected": "echo fallback",
                "corrected": "the moon pulls ocean water",
                "route": " chat ",
                "score_after": 0.5,
            },
            {
                "prompt": "reset a forgotten password",
                "rejected": "echo fallback",
                "corrected": "use the account recovery link",
                "route": "support",
                "score_after": 0.9,
            },
        ]
        summary = summarize_mistakes(mistakes)
        self.assertEqual(summary["by_route"], {"Chat": 2, "support": 1})
        self.assertEqual(summary["weakest_route"], "Chat")
        self.assertEqual(summary["weakest_route_share"], 0.6667)
        self.assertEqual(summary["route_accuracy"], {"Chat": 0.5, "support": 0.9})
        self.assertEqual(summary["weakest_accuracy_route"], "Chat")

    def test_summary_breaks_route_ties_on_folded_name(self):
        # Routes group on the folded name, so tied
        # counts and tied accuracies break on the
        # folded name too: breaking them on the
        # first-seen spelling would name "Bravo"
        # weakest ahead of "alpha" on letter case
        # alone, and the same folded data would name
        # a different weakest route when another
        # spelling is seen first.
        mistakes = [
            {
                "prompt": "explain gravity simply",
                "rejected": "echo fallback",
                "corrected": "gravity pulls masses together",
                "route": "Bravo",
                "score_after": 0.5,
            },
            {
                "prompt": "describe ocean tides",
                "rejected": "echo fallback",
                "corrected": "the moon pulls ocean water",
                "route": "alpha",
                "score_after": 0.5,
            },
        ]
        summary = summarize_mistakes(mistakes)
        self.assertEqual(list(summary["by_route"]), ["alpha", "Bravo"])
        self.assertEqual(summary["weakest_route"], "alpha")
        self.assertEqual(summary["weakest_accuracy_route"], "alpha")

    def test_route_names_fold_whitespace_runs_everywhere(self):
        # Whitespace runs carry no meaning in a route
        # name, as in intent names: "web  search" and
        # "web search" are one route, so the pair is
        # an exact duplicate and the summary counts
        # one route instead of splitting its share.
        mistakes = [
            {
                "prompt": "Explain TLS",
                "rejected": "bad",
                "corrected": "encryption authentication",
                "route": "web  search",
            },
            {
                "prompt": "Explain TLS",
                "rejected": "bad",
                "corrected": "encryption authentication",
                "route": "web search",
            },
        ]
        self.assertEqual(
            mistake_fingerprint(mistakes[0]), mistake_fingerprint(mistakes[1])
        )
        kept, report = dedupe_mistakes(mistakes)
        self.assertEqual(len(kept), 1)
        self.assertEqual(report["duplicates"][0]["kind"], "exact")
        summary = summarize_mistakes(mistakes)
        self.assertEqual(summary["by_route"], {"web  search": 2})
        self.assertEqual(summary["weakest_route_share"], 1.0)

    def test_load_mistakes_accepts_project_log_spellings(self):
        records = [
            {
                "prompt": "What is the largest desert?",
                "rejected_output": "echo fallback",
                "corrected_output": "The Antarctic polar desert",
                "module": "chat",
            },
            {
                "prompt": "maine vulnerability dhundh li",
                "rejected_response": "ownership check",
                "corrected_response": "badhai ho",
                "expected_intent": "celebration",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mistakes.jsonl"
            path.write_text(
                "\n".join(json.dumps(item) for item in records), encoding="utf-8"
            )
            mistakes = load_mistakes(path)
        self.assertEqual([item["route"] for item in mistakes], ["chat", "celebration"])
        pairs = build_preference_pairs(mistakes)
        self.assertEqual(pairs[0]["rejected"], "echo fallback")
        self.assertEqual(pairs[1]["corrected"], "badhai ho")

    def test_load_mistakes_accepts_model_id_and_expected_route_beside_module(self):
        # A project log record names its model and
        # its expected routing decision beside the
        # module that routes it: the model id and
        # the routing decision are not the route,
        # so the record loads with the module as
        # its route instead of failing on fields
        # that disagree, while two genuine route
        # spellings that disagree still fail.
        record = {
            "prompt": "Build a landing page for a bakery",
            "rejected_output": "echo fallback",
            "corrected_output": "Landing page plan: hero and contact action",
            "module": "website-builder",
            "model_id": "gravion-builder",
            "expected_route": "fallback",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mistakes.jsonl"
            path.write_text(json.dumps(record), encoding="utf-8")
            mistakes = load_mistakes(path)
        self.assertEqual(mistakes[0]["route"], "website-builder")
        bad = dict(record, expected_intent="chat")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mistakes.jsonl"
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disagree"):
                load_mistakes(path)

    def test_load_mistakes_alias_falls_through_blank_fields(self):
        record = {
            "prompt": "Explain TLS",
            "rejected": "",
            "rejected_output": "TLS is a file format",
            "corrected": "   ",
            "corrected_output": "TLS provides encryption and authentication",
            "route": "",
            "module": "chat",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mistakes.jsonl"
            path.write_text(json.dumps(record), encoding="utf-8")
            mistakes = load_mistakes(path)
        self.assertEqual(mistakes[0]["rejected"], "TLS is a file format")
        self.assertEqual(mistakes[0]["corrected"], "TLS provides encryption and authentication")
        self.assertEqual(mistakes[0]["route"], "chat")

    def test_load_mistakes_rejects_non_string_alias_values(self):
        # A stated alias value that is not a string is
        # malformed, not absent: ignoring it behind a
        # stated string alias would train on a record
        # whose stated output or route vanished.
        records = [
            {
                "prompt": "Explain TLS",
                "rejected": 42,
                "rejected_output": "TLS is a file format",
                "corrected": "TLS provides encryption",
            },
            {
                "prompt": "Explain TLS",
                "rejected": "TLS is a file format",
                "corrected": "TLS provides encryption",
                "route": ["chat"],
                "module": "chat",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mistakes.jsonl"
            for record in records:
                path.write_text(json.dumps(record), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "must be strings"):
                    load_mistakes(path)

    def test_load_mistakes_rejects_duplicate_json_keys(self):
        # A mistake line carrying the same key twice keeps
        # only the last value under a plain decode, so the
        # earlier prompt would vanish silently: fail loudly
        # instead of training on a record nobody wrote, as
        # the dataset and weights loaders already do.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mistakes.jsonl"
            path.write_text(
                '{"prompt": "first prompt", "prompt": "second prompt",'
                ' "rejected": "bad", "corrected": "good"}',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_mistakes(path)

    def test_load_mistakes_deeply_nested_line_fails_as_value_error(self):
        # A mistake line nested past the decoder limit
        # must fail with the line verdict, not leak a
        # RecursionError crash past every ValueError
        # handler, as deeply nested weights JSON does.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mistakes.jsonl"
            path.write_text(
                '{"prompt": "p", "rejected": "r", "corrected": "c", "x": '
                + "[" * 30000
                + "]" * 30000
                + "}",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Invalid JSONL on line 1"):
                load_mistakes(path)

    def test_load_mistakes_rejects_conflicting_aliases(self):
        # Two aliases carrying different values state two
        # rejected outputs (or two routes) for one record;
        # keeping the first silently would train on a
        # record nobody wrote, as conflicting dataset
        # intent aliases once evaluated against an intent
        # the author may not have meant. Aliases that
        # agree once case and spacing fold are one value
        # stated twice and load as that value.
        conflicting = [
            {
                "prompt": "Explain TLS",
                "rejected": "TLS is a file format",
                "rejected_output": "TLS is a cipher suite",
                "corrected": "TLS provides encryption",
            },
            {
                "prompt": "Explain TLS",
                "rejected": "TLS is a file format",
                "corrected": "TLS provides encryption",
                "route": "chat",
                "module": "support",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mistakes.jsonl"
            for record in conflicting:
                path.write_text(json.dumps(record), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "fields disagree"):
                    load_mistakes(path)
            agreeing = {
                "prompt": "Explain TLS",
                "rejected": "TLS is a file format",
                "rejected_output": " tls  is a file format ",
                "corrected": "TLS provides encryption",
                "route": "chat",
                "module": " Chat ",
            }
            path.write_text(json.dumps(agreeing), encoding="utf-8")
            mistakes = load_mistakes(path)
        self.assertEqual(mistakes[0]["rejected"], "TLS is a file format")
        self.assertEqual(mistakes[0]["route"], "chat")

    def test_load_mistakes_rejects_bad_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mistakes.jsonl"
            bad = dict(MISTAKES[0], score_before=2)
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_mistakes(path)

    def test_load_mistakes_rejects_regressed_correction_score(self):
        # The corrected output is the one training moves
        # toward: a correction scoring below the
        # rejected output states a fix that regressed,
        # and a preference pair built from it would
        # train toward the worse answer. An equal score
        # is no regression and still loads.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mistakes.jsonl"
            bad = dict(MISTAKES[0], score_before=0.8, score_after=0.3)
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "score_after must not be below"):
                load_mistakes(path)
            even = dict(MISTAKES[0], score_before=0.5, score_after=0.5)
            path.write_text(json.dumps(even), encoding="utf-8")
            self.assertEqual(len(load_mistakes(path)), 1)

    def test_direct_mistake_records_reject_regressed_correction_score(self):
        # A direct caller bypassing the loader gets the
        # loader's verdict: dedupe is where pairs and
        # regression cases start, so a correction
        # scoring below the rejected output fails there
        # instead of training toward the worse answer.
        # The comparison is exact: a Fraction 1/3 after a
        # Decimal 0.33333333333333334 regresses even
        # though both share one float.
        from decimal import Decimal
        from fractions import Fraction

        bad = dict(MISTAKES[0], score_before=0.8, score_after=0.3)
        with self.assertRaisesRegex(ValueError, "score_after must not be below"):
            dedupe_mistakes([bad])
        exact_bad = dict(
            MISTAKES[0],
            score_before=Decimal("0.33333333333333334"),
            score_after=Fraction(1, 3),
        )
        with self.assertRaisesRegex(ValueError, "score_after must not be below"):
            build_preference_pairs([exact_bad])
        even = dict(MISTAKES[0], score_before=0.5, score_after=0.5)
        self.assertEqual(len(build_preference_pairs([even])), 1)

    def test_propose_methods_ranks_seed_expansion_first(self):
        methods = propose_methods(summarize_mistakes(MISTAKES))
        self.assertEqual(methods[0]["method"], "seed_expansion")
        self.assertEqual(methods[0]["target"], "chat")

    def test_propose_methods_ranks_on_raw_priority(self):
        # Priority scores report rounded to four places,
        # but the ranking must decide on the raw values:
        # seed expansion's raw priority here is 0.60004
        # and preference-pair training's is 0.60001, so
        # seed expansion ranks first even though both
        # report 0.6 and the rounded tie would order
        # them alphabetically.
        from decimal import Decimal

        summary = {
            "total": 10,
            "weakest_route": "chat",
            "weakest_route_share": Decimal("0.2728"),
            "average_margin": Decimal("0.499975"),
        }
        methods = propose_methods(summary)
        self.assertEqual(methods[0]["method"], "seed_expansion")
        self.assertEqual(methods[0]["priority_score"], 0.6)
        self.assertEqual(methods[1]["method"], "preference_pair_training")
        self.assertEqual(methods[1]["priority_score"], 0.6)

    def test_propose_methods_folds_weakest_route_target(self):
        # A padded, capitalised route spelling names the
        # same route the counts fold to, so method targets
        # must use the folded name.
        summary = {
            "total": 4,
            "weakest_route": " Chat ",
            "weakest_route_share": 0.75,
            "average_margin": 0.2,
            "by_route": {"chat": 3, "support": 1},
        }
        methods = propose_methods(summary)
        targets = {
            method["target"]
            for method in methods
            if method["method"] in ("seed_expansion", "margin_retrain", "route_rule_fix")
        }
        self.assertEqual(targets, {"chat"})

    def test_propose_methods_rejects_non_finite_summary_signals(self):
        # A NaN share or margin must fail loudly instead of
        # producing NaN priority scores with an arbitrary
        # ranking, and a share outside 0..1 is not a share.
        base = {"total": 3, "weakest_route": "chat", "weakest_route_share": 0.5, "average_margin": 0.2}
        with self.assertRaises(ValueError):
            propose_methods({**base, "weakest_route_share": float("nan")})
        with self.assertRaises(ValueError):
            propose_methods({**base, "weakest_route_share": 1.5})
        with self.assertRaises(ValueError):
            propose_methods({**base, "average_margin": float("inf")})
        with self.assertRaises(ValueError):
            propose_methods({**base, "total": True})
        with self.assertRaises(ValueError):
            propose_methods({**base, "weakest_route": 123})
        with self.assertRaises(ValueError):
            propose_methods({**base, "weakest_route": "  "})
        methods = propose_methods(base)
        self.assertTrue(all(0 <= item["priority_score"] <= 1 for item in methods))

    def test_propose_methods_rejects_summary_inconsistent_with_by_route(self):
        # The ranking targets weakest_route and scores it
        # by weakest_route_share, so a summary whose route
        # counts contradict either value would aim seed
        # expansion at a route the counts do not support.
        base = summarize_mistakes(MISTAKES)
        with self.assertRaisesRegex(ValueError, "by_route counts do not match"):
            propose_methods({**base, "by_route": {"chat": 2, "support": 2}})
        with self.assertRaisesRegex(ValueError, "weakest_route does not match"):
            propose_methods({**base, "weakest_route": "support"})
        with self.assertRaisesRegex(ValueError, "weakest_route_share does not match"):
            propose_methods({**base, "weakest_route_share": 0.9})
        with self.assertRaisesRegex(ValueError, "duplicated"):
            propose_methods({**base, "by_route": {"chat": 2, "Chat": 1}})
        # The measured summary itself still ranks.
        self.assertEqual(propose_methods(base)[0]["method"], "seed_expansion")

    def test_experiment_gate_requires_tests_and_gain(self):
        self.assertTrue(experiment_gate(0.5, 0.75, True)["accepted"])
        self.assertFalse(experiment_gate(0.5, 0.75, False)["accepted"])
        self.assertFalse(experiment_gate(0.75, 0.5, True)["accepted"])


class DialogueTests(unittest.TestCase):
    def test_unassigned_private_use_and_orphan_mark_responder_names_rejected(self):
        # Regression: a responder name carrying an
        # unassigned, private-use or orphan-mark
        # character was refused for case identities
        # yet keyed scores here, reporting one
        # responder as two behind a name that shows
        # as a box, blank or placeholder. It takes
        # its named verdict now, while real unicode
        # responder names still report.
        cases = [EvalCase("tls", "Explain TLS", ["encryption"])]
        for bad, pattern in (
            ("model\u0378-1", "unassigned or private-use"),
            ("model\ue000-1", "unassigned or private-use"),
            ("\u0301model", "orphan combining marks"),
            ("model-\u03011", "orphan combining marks"),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                dialogue_cross_check(
                    cases,
                    {
                        bad: lambda prompt: "encryption",
                        "other": lambda prompt: "encryption",
                    },
                )
        report = dialogue_cross_check(
            cases,
            {
                "café": lambda prompt: "encryption",
                "मॉडल": lambda prompt: "encryption",
            },
        )
        self.assertEqual(report["responders"], ["café", "मॉडल"])

    def test_dialogue_cross_check_folds_responder_names_once(self):
        # The folded responder order was recomputed for
        # every case, refolding every name each time:
        # 40 cases with 3 responders folded names 129
        # times for one order. The order now folds
        # once, while the responders list and per-case
        # maps keep the same folded order.
        import unicodedata
        from unittest.mock import patch

        cases = [
            EvalCase(f"c{i}", f"unique prompt {i} alpha{i}", [f"term{i}"], "chat")
            for i in range(40)
        ]
        responders = {
            "Bravo": lambda prompt: "term0",
            "alpha": lambda prompt: "nope",
            "Charlie": lambda prompt: "term1",
        }
        real_normalize = unicodedata.normalize
        name_folds = []

        def counting(form, value, *args, **kwargs):
            if value in responders:
                name_folds.append(value)
            return real_normalize(form, value, *args, **kwargs)

        with patch.object(unicodedata, "normalize", counting):
            report = dialogue_cross_check(cases, responders)
        self.assertLess(len(name_folds), 30)
        self.assertEqual(report["responders"], ["alpha", "Bravo", "Charlie"])
        self.assertEqual(
            list(report["results"][0]["scores"]), ["alpha", "Bravo", "Charlie"]
        )
        self.assertEqual(
            list(report["results"][-1]["outputs"]), ["alpha", "Bravo", "Charlie"]
        )
        self.assertEqual(report["case_count"], 40)

    def test_dialogue_cross_check_flags_disagreement(self):
        cases = [EvalCase("tls", "Explain TLS", ["encryption", "authentication"])]
        report = dialogue_cross_check(
            cases,
            {
                "model-a": lambda prompt: "TLS provides encryption and authentication.",
                "model-b": lambda prompt: "TLS is a file format.",
            },
        )
        self.assertEqual(report["disagreements"], ["tls"])
        self.assertEqual(report["results"][0]["spread"], 1.0)

    def test_dialogue_cross_check_dedupes_duplicate_cases(self):
        # Exact and near-duplicate cases measure one
        # prompt twice: counting both would weight its
        # consensus twice, as duplicate cases would
        # distort accuracy in evaluate.
        base_prompt = (
            "explain how tls encryption authentication protects "
            "network traffic privacy security"
        )
        cases = [
            EvalCase("c1", base_prompt, ["encryption"], "security"),
            EvalCase("c2", base_prompt, ["encryption"], "security"),
            EvalCase("c3", base_prompt + " today", ["encryption"], "security"),
            EvalCase("c4", "Name a primary color.", ["red"], "art"),
        ]
        report = dialogue_cross_check(
            cases,
            {
                "model-a": lambda prompt: "encryption red",
                "model-b": lambda prompt: "encryption red",
            },
        )
        self.assertEqual(report["case_count"], 2)
        self.assertEqual(report["dedup"]["removed"], 2)
        self.assertEqual(
            [result["id"] for result in report["results"]], ["c1", "c4"]
        )
        self.assertEqual(report["average_consensus_score"], 1.0)

    def test_dialogue_cross_check_survives_a_failing_responder(self):
        # One responder raising on a prompt scores zero for
        # that case and is named as a failure; the check
        # still completes for the remaining responders.
        def broken(prompt):
            raise RuntimeError("responder down")

        cases = [EvalCase("tls", "Explain TLS", ["encryption", "authentication"])]
        report = dialogue_cross_check(
            cases,
            {
                "model-a": lambda prompt: "TLS provides encryption and authentication.",
                "model-b": broken,
                "model-c": lambda prompt: None,
            },
        )
        result = report["results"][0]
        self.assertEqual(result["scores"]["model-a"], 1.0)
        self.assertEqual(result["scores"]["model-b"], 0.0)
        self.assertEqual(result["scores"]["model-c"], 0.0)
        self.assertEqual(result["failures"], {"model-b": "RuntimeError", "model-c": "ValueError"})
        self.assertEqual(report["disagreements"], ["tls"])

    def test_dialogue_cross_check_raises_when_every_responder_fails_every_case(self):
        # Every responder failing every case produced
        # nothing to measure, yet the check returned a
        # report of all-zero consensus with no
        # disagreements, presenting a broken endpoint
        # as a comparison that measured nothing: the
        # run must fail with the first responder error
        # instead, as evaluate does when every case
        # fails at the client.
        def broken(prompt):
            raise RuntimeError("responder down")

        cases = [
            EvalCase("tls", "Explain TLS", ["encryption"]),
            EvalCase("dns", "Explain DNS", ["names"]),
        ]
        with self.assertRaisesRegex(RuntimeError, "responder down"):
            dialogue_cross_check(
                cases,
                {"model-a": broken, "model-b": broken},
            )

    def test_dialogue_cross_check_rejects_a_case_without_expected_phrases(self):
        # A case with no usable expected phrases is
        # malformed input, not a responder failure:
        # scoring it inside the responder loop would
        # name every responder as failed and discard
        # their real outputs behind a zero consensus.
        calls = []

        def responder(prompt):
            calls.append(prompt)
            return "TLS provides encryption."

        for expected in ([], [""], ["encryption", 7]):
            with self.assertRaisesRegex(ValueError, "expected phrases"):
                dialogue_cross_check(
                    [EvalCase("bad", "Explain TLS", expected)],
                    {"model-a": responder},
                )
        self.assertEqual(calls, [])


class CliTests(unittest.TestCase):
    def test_cli_params_and_improve_write_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "weights.json"
            weights.write_text(json.dumps({"w": [1, 2, 3, 4]}), encoding="utf-8")
            params_out = root / "params.json"
            self.assertEqual(
                cli.main(["params", "--weights", str(weights), "--output", str(params_out)]),
                0,
            )
            params = json.loads(params_out.read_text(encoding="utf-8"))
            self.assertEqual(params["counts"]["current_parameters"], 4)
            self.assertEqual(params["capacity_plan"]["target_parameters"], 30_000_000_000)

            mistakes = root / "mistakes.jsonl"
            mistakes.write_text(
                "\n".join(json.dumps(item) for item in MISTAKES), encoding="utf-8"
            )
            improve_out = root / "improve.json"
            self.assertEqual(
                cli.main(["improve", "--mistakes", str(mistakes), "--output", str(improve_out)]),
                0,
            )
            improve = json.loads(improve_out.read_text(encoding="utf-8"))
            self.assertEqual(improve["summary"]["weakest_route"], "chat")
            self.assertTrue(improve["methods"])

    def test_cli_params_catalog_only(self):
        # A catalog-only params run must report the
        # catalog total: counting an empty weights list
        # first would fail the run before the catalog
        # is ever read.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = root / "catalog.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "m1", "parameter_count": 10},
                            {"id": "m2", "parameter_count": 5},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            params_out = root / "params.json"
            self.assertEqual(
                cli.main(
                    ["params", "--catalog", str(catalog), "--output", str(params_out)]
                ),
                0,
            )
            params = json.loads(params_out.read_text(encoding="utf-8"))
            self.assertEqual(params["catalog"]["catalog_parameters"], 15)
            self.assertEqual(params["capacity_plan"]["current_parameters"], 15)
            # Neither weights nor catalog is a caller error.
            self.assertEqual(cli.main(["params"]), 2)

    def test_cli_params_rejects_weights_and_catalog_together(self):
        # Stored weights and catalog counts are
        # different counting bases: a run naming both
        # would let one total silently stand in for the
        # other in the capacity plan, so it fails
        # before any report is written.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "weights.json"
            weights.write_text(json.dumps({"w": [1, 2]}), encoding="utf-8")
            catalog = root / "catalog.json"
            catalog.write_text(
                json.dumps({"models": [{"id": "m1", "parameter_count": 10}]}),
                encoding="utf-8",
            )
            params_out = root / "params.json"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                result = cli.main(
                    [
                        "params",
                        "--weights",
                        str(weights),
                        "--catalog",
                        str(catalog),
                        "--output",
                        str(params_out),
                    ]
                )
            self.assertEqual(result, 2)
            self.assertIn("not both", stderr.getvalue())
            self.assertFalse(params_out.exists())

    def test_cli_params_rejects_all_missing_weights(self):
        # A weights run where every listed file is missing
        # counts no stored weights: succeeding with a zero
        # capacity plan would present a mistyped path as a
        # verified empty model.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            params_out = root / "params.json"
            self.assertEqual(
                cli.main(
                    [
                        "params",
                        "--weights",
                        str(root / "missing.json"),
                        "--output",
                        str(params_out),
                    ]
                ),
                2,
            )
            self.assertFalse(params_out.exists())

    def test_cli_dialogue_rejects_two_spellings_of_one_model(self):
        # Two spellings of one model compare the model
        # against itself: the client strips padding, so
        # "--model-a ' m1 '" beside "--model-b m1" names
        # one responder twice and the cross-check would
        # report a self-agreement as a comparison.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset.jsonl"
            dataset.write_text(
                json.dumps(
                    {"id": "c1", "prompt": "hi", "expected_contains": ["x"]}
                ),
                encoding="utf-8",
            )
            output = root / "dialogue.json"
            for model_a, model_b in (("m1", "m1"), (" m1 ", "m1")):
                self.assertEqual(
                    cli.main(
                        [
                            "dialogue",
                            "--dataset",
                            str(dataset),
                            "--output",
                            str(output),
                            "--model-a",
                            model_a,
                            "--model-b",
                            model_b,
                        ]
                    ),
                    2,
                )
            self.assertFalse(output.exists())

    def test_cli_dialogue_rejects_case_variant_of_one_model(self):
        # Responder names fold in the cross-check, so
        # a case variant names one responder twice:
        # the command must fail with the dialogue
        # verdict instead of travelling on to a
        # duplicated-responder rejection.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset.jsonl"
            dataset.write_text(
                json.dumps(
                    {"id": "c1", "prompt": "hi", "expected_contains": ["x"]}
                ),
                encoding="utf-8",
            )
            output = root / "dialogue.json"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = cli.main(
                    [
                        "dialogue",
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(output),
                        "--model-a",
                        "M1",
                        "--model-b",
                        "m1",
                    ]
                )
            self.assertEqual(code, 2)
            self.assertIn("two different models", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_cli_dialogue_rejects_dash_impostor_model_name(self):
        # A dash-shaped character in --model-b reads as
        # the hyphen in "model-a" yet names a different
        # model at the endpoint, so the command used to
        # run a self-comparison and report 100%
        # consensus: the client must reject the name
        # before any case runs, as it rejects a dot
        # impostor, and a plain hyphen-minus stays a
        # usable model name.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset.jsonl"
            dataset.write_text(
                json.dumps(
                    {"id": "c1", "prompt": "hi", "expected_contains": ["x"]}
                ),
                encoding="utf-8",
            )
            output = root / "dialogue.json"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = cli.main(
                    [
                        "dialogue",
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(output),
                        "--model-a",
                        "model-a",
                        "--model-b",
                        "model\u2010a",
                    ]
                )
            self.assertEqual(code, 2)
            self.assertIn("dash impersonator", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_cli_dialogue_fails_when_every_responder_fails_every_case(self):
        # A dead endpoint behind both responders used
        # to exit 0 printing a 0.0% consensus, reporting
        # a broken endpoint as a measured comparison:
        # the command must fail with the first client
        # error and write no report, as evaluate does
        # when every case fails at the client.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset.jsonl"
            dataset.write_text(
                json.dumps(
                    {"id": "c1", "prompt": "hi", "expected_contains": ["x"]}
                ),
                encoding="utf-8",
            )
            output = root / "dialogue.json"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = cli.main(
                    [
                        "dialogue",
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(output),
                        "--base-url",
                        "http://127.0.0.1:9/v1",
                        "--model-a",
                        "model-a",
                        "--model-b",
                        "model-b",
                    ]
                )
            self.assertEqual(code, 2)
            self.assertIn("gravion-trainner:", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_cli_dialogue_names_responder_failures_in_summary(self):
        # The printed summary used to quote only the
        # case count, consensus and disagreements, so a
        # responder failing cases stayed hidden behind
        # the consensus number and only the JSON report
        # named it: the summary must name each failing
        # responder with its failed case count.
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                if body.get("model") == "model-a":
                    self.send_response(500)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                payload = json.dumps(
                    {"choices": [{"message": {"content": "TLS provides encryption."}}]}
                )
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
                output = root / "dialogue.json"
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = cli.main(
                        [
                            "dialogue",
                            "--dataset",
                            str(dataset),
                            "--output",
                            str(output),
                            "--base-url",
                            f"http://127.0.0.1:{server.server_port}/v1",
                            "--model-a",
                            "model-a",
                            "--model-b",
                            "model-b",
                        ]
                    )
                self.assertEqual(code, 0)
                self.assertIn("Failures: model-a 2 case(s)", stdout.getvalue())
                report = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(
                    report["results"][0]["failures"], {"model-a": "RuntimeError"}
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_dialogue_names_failed_case_ids_per_responder(self):
        # The summary used to name only the failed
        # count per responder ("Failures: model-a 1
        # case(s)"), so a responder failing one of two
        # cases read the same as one failing the other
        # and only the JSON report said which case it
        # was: the summary must name each failed case
        # id per responder, in case order.
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                prompt = body["messages"][0]["content"]
                if (body.get("model") == "model-a" and "TLS" in prompt) or (
                    body.get("model") == "model-b" and "DNS" in prompt
                ):
                    self.send_response(500)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                payload = json.dumps(
                    {"choices": [{"message": {"content": "TLS provides encryption and names resolve."}}]}
                )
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
                output = root / "dialogue.json"
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = cli.main(
                        [
                            "dialogue",
                            "--dataset",
                            str(dataset),
                            "--output",
                            str(output),
                            "--base-url",
                            f"http://127.0.0.1:{server.server_port}/v1",
                            "--model-a",
                            "model-a",
                            "--model-b",
                            "model-b",
                        ]
                    )
                self.assertEqual(code, 0)
                self.assertIn(
                    "Failures: model-a 1 case(s): c1; model-b 1 case(s): c2",
                    stdout.getvalue(),
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_accuracy_rejects_oversized_record_line(self):
        # Records files carry the dataset per-line
        # limit: an oversized line must fail with
        # the limit verdict instead of loading whole
        # and scoring as an ordinary record.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = root / "records.jsonl"
            records.write_text(
                json.dumps(
                    {
                        "expected_intent": "x" * 1_100_000,
                        "predicted_intent": "chat",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            output = root / "accuracy.json"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = cli.main(
                    ["accuracy", "--records", str(records), "--output", str(output)]
                )
            self.assertEqual(code, 2)
            self.assertIn("per-line size limit", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_cli_accuracy_rejects_invalid_json_baseline(self):
        # A baseline file that is not valid JSON used to
        # leak the raw decoder message with no file
        # context, unlike the records loader naming its
        # own invalid lines: the command must fail with
        # the baseline file verdict instead.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = root / "records.jsonl"
            records.write_text(
                json.dumps(
                    {"expected_intent": "chat", "correct": True, "score": 1}
                )
                + "\n",
                encoding="utf-8",
            )
            baseline = root / "baseline.json"
            baseline.write_text("{not json", encoding="utf-8")
            output = root / "accuracy.json"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = cli.main(
                    [
                        "accuracy",
                        "--records",
                        str(records),
                        "--baseline",
                        str(baseline),
                        "--output",
                        str(output),
                    ]
                )
            self.assertEqual(code, 2)
            self.assertIn("Baseline file must contain valid JSON", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_cli_non_utf8_records_baseline_and_history_name_their_file(self):
        # Non-UTF-8 bytes in the records, baseline or
        # history file leaked the raw codec message with
        # no file context, unlike invalid JSON in the
        # same files: each must fail with its own file
        # verdict and write no output.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_records = root / "bad-records.jsonl"
            bad_records.write_bytes(b"\xff\xfe\n")
            records = root / "records.jsonl"
            records.write_text(
                json.dumps(
                    {"expected_intent": "chat", "correct": True, "score": 1}
                ) + "\n",
                encoding="utf-8",
            )
            baseline = root / "baseline.json"
            baseline.write_bytes(b"\xff\xfe")
            history = root / "history.json"
            history.write_bytes(b"\xff\xfe")
            output = root / "accuracy.json"
            cases = [
                (["accuracy", "--records", str(bad_records),
                  "--output", str(output)],
                 "Records file must contain valid UTF-8"),
                (["accuracy", "--records", str(records),
                  "--baseline", str(baseline), "--output", str(output)],
                 "Baseline file must contain valid JSON"),
                (["checkpoint", "--history", str(history)],
                 "History file must contain valid JSON"),
            ]
            for argv, verdict in cases:
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    code = cli.main(argv)
                self.assertEqual(code, 2)
                self.assertIn(verdict, stderr.getvalue())
                self.assertNotIn("codec can't decode", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_cli_accuracy_rejects_duplicate_json_keys(self):
        # A repeated key keeps only its last value
        # under a plain decode: the record would score
        # against "support" and the baseline against
        # 1.0, with the earlier values gone. The run
        # must fail instead, as the dataset and mistake
        # loaders do.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = root / "records.jsonl"
            records.write_text(
                '{"expected_intent": "chat", "expected_intent": "support",'
                ' "predicted_intent": "support"}\n',
                encoding="utf-8",
            )
            output = root / "accuracy.json"
            self.assertEqual(
                cli.main(
                    ["accuracy", "--records", str(records), "--output", str(output)]
                ),
                2,
            )
            records.write_text(
                json.dumps(
                    {"expected_intent": "chat", "predicted_intent": "chat"}
                )
                + "\n",
                encoding="utf-8",
            )
            baseline = root / "baseline.json"
            baseline.write_text(
                '{"per_intent": {"chat": {"accuracy": 0.5},'
                ' "chat": {"accuracy": 1.0}}}',
                encoding="utf-8",
            )
            self.assertEqual(
                cli.main(
                    [
                        "accuracy",
                        "--records",
                        str(records),
                        "--baseline",
                        str(baseline),
                        "--output",
                        str(output),
                    ]
                ),
                2,
            )

    def test_public_api_exports_new_functions(self):
        for name in (
            "project_registry",
            "capacity_plan",
            "count_parameters_in_paths",
            "load_mistakes",
            "summarize_mistakes",
            "propose_methods",
            "experiment_gate",
            "dialogue_cross_check",
        ):
            self.assertIn(name, gravion_trainner.__all__)


class ParameterNamingTests(unittest.TestCase):
    def test_whitespace_only_id_named_unnamed(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "models.json"
            catalog.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "  ", "name": "Blank"},
                            {"id": "a", "parameter_count": 10},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            result = count_catalog_parameters(catalog)
            self.assertEqual(result["models_missing_count"], ["<unnamed>"])

    def test_missing_path_spellings_dedupe(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "weights.json"
            dotted = Path(tmp) / "." / "weights.json"
            result = count_parameters_in_paths([missing, dotted])
            self.assertEqual(len(result["missing"]), 1)

    def test_missing_path_parent_segments_dedupe(self):
        # A ".." segment names the same missing file:
        # "sub/../weights.json" beside "weights.json" is
        # one missing file, not two.
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "weights.json"
            parented = Path(tmp) / "sub" / ".." / "weights.json"
            result = count_parameters_in_paths([missing, parented])
            self.assertEqual(len(result["missing"]), 1)

    def test_missing_path_symlinked_parent_dedupes(self):
        # A symlinked parent directory names the same
        # missing file as its real directory: reporting
        # both spellings would list one gap twice.
        with tempfile.TemporaryDirectory() as tmp:
            real_dir = Path(tmp) / "real"
            real_dir.mkdir()
            link_dir = Path(tmp) / "link"
            try:
                os.symlink(real_dir, link_dir, target_is_directory=True)
            except (OSError, NotImplementedError):
                # Windows only lets an unelevated process create a symlink
                # when Developer Mode is on, and some containers refuse it
                # outright.  The code under test is not at fault: the platform
                # cannot build the fixture, so the check is skipped rather
                # than failed.
                self.skipTest("directory symlink creation is unavailable")
            result = count_parameters_in_paths(
                [link_dir / "weights.json", real_dir / "weights.json"]
            )
            self.assertEqual(len(result["missing"]), 1)

    def test_npz_case_variant_duplicate_entries_count_once(self):
        # Entry names differing only by letter case name
        # the same stored array, so the duplicate must
        # not inflate the total.
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr("w.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("W.npy", _npy_bytes("<f8", (2,)))
                archive.writestr("b.npy", _npy_bytes("<f4", (3,)))
            result = count_parameters_in_paths([weights])
            self.assertEqual(result["current_parameters"], 5)

    def test_npz_decomposed_entry_name_rejected_not_folded(self):
        # Entry names differing only by canonical
        # composition (a composed accent beside its
        # decomposed form) used to name the same stored
        # array and dedupe; a decomposed spelling now
        # impersonates the composed spelling the way a
        # lookalike letter does, so the archive fails
        # loudly instead of folding it into its twin
        # and counting one array once, as catalog ids
        # reject decomposed ids. Case variants still
        # dedupe and count once.
        import unicodedata

        composed = unicodedata.normalize("NFC", "café.npy")
        decomposed = unicodedata.normalize("NFD", "café.npy")
        self.assertNotEqual(composed, decomposed)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.npz"
            with zipfile.ZipFile(weights, "w") as archive:
                archive.writestr(composed, _npy_bytes("<f8", (2,)))
                archive.writestr(decomposed, _npy_bytes("<f8", (2,)))
                archive.writestr("b.npy", _npy_bytes("<f4", (3,)))
            with self.assertRaisesRegex(ValueError, "decomposed"):
                count_parameters_in_paths([weights])


class RejectedOutputRespacingTests(unittest.TestCase):
    def test_rejected_output_repeated_with_new_spacing_still_fails(self):
        # A responder repeating the rejected output with
        # different internal spacing has not fixed the
        # mistake, even when the key terms score.
        mistakes = [
            {
                "prompt": "capital of peru",
                "rejected": "The capital of Peru is Lima city",
                "corrected": "The capital of Peru is Lima",
                "route": "chat",
            }
        ]
        result = check_mistake_regressions(
            mistakes, lambda prompt: "The capital of Peru  is Lima city"
        )
        self.assertEqual(result["passed"], 0)

    def test_earlier_rejected_output_for_same_prompt_still_fails(self):
        # One prompt can carry several known rejected
        # outputs: repeating any of them is not a fix,
        # even when the repeated output scores the key
        # terms and a later record for the same prompt
        # names a different rejected output.
        mistakes = [
            {
                "prompt": "capital of peru",
                "rejected": "The capital of Peru is Lima city",
                "corrected": "The capital of Peru is Lima",
                "route": "chat",
            },
            {
                "prompt": "capital of peru",
                "rejected": "Lima is the capital city of Peru",
                "corrected": "Lima is the capital of Peru",
                "route": "chat",
            },
        ]
        result = check_mistake_regressions(
            mistakes, lambda prompt: "The capital of Peru is Lima city"
        )
        self.assertEqual(result["passed"], 0)
        fixed = check_mistake_regressions(
            mistakes, lambda prompt: "The capital of Peru is Lima"
        )
        self.assertEqual(fixed["passed"], fixed["total"])

    def test_no_signal_record_does_not_forbid_its_corrected_text(self):
        # A record whose rejected and corrected outputs
        # fold alike carries no preference signal and
        # builds no regression case: its rejected text
        # is its corrected text, so a responder returning
        # that text for the prompt has not repeated a
        # rejected output and must not fail for it when
        # it covers the usable record's key terms.
        mistakes = [
            {
                "prompt": "reset password help",
                "rejected": "open settings security password reset",
                "corrected": "open settings security password reset",
                "route": "chat",
            },
            {
                "prompt": "reset password help",
                "rejected": "call support desk now please",
                "corrected": "open settings security password reset link expires soon today",
                "route": "chat",
            },
        ]
        result = check_mistake_regressions(
            mistakes, lambda prompt: "open settings security password reset"
        )
        self.assertEqual(result["passed"], result["total"])

    def test_regression_check_survives_a_failing_responder(self):
        # One responder raising on a prompt fails that
        # case and is named as a failure; the check still
        # completes for the remaining cases instead of
        # losing every result to one broken prompt.
        mistakes = [
            {
                "prompt": "Explain TLS",
                "rejected": "TLS is a file format",
                "corrected": "TLS provides encryption and authentication",
                "route": "chat",
            },
            {
                "prompt": "Explain DNS",
                "rejected": "DNS is a file format",
                "corrected": "DNS resolves names to addresses",
                "route": "chat",
            },
        ]

        def responder(prompt):
            if "TLS" in prompt:
                raise RuntimeError("responder down")
            return "DNS resolves names to addresses"

        result = check_mistake_regressions(mistakes, responder)
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["passed"], 1)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["failed"], ["mistake-regression-1"])
        failed = result["results"][0]
        self.assertFalse(failed["passed"])
        self.assertEqual(failed["score"], 0.0)
        self.assertEqual(failed["output"], "")
        self.assertEqual(failed["failure"], "RuntimeError")
        self.assertTrue(result["results"][1]["passed"])

    def test_rounded_perfect_score_with_missing_phrase_still_fails(self):
        # A response missing a key phrase reports a
        # rounded score of 1.0 when coverage is wide
        # enough, but exact coverage is incomplete, so
        # the regression check must not pass it, as in
        # evaluate.
        from unittest import mock

        mistakes = [
            {
                "prompt": "Explain TLS",
                "rejected": "TLS is a file format",
                "corrected": "TLS provides encryption and authentication",
                "route": "chat",
            }
        ]
        scored = {"score": 1.0, "matched": ["encryption"], "missing": ["authentication"]}
        with mock.patch(
            "gravion_trainner.improvement.score_output", return_value=scored
        ):
            result = check_mistake_regressions(
                mistakes, lambda prompt: "TLS provides encryption"
            )
        self.assertEqual(result["passed"], 0)
        self.assertEqual(result["failed"], ["mistake-regression-1"])

    def test_non_callable_responder_rejected_cleanly(self):
        # A responder that is not callable is a caller
        # error, not a responder that fails every case:
        # recording it as a per-case TypeError failure
        # would report a broken argument as a model that
        # answered nothing, as the dialogue cross-check
        # rejects non-callable responders before any
        # case runs.
        mistakes = [
            {
                "prompt": "Explain TLS",
                "rejected": "TLS is a file format",
                "corrected": "TLS provides encryption and authentication",
                "route": "chat",
            }
        ]
        for responder in (None, "not-a-callable"):
            with self.assertRaisesRegex(ValueError, "callable"):
                check_mistake_regressions(mistakes, responder)

    def test_capacity_plan_names_oversized_current_count(self):
        # Regression: a current count past the
        # int-to-string digit limit was quoted verbatim
        # in the plan, so the plan only failed when a
        # log or report write tried to encode it,
        # instead of naming the oversized count as the
        # compact report names an oversized count.
        with self.assertRaisesRegex(
            ValueError, "current_parameters is too large"
        ):
            capacity_plan(100, current_parameters=10 ** 5000)
        # A large clean count still plans.
        plan = capacity_plan(10 ** 20, current_parameters=10 ** 400)
        self.assertTrue(plan["target_reached"])
        self.assertEqual(plan["gap_parameters"], 0)

    def test_invisible_only_mistake_fields_are_refused(self):
        # Regression: an invisible-only, blank-rendering-
        # only or lone-surrogate prompt, rejected or
        # corrected field loaded, fingerprinted and
        # built a preference pair training toward (or
        # asking) nothing, instead of failing as an
        # invisible-only expected phrase does.
        clean = {
            "prompt": "Explain TLS",
            "rejected": "TLS is a file format",
            "corrected": "TLS provides encryption",
            "route": "chat",
        }
        for field in ("prompt", "rejected", "corrected"):
            for value in ("\u200b", "\ufe0f", "\ud800"):
                record = dict(clean, **{field: value})
                with self.assertRaisesRegex(
                    ValueError, f"mistake {field} must"
                ):
                    mistake_fingerprint(record)
                with self.assertRaisesRegex(
                    ValueError, f"mistake {field} must"
                ):
                    build_preference_pairs([record])
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "mistakes.jsonl"
                    path.write_text(
                        json.dumps(record) + "\n", encoding="utf-8"
                    )
                    with self.assertRaisesRegex(
                        ValueError, f"Line 1: {field} must"
                    ):
                        load_mistakes(path)
        # Invisible characters beside visible text and
        # punctuation-only text still train.
        joined = dict(clean, corrected="TLS\u200d provides encryption")
        self.assertEqual(len(mistake_fingerprint(joined)), 64)
        self.assertEqual(
            build_preference_pairs([dict(clean, prompt="???")])[0][
                "prompt"
            ],
            "???",
        )

    def test_unassigned_and_orphan_mark_routes_are_refused(self):
        # Regression: case identities refuse an
        # unassigned, private-use or orphan-mark
        # character by name, but a mistake route
        # carrying one loaded, fingerprinted and
        # summarised silently, splitting one route
        # into two groups that show as a box, blank
        # or placeholder in listings.
        clean = {
            "prompt": "p text",
            "rejected": "r text",
            "corrected": "c text",
            "route": "support",
        }
        for bad, verdict in (
            ("rout\u0378e", "unassigned or private-use"),
            ("rout\ue000e", "unassigned or private-use"),
            ("\u0301route", "orphan combining marks"),
            ("route-\u0301x", "orphan combining marks"),
        ):
            record = dict(clean, route=bad)
            with self.assertRaisesRegex(ValueError, verdict):
                mistake_fingerprint(record)
            with self.assertRaisesRegex(ValueError, verdict):
                summarize_mistakes([record])
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "mistakes.jsonl"
                path.write_text(
                    json.dumps(record, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(
                    ValueError, f"Line 1: route must not contain {verdict}"
                ):
                    load_mistakes(path)
        # Real unicode routes, a mark riding on its
        # letter included, still load and summarise.
        hindi = dict(clean, route="हिंदी-route")
        self.assertEqual(
            summarize_mistakes([hindi])["by_route"], {"हिंदी-route": 1}
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mistakes.jsonl"
            path.write_text(
                json.dumps(hindi, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(load_mistakes(path)[0]["route"], "हिंदी-route")


if __name__ == "__main__":
    unittest.main()
